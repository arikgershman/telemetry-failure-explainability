"""Comprehensive offline tests for Option B (QLoRA/NF4, completion-only DPO, tooling)."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from telemetry_reasoning.eval.contracts import PredictionFile, PredictionRecord, index_predictions
from telemetry_reasoning.eval.metrics import (
    EvalConfig, RubricConfig, TruthRecord, _outcome, evaluate, paired_grouped_delta_uncertainty,
)
from telemetry_reasoning.eval.review import export_explanation_packet
from telemetry_reasoning.models import adapters, llm, qlora_dpo, training, training_qualification as qual
from telemetry_reasoning.models.prompts import ModelVariant, build_prompt
from telemetry_reasoning.models.training_data import prepare_training_data
from telemetry_reasoning.schemas import Task

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare_protocols  # noqa: E402
import render_review_ui  # noqa: E402
from test_adapters import BASE, PREFIX, REV, adapter, hashed, rebind, verified, weights  # noqa: F401,E402
from test_llm import fake_hf_modules, model_response  # noqa: E402
from test_training_data import case as training_case, response as pref_response, tree_for  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Exact completion-only decoupled DPO math
# --------------------------------------------------------------------------- #
def test_decoupled_dpo_backward_matches_full_logits_dpo_on_llama():
    cfg = LlamaConfig(
        vocab_size=48, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
    )
    torch.manual_seed(723)
    m_full = LlamaForCausalLM(cfg).eval()
    m_dec = LlamaForCausalLM(cfg).eval()
    m_dec.load_state_dict(m_full.state_dict())
    for m in (m_full, m_dec):
        for p in m.parameters():
            p.requires_grad_(False)
        for n, p in m.named_parameters():
            if "q_proj" in n or "o_proj" in n:
                p.requires_grad_(True)

    prompt = [1, 5, 8, 12, 17, 21]
    chosen = [24, 29, 2]
    rejected = [31, 35, 39, 2]
    ref_c, ref_r, beta, accum = -9.4, -12.8, 0.1, 4

    xc = torch.tensor([prompt + chosen], dtype=torch.long)
    xr = torch.tensor([prompt + rejected], dtype=torch.long)
    lc = -torch.nn.functional.cross_entropy(
        m_full(input_ids=xc, use_cache=False).logits[:, len(prompt) - 1:-1, :].float().reshape(-1, 48),
        torch.tensor(chosen), reduction="sum",
    )
    lr = -torch.nn.functional.cross_entropy(
        m_full(input_ids=xr, use_cache=False).logits[:, len(prompt) - 1:-1, :].float().reshape(-1, 48),
        torch.tensor(rejected), reduction="sum",
    )
    loss_ref = -torch.nn.functional.logsigmoid(torch.tensor(beta) * ((lc - ref_c) - (lr - ref_r)))
    (loss_ref / accum).backward()

    stats = qlora_dpo.decoupled_dpo_backward_step(
        m_dec,
        {"prompt_ids": prompt, "chosen_ids": chosen, "rejected_ids": rejected},
        ref_chosen_logp=ref_c, ref_rejected_logp=ref_r, beta=beta,
        accum_divisor=accum, device="cpu", torch_mod=torch,
    )
    max_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_full.parameters(), m_dec.parameters())
        if p1.requires_grad
    )
    assert abs(float(loss_ref.item()) - stats["loss"]) < 1e-6
    assert max_grad_diff < 1e-7


def test_precompute_reference_and_cast_lora_dtype_guards():
    cfg = LlamaConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    base = LlamaForCausalLM(cfg)
    for n, p in base.named_parameters():
        p.requires_grad_("q_proj" in n)

    disabled = []

    class PeftStub(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        @contextmanager
        def disable_adapter(self):
            disabled.append(True)
            try:
                yield
            finally:
                disabled.append(False)

        def forward(self, **kwargs):
            return self.inner(**kwargs)

    wrapped = PeftStub(base)
    wrapped.train()
    seqs = [{"prompt_ids": [1, 2, 3], "chosen_ids": [4, 2], "rejected_ids": [5, 2]}]
    refs = qlora_dpo.precompute_reference_logps(wrapped, seqs, device="cpu", torch_mod=torch)
    assert len(refs) == 1 and disabled == [True, False] and wrapped.training is True
    ev = qlora_dpo.evaluate_dpo_split(wrapped, seqs, refs, beta=0.1, device="cpu", torch_mod=torch)
    assert "eval_loss" in ev and ev["eval_margin"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(ValueError, match="non-LoRA"):
        qlora_dpo.cast_trainable_lora_dtype(wrapped, torch.float32)


# --------------------------------------------------------------------------- #
# 2. bnb_nf4_bf16_v1 inference and Linear4bit adapter verification
# --------------------------------------------------------------------------- #
def test_llm_config_bnb_nf4_validation():
    cfg = llm.LLMConfig(quantization="bnb_nf4_bf16_v1", device="cuda", dtype="bfloat16")
    assert cfg.quantization == "bnb_nf4_bf16_v1"
    for bad in (
        {"quantization": "bnb_nf4_bf16_v1", "device": "cpu", "dtype": "bfloat16"},
        {"quantization": "bnb_nf4_bf16_v1", "device": "mps", "dtype": "float16"},
        {"quantization": "bnb_nf4_bf16_v1", "device": "cuda", "dtype": "float16"},
    ):
        with pytest.raises(ValueError, match="bnb_nf4_bf16_v1"):
            llm.LLMConfig.model_validate(bad)


def _fake_device(tag):
    kind, _, index = tag.partition(":")
    return SimpleNamespace(type=kind, index=int(index) if index else None)


def _patch_bnb_hf(
    monkeypatch,
    *,
    is_4bit=True,
    device_map="absent",
    quant_type="nf4",
    double_quant=True,
    param_device="cuda:0",
    buffer_device="cuda:0",
    commit_hash=None,
    peft_loader=None,
):
    calls = fake_hf_modules(monkeypatch, cuda_available=True, resolved_revision=commit_hash)
    orig_import = llm.importlib.import_module
    fake_bnb = SimpleNamespace(__version__="0.50.2")

    def importer(name, *args, **kwargs):
        if name == "bitsandbytes":
            return fake_bnb
        if name == "peft" and peft_loader is not None:
            return SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=peft_loader))
        mod = orig_import(name, *args, **kwargs)
        if name == "transformers":
            mod.BitsAndBytesConfig = lambda **kw: SimpleNamespace(**kw)
            orig_loader = mod.AutoModelForCausalLM.from_pretrained

            def loader(model_id, **kw):
                model = orig_loader(model_id, **kw)
                model.is_loaded_in_4bit = is_4bit
                model.dtype = "torch.bfloat16"
                model.config._name_or_path = model_id
                model.config._commit_hash = commit_hash
                if device_map == "absent":
                    if hasattr(model, "hf_device_map"):
                        delattr(model, "hf_device_map")
                else:
                    model.hf_device_map = device_map
                model.named_parameters = lambda: [
                    ("model.layers.0.self_attn.q_proj.weight", SimpleNamespace(device=_fake_device(param_device))),
                ]
                model.named_buffers = lambda: [
                    ("model.rotary_emb.inv_freq", SimpleNamespace(device=_fake_device(buffer_device))),
                ]
                q_proj = SimpleNamespace(
                    in_features=4, out_features=4,
                    weight=SimpleNamespace(quant_state=object(), shape=(8, 1), device=_fake_device(param_device)),
                )
                model.named_modules = lambda: [
                    ("", model),
                    ("model.layers.0.self_attn.q_proj", q_proj),
                ]
                if "quantization_config" in kw:
                    kw["quantization_config"].bnb_4bit_quant_type = quant_type
                    kw["quantization_config"].bnb_4bit_use_double_quant = double_quant
                    kw["quantization_config"].bnb_4bit_compute_dtype = "torch.bfloat16"
                    model.hf_quantizer = SimpleNamespace(quantization_config=kw["quantization_config"])
                return model

            mod.AutoModelForCausalLM.from_pretrained = loader
        elif name == "torch":
            mod.cuda.current_device = lambda: 0
            mod.cuda.empty_cache = lambda: None
        return mod

    monkeypatch.setattr(llm.importlib, "import_module", importer)
    return calls


def test_hf_bnb_nf4_loading_and_offload_refusals(monkeypatch):
    tree = tree_for(Task.PICK_UP_OBJECT)
    prompt = build_prompt(tree, "baseline_2", serialization="telemetry_columnar_v1")
    cfg = llm.LLMConfig(
        device="cuda", dtype="bfloat16", quantization="bnb_nf4_bf16_v1",
        prompt_serialization="telemetry_columnar_v1", max_new_tokens=8,
    )
    # Transformers 5.23 omits hf_device_map on single-device CUDA loads; real
    # parameter/buffer placement on cuda:0 must pass without optional metadata.
    _patch_bnb_hf(monkeypatch, device_map="absent")
    backend = llm.HFBackend(cfg)
    backend._runtime()
    assert backend._resource_diagnostics["minimum_cuda_memory_bytes"] == 12 * llm.GIB
    backend.generate(prompt)
    prov = backend.provenance()
    assert prov["quantization"] == "bnb_nf4_bf16_v1"
    assert prov["device_map"] == {}
    assert prov["device_placement"]["validated"] is True
    assert prov["device_placement"]["hf_device_map_present"] is False
    assert prov["device_placement"]["parameter_devices"] == {"cuda:0": 1}
    assert prov["effective_quantization"] == {
        "load_in_4bit": True, "quant_type": "nf4", "use_double_quant": True, "compute_dtype": "bfloat16",
    }

    _patch_bnb_hf(monkeypatch, is_4bit=False)
    with pytest.raises(ValueError, match="BnB NF4 quantization was not applied"):
        llm.HFBackend(cfg).generate(prompt)

    _patch_bnb_hf(monkeypatch, device_map={"model.layers.0": "cpu"})
    with pytest.raises(ValueError, match="refuses CPU/disk offload"):
        llm.HFBackend(cfg).generate(prompt)

    _patch_bnb_hf(monkeypatch, device_map="absent", param_device="cpu")
    with pytest.raises(ValueError, match="every model parameter and buffer on cuda:0"):
        llm.HFBackend(cfg).generate(prompt)


def test_hf_bnb_nf4_adapter_load_without_commit_hash_or_device_map(adapter, monkeypatch, tmp_path):
    from telemetry_reasoning.eval.review import digest as review_digest
    tree = tree_for(Task.PICK_UP_OBJECT)
    prompt = build_prompt(tree, "main", serialization="telemetry_columnar_v1")
    cfg = llm.LLMConfig(
        device="cuda", dtype="bfloat16", quantization="bnb_nf4_bf16_v1",
        prompt_serialization="telemetry_columnar_v1", max_new_tokens=8,
    )
    lock = json.loads(Path("configs/tokenizer-llama31.json").read_text())
    fake_tok_dir = tmp_path / "tok"
    fake_tok_dir.mkdir()
    for name, info in lock["files"].items():
        (fake_tok_dir / name).write_bytes(b"x")
    monkeypatch.setattr(
        llm.importlib, "import_module",
        llm.importlib.import_module,
    )
    adapter["spec"]["bitsandbytes_version"] = "0.50.2"
    for target in (adapter["spec"], adapter["expected"], adapter["receipt"]["adapter_compatibility"]):
        target.update(
            base_model_id=cfg.model_id, base_revision=cfg.revision,
            tokenizer_id=cfg.model_id, tokenizer_revision=cfg.revision,
            tokenizer_inventory_sha256=review_digest(lock["files"]),
            chat_template_sha256=hashlib.sha256(b"test chat template").hexdigest(),
            prompt_template_sha256=prompt.template_sha256,
            dtype="bfloat16", quantization="bnb_nf4_bf16_v1", output_protocol="none",
        )
    adapter["config"].update(base_model_name_or_path=cfg.model_id, revision=cfg.revision)
    rebind(adapter, receipt=True, config=True)

    @contextmanager
    def _disable():
        yield

    def make_peft_loader(*, adapter_device="cuda:0"):
        def _load(base_model, path, **kw):
            wrapped = SimpleNamespace(
                base_model=SimpleNamespace(model=base_model),
                config=base_model.config,
                generation_config=base_model.generation_config,
                training=False,
                eval=lambda: None,
                parameters=lambda: [],
                disable_adapter=_disable,
                generate=base_model.generate,
                named_parameters=lambda: [
                    *base_model.named_parameters(),
                    ("base_model.model.model.layers.0.self_attn.q_proj.lora_A.verified.weight",
                     SimpleNamespace(device=_fake_device(adapter_device))),
                ],
                named_buffers=base_model.named_buffers,
                named_modules=base_model.named_modules,
            )
            return wrapped
        return _load

    def _run(adapter_enabled, adapter_device="cuda:0"):
        _patch_bnb_hf(
            monkeypatch, device_map="absent", commit_hash=None,
            peft_loader=make_peft_loader(adapter_device=adapter_device),
        )
        orig_import = llm.importlib.import_module
        monkeypatch.setattr(
            llm.importlib, "import_module",
            lambda name, *a, **kw: (
                SimpleNamespace(cached_file=lambda *ca, **ck: str(fake_tok_dir / ca[1]))
                if name == "transformers.utils.hub"
                else orig_import(name, *a, **kw)
            ),
        )
        for name in lock["files"]:
            local_tok = Path("data/raw/tokenizers/llama31-8b-0e9e39f") / name
            if local_tok.is_file():
                (fake_tok_dir / name).write_bytes(local_tok.read_bytes())
        monkeypatch.setattr(llm.importlib.metadata, "version", lambda n: "0.21.3" if n == "peft" else "0.50.2")
        backend = llm.HFBackend(cfg, adapter_spec=adapter["path"], adapter_enabled=adapter_enabled)
        backend.generate(prompt)
        return backend.provenance()

    if not (Path("data/raw/tokenizers/llama31-8b-0e9e39f/tokenizer.json")).is_file():
        pytest.skip("local pinned tokenizer directory absent")
    prov_disabled = _run(False)
    prov_enabled = _run(True)
    assert prov_disabled["adapter"]["condition"] == "adapter_disabled"
    assert prov_enabled["adapter"]["condition"] == "adapter_enabled"
    assert prov_disabled["effective_quantization"] == prov_enabled["effective_quantization"] == {
        "load_in_4bit": True, "quant_type": "nf4", "use_double_quant": True, "compute_dtype": "bfloat16",
    }
    assert prov_enabled["device_placement"]["validated"] is True
    assert prov_enabled["device_placement"]["parameter_devices"] == {"cuda:0": 2}

    with pytest.raises(ValueError, match="BnB NF4 adapter inference requires every model parameter"):
        _run(True, adapter_device="cpu")


def test_nf4_adapter_spec_and_linear4bit_shape_validation(adapter, monkeypatch):
    adapter["spec"]["quantization"] = "bnb_nf4_bf16_v1"
    adapter["spec"]["dtype"] = "bfloat16"
    with pytest.raises(ValueError, match="bitsandbytes_version"):
        adapters.AdapterSpec.model_validate(adapter["spec"])

    adapter["spec"]["bitsandbytes_version"] = "0.50.2"
    adapter["spec"]["quantization"] = "none"
    with pytest.raises(ValueError, match="must not declare bitsandbytes_version"):
        adapters.AdapterSpec.model_validate(adapter["spec"])

    adapter["spec"]["quantization"] = "bnb_nf4_bf16_v1"
    for target in (adapter["spec"], adapter["expected"], adapter["receipt"]["adapter_compatibility"]):
        target["quantization"] = "bnb_nf4_bf16_v1"
        target["dtype"] = "bfloat16"
    rebind(adapter, receipt=True)
    v = adapters.verify_adapter(adapter["path"], expected=adapter["expected"])

    qcfg = SimpleNamespace(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="torch.bfloat16",
    )
    target_mod = SimpleNamespace(in_features=4, out_features=4, weight=SimpleNamespace(quant_state=object(), shape=(8, 1)))
    nf4_base = SimpleNamespace(
        config=SimpleNamespace(_name_or_path=BASE, _commit_hash=REV),
        dtype="torch.bfloat16", is_loaded_in_4bit=True, is_loaded_in_8bit=False,
        hf_quantizer=SimpleNamespace(quantization_config=qcfg),
        named_modules=lambda: [("model.layers.0.self_attn.q_proj", target_mod)],
    )
    monkeypatch.setattr(adapters.importlib.metadata, "version", lambda n: "0.21.3" if n == "peft" else "0.50.2")
    monkeypatch.setattr(
        adapters.importlib, "import_module",
        lambda n: SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=lambda m, p, **kw: SimpleNamespace(eval=lambda: None, parameters=lambda: []))),
    )
    adapters.load_verified_adapter(nf4_base, v)

    nf4_base_no_qstate = SimpleNamespace(
        config=SimpleNamespace(_name_or_path=BASE, _commit_hash=REV),
        dtype="torch.bfloat16", is_loaded_in_4bit=True, is_loaded_in_8bit=False,
        hf_quantizer=SimpleNamespace(quantization_config=qcfg),
        named_modules=lambda: [("model.layers.0.self_attn.q_proj", SimpleNamespace(in_features=4, out_features=4, weight=SimpleNamespace(shape=(8, 1))))],
    )
    with pytest.raises(ValueError, match="4-bit quantized linear layer"):
        adapters.load_verified_adapter(nf4_base_no_qstate, v)


# --------------------------------------------------------------------------- #
# 3. QLoRA TrainingConfig, qualification verification, and bridge
# --------------------------------------------------------------------------- #
def test_training_config_qlora_validation_and_probe_refusal(tmp_path):
    cfg = training.load_training_config("configs/training-qualification-qlora-v1.yaml")
    assert cfg.profile == "cuda_bnb_nf4_dpo_20261120" and cfg.quantization == "bnb_nf4_bf16_v1"
    with pytest.raises(ValueError, match="requires quantization=bnb_nf4_bf16_v1"):
        training.TrainingConfig(profile="cuda_bnb_nf4_dpo_20261120", quantization="none")
    with pytest.raises(ValueError, match="requires quantization=none"):
        training.TrainingConfig(profile="legacy_cuda_bf16_dpo_v1", quantization="bnb_nf4_bf16_v1")
    with pytest.raises(ValueError, match="requires positive integer lengths"):
        qual.probe_memory_ceilings(tmp_path / "probe", "configs/training-qualification-qlora-v1.yaml", [128])


def test_qlora_training_requires_qualification_and_emits_verified_adapter_spec(training_case, tmp_path, monkeypatch):
    for rec in training_case["records"]:
        prov = rec["preference_provenance"]
        prov.pop("generator_id")
        prov.update(kind="human_reviewed", reviewer_id="unit-fixture", reviewed_at="2026-11-20T00:00:00Z")
    splits = training_case["manifest"]["splits"]
    transport = [r for r in splits["splits"]["train"] if r["task"] == Task.TRANSPORT_OBJECT.value]
    splits["splits"]["dev"] = transport
    splits["splits"]["train"] = [r for r in splits["splits"]["train"] if r not in transport]
    splits["condition_assignments"][Task.TRANSPORT_OBJECT.value] = {"train": [], "dev": ["7"], "test": []}
    training_case["write"]()
    prepare_training_data(training_case["root"], training_case["prefs"], training_case["manifest_path"], training_case["output"], response_serialization="observed_json_v2")
    data_dir = training_case["output"]

    cfg_path = tmp_path / "qlora.yaml"
    cfg_path.write_text(Path("configs/training-qualification-qlora-v1.yaml").read_text())

    with pytest.raises(ValueError, match="--qualification"):
        training.run_training(Path(data_dir), cfg_path, "main", tmp_path / "out_missing")

    # Mock QLoRA runtime + qualification verification to verify the complete bridge -> adapter_spec.json -> verify_adapter
    tiny_cfg = LlamaConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    qual_dir = tmp_path / "qual"
    qual_dir.mkdir()
    qual_receipt = qual_dir / "training_qualification.json"
    qual_receipt.write_text(json.dumps({"profile_id": "cuda_bnb_nf4_dpo_20261120"}))

    class FakeTok:
        eos_token = "[EOS]"
        eos_token_id = 2
        pad_token = None
        chat_template = "tpl"
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            text = " ".join(f"{m['role']} {m['content']}" for m in msgs)
            return text + (" assistant " if add_generation_prompt else " eos")
        def __call__(self, text, add_special_tokens=False):
            toks = [1] + [((sum(map(ord, w)) % 25) + 3) for w in text.split()]
            if text.endswith(" eos"):
                toks.append(2)
            return {"input_ids": toks}
        def save_pretrained(self, d):
            p = Path(d); p.mkdir(parents=True, exist_ok=True); (p / "tokenizer.json").write_text("{}")

    def _make_fake_model():
        torch.manual_seed(42)
        m = LlamaForCausalLM(tiny_cfg)
        m.is_loaded_in_4bit = True
        m.hf_device_map = {"": 0}
        return m

    @contextmanager
    def _no_disable():
        yield

    def _wrap_peft(base_model, lora=None, *, save_state=None):
        p = torch.nn.Parameter(torch.zeros((2, 8), dtype=torch.bfloat16))
        for param in base_model.parameters():
            param.requires_grad_(False)

        class Wrapped(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = base_model
                self.model = base_model.model
                self.lora_q = p
                self.config = base_model.config
                self.disable_adapter = _no_disable
            def enable_input_require_grads(self): pass
            def gradient_checkpointing_enable(self, **kw): pass
            def named_parameters(self, *a, **kw):
                yield "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight", self.lora_q
                for n, param in self.base.named_parameters():
                    yield f"base_model.model.{n}", param
            def forward(self, input_ids, **kw):
                out = self.base(input_ids=input_ids, **kw)
                out.logits = out.logits + (self.lora_q.float().sum() * 1e-4)
                return out
            def save_pretrained(self, dest, safe_serialization=True, save_embedding_layers=False):
                assert save_embedding_layers is False
                d = Path(dest); d.mkdir(parents=True, exist_ok=True)
                (d / "adapter_config.json").write_text(json.dumps({
                    "peft_type": "LORA", "task_type": "CAUSAL_LM",
                    "base_model_name_or_path": training.MODEL_ID,
                    "revision": getattr(lora, "revision", None),
                    "inference_mode": True, "bias": "none", "r": 2, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                }))
                header = {
                    f"{PREFIX}.lora_A.weight": {"dtype": "BF16", "shape": [2, 8], "data_offsets": [0, 32]},
                    f"{PREFIX}.lora_B.weight": {"dtype": "BF16", "shape": [8, 2], "data_offsets": [32, 64]},
                }
                raw_h = json.dumps(header, separators=(",", ":")).encode()
                raw_h += b" " * ((8 - len(raw_h) % 8) % 8)
                vals = struct.pack("<32H", *([0x3F80] * 32))
                (d / "adapter_model.safetensors").write_bytes(len(raw_h).to_bytes(8, "little") + raw_h + vals)
        return Wrapped()

    fake_torch = SimpleNamespace(
        long=torch.long, float32=torch.float32, float64=torch.float64, bfloat16=torch.bfloat16, uint8=torch.uint8,
        tensor=torch.tensor, isfinite=torch.isfinite, allclose=torch.allclose, no_grad=torch.no_grad,
        inference_mode=torch.inference_mode, sigmoid=torch.sigmoid, Generator=torch.Generator, randperm=torch.randperm,
        is_tensor=torch.is_tensor, nn=torch.nn, amp=SimpleNamespace(autocast=lambda *a, **k: nullcontext()),
        optim=torch.optim, cuda=SimpleNamespace(
            reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 100,
            max_memory_reserved=lambda: 200, empty_cache=lambda: None,
        ),
    )
    fake_runtime = {
        "dtype": "bfloat16", "quantization": "bnb_nf4_bf16_v1",
        "cuda_device": "cpu", "package_versions": {"peft": "0.21.3", "bitsandbytes": "0.50.2"},
    }
    monkeypatch.setattr(training, "_qlora_gpu_runtime", lambda cfg: (fake_torch, fake_runtime, fake_runtime))
    # This test executes an explicitly unquantized CPU fixture. Real placement
    # checks are exercised independently and cannot accept these CPU tensors.
    from telemetry_reasoning.models import device_placement
    monkeypatch.setattr(device_placement, "validate_single_cuda_placement", lambda *a, **kw: {'cpu_unit_fixture_only': True})
    monkeypatch.setattr(qual, "verify_qualification", lambda *a, **k: {"profile_id": "cuda_bnb_nf4_dpo_20261120"})
    monkeypatch.setattr(qual, "_parameter_hashes", lambda m, t, trainable: {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight": hashlib.sha256(m.lora_q.detach().view(torch.uint8).numpy().tobytes()).hexdigest()} if trainable else {"frozen": "0" * 64})
    monkeypatch.setattr(training, "_verify_cached_tokenizer", lambda cfg, tok: {
        "lock": {"model_id": training.MODEL_ID, "revision": training.MODEL_REVISION, "files": {"tokenizer.json": {"size_bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}}},
        "tokenizer_inventory_sha256": hashlib.sha256(b"{}").hexdigest(),
        "chat_template_sha256": hashlib.sha256(b"tpl").hexdigest(),
    })

    mods = {
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTok()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: _make_fake_model()),
            BitsAndBytesConfig=lambda **kw: SimpleNamespace(**kw),
            set_seed=lambda s: None,
        ),
        "peft": SimpleNamespace(
            LoraConfig=lambda **kw: SimpleNamespace(**kw),
            get_peft_model=lambda b, l: _wrap_peft(b, l),
            PeftModel=SimpleNamespace(from_pretrained=lambda b, p, **kw: _wrap_peft(b)),
        ),
    }
    monkeypatch.setattr(training.importlib, "import_module", lambda n: mods[n])
    monkeypatch.setattr(qlora_dpo, "decoupled_dpo_backward_step", lambda m, *a, **kw: (m.lora_q.grad.__setitem__(slice(None), 1.0) if m.lora_q.grad is not None else setattr(m.lora_q, "grad", torch.ones_like(m.lora_q))) or {"loss": 0.5, "chosen_logp": -1.0, "rejected_logp": -2.0, "margin": 1.0})

    saved_q_holder = {}
    orig_wrap = mods["peft"].get_peft_model
    def _wrap_track(b, l):
        w = orig_wrap(b, l)
        saved_q_holder["w"] = w
        return w
    def _reload_track(b, p, **kw):
        w = _wrap_peft(b)
        with torch.no_grad():
            w.lora_q.copy_(saved_q_holder["w"].lora_q)
        return w
    mods["peft"].get_peft_model = _wrap_track
    mods["peft"].PeftModel.from_pretrained = _reload_track

    out_dir = tmp_path / "trained"
    report = training.run_training(Path(data_dir), cfg_path, "main", out_dir, qualification_path=qual_receipt)
    assert report["status"] == "completed" and report["parameter_update_verified"] and report["save_reload_verified"]
    spec_path = out_dir / "adapter_spec.json"
    assert spec_path.is_file()
    verified_spec = adapters.verify_adapter(spec_path, expected=report["adapter_compatibility"])
    assert verified_spec.spec.quantization == "bnb_nf4_bf16_v1" and verified_spec.spec.bitsandbytes_version == "0.50.2"

    # Regression: if verify_adapter fails after writing adapter_spec.json, the
    # failure handler must remove the stale adapter_spec.json and mark failed.
    monkeypatch.setattr(adapters, "verify_adapter", lambda *a, **kw: (_ for _ in ()).throw(ValueError("forced post-write validation error")))
    fail_dir = tmp_path / "trained_fail"
    with pytest.raises(ValueError, match="forced post-write validation error"):
        training.run_training(Path(data_dir), cfg_path, "main", fail_dir, qualification_path=qual_receipt)
    assert not (fail_dir / "adapter_spec.json").exists()
    failed_receipt = json.loads((fail_dir / "training_run_manifest.json").read_text())
    assert failed_receipt["status"] == "failed" and failed_receipt["optimizer_acceptance"] == "not_accepted"


# --------------------------------------------------------------------------- #
# 4. Evaluation completeness, paired grouped bootstrap & review UI zero-leak
# --------------------------------------------------------------------------- #
def test_evaluate_completion_metadata_and_paired_bootstrap():
    truth = [TruthRecord(f"p{i}", "pick_up_object", "grasp", "position_error") for i in range(4)]
    groups = {"p0": "g0", "p1": "g0", "p2": "g1", "p3": "g1"}
    recs_a = [PredictionRecord(pair_id=t.pair_id, model_variant="main", predicted_failure_mode=None,
                               predicted_subtask=None, explanation="uncertain", evidence=[], status="abstain", backend="hf")
              for t in truth]
    recs_b = [PredictionRecord(pair_id=t.pair_id, model_variant="main", predicted_failure_mode="position_error",
                               predicted_subtask="grasp", explanation="position error", evidence=[], status="ok", backend="hf")
              for t in truth]
    idx_b = index_predictions(PredictionFile(records=recs_b), [t.pair_id for t in truth])
    comp_meta = {
        ("p0", "main"): {"explanation_termination": "natural_model_choice", "output_tokens": 50},
        ("p1", "main"): {"explanation_termination": "forced_budget_closure", "output_tokens": 200},
    }
    res = evaluate(truth, idx_b, EvalConfig(), variants=["main"], initial_condition_ids=groups, completion_metadata=comp_meta)
    assert res["variants"]["main"]["explanation_completeness_evaluated"] is True
    assert res["variants"]["main"]["explanation_completeness"]["natural_model_choice"] == 1
    assert res["variants"]["main"]["explanation_completeness"]["forced_budget_closure"] == 1

    pairs_a = [(t, _outcome(r)) for t, r in zip(truth, recs_a)]
    pairs_b = [(t, _outcome(r)) for t, r in zip(truth, recs_b)]
    delta = paired_grouped_delta_uncertainty(pairs_a, pairs_b, groups, repeats=200, seed=723)
    assert delta["deltas"]["joint_accuracy"]["delta"] == pytest.approx(1.0)
    assert delta["deltas"]["joint_accuracy"]["ci_excludes_zero"] is True


def test_render_review_ui_never_opens_private_keys_and_splits_cleanly(tmp_path):
    truth = [TruthRecord(f"pair_{i}", "pick_up_object", "grasp", "position_error") for i in range(4)]
    recs = [
        PredictionRecord(
            pair_id=f"pair_{i}", model_variant="main",
            predicted_failure_mode=None if i == 0 else "position_error",
            predicted_subtask=None if i == 0 else "grasp",
            explanation="uncertain" if i == 0 else "grasp shifted",
            evidence=[], status="abstain" if i == 0 else "ok", backend="hf",
        )
        for i in range(4)
    ]
    src = tmp_path / "preds.jsonl"
    src.write_text("".join(r.model_dump_json() + "\n" for r in recs))
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"backend": "hf", "synthetic": False}))
    views = {f"pair_{i}": {"pair_id": f"pair_{i}", "task": "pick_up_object", "overall_goal": "pick", "subtasks": []} for i in range(4)}
    pkt = tmp_path / "pkt"
    export_explanation_packet(
        truth, index_predictions(PredictionFile(records=recs), [t.pair_id for t in truth]),
        ["main"], pkt, source_files=[src], run_files=[run], views=views, config=RubricConfig(n_pairs=4),
    )
    for private in ("rubric_key.json", "private_key.jsonl", "key.json"):
        if (pkt / private).exists():
            (pkt / private).unlink()

    out_ui = tmp_path / "ui"
    receipt = render_review_ui.render_review_ui(
        packet_dir=pkt, output_dir=out_ui, reviewers=["alice", "bob"], overlap_count=2, seed=723,
    )
    assert receipt["reviewer_files_only"] is True
    assert receipt["reviewers"]["alice"]["n_items"] == 3 and receipt["reviewers"]["bob"]["n_items"] == 3
    overlap = set(receipt["reviewers"]["alice"]["item_ids"]) & set(receipt["reviewers"]["bob"]["item_ids"])
    assert len(overlap) == 2
    assert (out_ui / "workbook_alice.html").is_file() and (out_ui / "workbook_bob.md").is_file()


def test_render_preference_review_ui_zero_leak_and_summary(training_case, tmp_path):
    from telemetry_reasoning.models.preference_review import export_preference_packet

    splits = training_case["manifest"]["splits"]
    transport = [r for r in splits["splits"]["train"] if r["task"] == Task.TRANSPORT_OBJECT.value]
    splits["splits"]["dev"] = transport
    splits["splits"]["train"] = [r for r in splits["splits"]["train"] if r not in transport]
    splits["condition_assignments"][Task.TRANSPORT_OBJECT.value] = {"train": [], "dev": ["7"], "test": []}
    training_case["write"]()

    candidates = []
    for split in ("train", "dev"):
        for src_row in training_case["manifest"]["splits"]["splits"][split]:
            candidates.append({
                "task": src_row["task"], "pair_id": src_row["pair_id"], "model_variant": "main",
                "candidates": [
                    {"response": pref_response(txt),
                     "source": {"kind": "proposed", "proposal_id": f"{src_row['task']}-{i}", "rationale": "Test preference item."}}
                    for i, txt in enumerate(("Cause unclear.", "Insufficient retained telemetry."))
                ],
            })
    cand_path = tmp_path / "cands.jsonl"
    cand_path.write_text("".join(json.dumps(row) + "\n" for row in candidates))
    pkt = tmp_path / "pref_pkt"
    export_preference_packet(
        training_case["root"], cand_path, training_case["manifest_path"], pkt,
        scope="Unit preference packet test",
    )
    (pkt / "private_key.jsonl").unlink()
    out_ui = tmp_path / "pref_ui"
    receipt = render_review_ui.render_review_ui(packet_dir=pkt, output_dir=out_ui)
    assert receipt["kind"] == "preference_review_workbooks"
    html_text = (out_ui / "workbook.html").read_text(encoding="utf-8")
    assert "choicesHtml" in html_text and "Download decisions_all.jsonl" in html_text
    assert "proposal_id" not in html_text and "same-local-id" not in html_text


def test_compare_conditions_and_compare_protocols_refuse_stub_and_emit_outputs(tmp_path, monkeypatch):
    import compare_conditions  # noqa: E402

    # Compare protocols rejects synthetic stub unless --allow-synthetic
    monkeypatch.setattr(compare_protocols.exp, "verify_experiment", lambda b: {
        "split": "dev", "scope": "s", "pair_counts": {"pick_up_object": 1, "transport_object": 1},
        "files": {}, "tokenizer": {}, "condition": {"name": "base", "variants": ["main"]},
        "token_budget": [],
    })
    monkeypatch.setattr(compare_protocols.er, "verify_gpu_results", lambda *a, **kw: {
        "backend": "stub", "synthetic": True, "real_model_acceptance": False, "request_coverage": {},
    })
    with pytest.raises(ValueError, match="never stubs"):
        compare_protocols.compare_protocols(
            baseline_bundle=tmp_path, baseline_results=tmp_path,
            constrained_bundle=tmp_path, constrained_results=tmp_path,
        )

    # Compare conditions produces JSON, CSV, and plot cleanly
    b_dis, b_en = tmp_path / "b_dis", tmp_path / "b_en"
    r_dis, r_en = tmp_path / "r_dis", tmp_path / "r_en"
    for root in (b_dis, b_en, r_dis, r_en):
        for t in ("pick_up_object", "transport_object"):
            (root / "tasks" / t).mkdir(parents=True, exist_ok=True)
            (root / t / "inference").mkdir(parents=True, exist_ok=True)
    subtask_for = {"pick_up_object": "grasp", "transport_object": "reach_target"}
    for b in (b_dis, b_en):
        (b / "configs").mkdir()
        (b / "configs/eval.yaml").write_text(Path("configs/eval-study-v1.yaml").read_text())
        (b / "bundle_manifest.json").write_text(json.dumps({"llm_config": {"quantization": "bnb_nf4_bf16_v1"}}))
        for t in ("pick_up_object", "transport_object"):
            (b / "tasks" / t / "metadata.csv").write_text(f"pair_id,task,failed_subtask,failure_mode\np0,{t},{subtask_for[t]},position_error\n")
            (b / "tasks" / t / "task_manifest.json").write_text(json.dumps({
                "pairs": {"p0": {"split": "dev", "initial_condition_id": "0"}}
            }))
    for r, status, mode in ((r_dis, "abstain", None), (r_en, "ok", "position_error")):
        for t in ("pick_up_object", "transport_object"):
            rec = PredictionRecord(
                pair_id="p0", model_variant="main", predicted_failure_mode=mode,
                predicted_subtask=None if mode is None else subtask_for[t],
                explanation="diag", evidence=[], status=status, backend="hf",
            )
            (r / t / "inference/main.jsonl").write_text(rec.model_dump_json() + "\n")

    monkeypatch.setattr(compare_conditions, "verify_matched_conditions", lambda *a, **kw: {
        "runtime_by_task": {"pick_up_object": {"quantization": "bnb_nf4_bf16_v1"}},
    })
    monkeypatch.setattr(compare_conditions.exp, "verify_experiment", lambda b: {"split": "dev"})
    out_cmp = tmp_path / "cond_out"
    res = compare_conditions.compare_conditions(
        disabled_bundle=b_dis, disabled_results=r_dis,
        enabled_bundle=b_en, enabled_results=r_en,
        output_dir=out_cmp, repeats=50,
    )
    assert res["pooled"]["deltas"]["joint_accuracy"]["delta"] == pytest.approx(1.0)
    assert (out_cmp / "condition_comparison.json").is_file()
    assert (out_cmp / "condition_comparison.csv").is_file()
    assert (out_cmp / "plots/condition_comparison.png").is_file()
