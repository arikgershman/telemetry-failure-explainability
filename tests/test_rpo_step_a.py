"""Comprehensive CPU tests for Step-A RPO math, config validation, training loop, and R13 4-way pipeline.

All tests execute on CPU using explicit synthetic fixtures; no GPU execution or model quality claim is asserted here.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scripts import execute_rpo_step_a as r13_exec
from scripts import prepare_rpo_step_a as r13_prep
from scripts import verify_rpo_step_a as r13_verify
from telemetry_reasoning.eval.review import fingerprint
from telemetry_reasoning.models import adapters, qlora_dpo, training, training_qualification as qualification
from telemetry_reasoning.models.adapters import verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, load_llm_config
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.training import TrainingConfig, load_training_config
from telemetry_reasoning.models.training_data import prepare_training_data
from telemetry_reasoning.schemas import Task

from test_adapters import PREFIX, adapter, hashed, rebind  # noqa: F401
from test_dpo_pilot_runner import kernel
from test_round2_rollout_and_review import _write_arm_outputs
from test_training_data import case as training_case, tree_for  # noqa: F401
from test_verify_dpo_pilot import archive_for, freeze_source, write

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# 1. Exact decoupled RPO + prefix-weighted gradient equivalence
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("length_normalize", [False, True])
@pytest.mark.parametrize("sft_loss_weight", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("prefix_cfg", [(0, 1.0), (2, 8.0), (10, 4.0)])
def test_decoupled_rpo_and_prefix_weighting_matches_full_logits_on_llama(
    length_normalize: bool,
    sft_loss_weight: float,
    prefix_cfg: tuple[int, float],
):
    prefix_tokens, prefix_mult = prefix_cfg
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
    chosen = [24, 29, 33, 41, 2]
    rejected = [31, 35, 39, 2]
    beta = 2.0 if length_normalize else 0.1
    accum = 4

    def _ref_score(model_obj, comp_ids):
        x = torch.tensor([prompt + comp_ids], dtype=torch.long)
        logits = model_obj(input_ids=x, use_cache=False).logits[:, len(prompt) - 1:-1, :].float()
        per_tok = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 48), torch.tensor(comp_ids, dtype=torch.long), reduction="none",
        )
        w = qlora_dpo.build_completion_weights(
            len(comp_ids), prefix_tokens=prefix_tokens, prefix_weight_multiplier=prefix_mult,
        )
        wt = torch.ones(len(comp_ids), dtype=torch.float32) if w is None else torch.tensor(w, dtype=torch.float32)
        weighted = -(per_tok * wt).sum()
        return (weighted / wt.sum() if length_normalize else weighted), float(wt.sum().item())

    # Reference scores slightly perturbed from initial policy so margin != 0.
    with torch.no_grad():
        init_c, wc_sum = _ref_score(m_full, chosen)
        init_r, _ = _ref_score(m_full, rejected)
    ref_c = float(init_c.item()) - 0.35
    ref_r = float(init_r.item()) + 0.20

    sc, _ = _ref_score(m_full, chosen)
    sr, _ = _ref_score(m_full, rejected)
    dpo_ref = -torch.nn.functional.logsigmoid(torch.tensor(beta, dtype=torch.float64) * ((sc.double() - ref_c) - (sr.double() - ref_r)))
    nll_ref = -sc.double() if length_normalize else (-sc.double() / wc_sum)
    loss_ref = dpo_ref + sft_loss_weight * nll_ref
    (loss_ref / accum).backward()

    stats = qlora_dpo.decoupled_dpo_backward_step(
        m_dec,
        {"prompt_ids": prompt, "chosen_ids": chosen, "rejected_ids": rejected},
        ref_chosen_logp=ref_c, ref_rejected_logp=ref_r,
        beta=beta, accum_divisor=accum, device="cpu", torch_mod=torch,
        sft_loss_weight=sft_loss_weight,
        length_normalize=length_normalize,
        prefix_tokens=prefix_tokens,
        prefix_weight_multiplier=prefix_mult,
    )
    max_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_full.parameters(), m_dec.parameters())
        if p1.requires_grad
    )
    assert abs(float(loss_ref.item()) - stats["loss"]) < 1e-6
    assert abs(float(dpo_ref.item()) - stats["dpo_loss"]) < 1e-6
    assert abs(float(nll_ref.item()) - stats["nll_loss"]) < 1e-6
    assert max_grad_diff < 1e-6


def test_rpo_with_header_weighting_lifts_chosen_and_prefix_tokens_faster_than_pure_dpo():
    cfg = LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    prompt = [1, 3, 4, 5, 6]
    # 3 prefix diagnosis tokens + 15 body tokens + EOS.
    chosen = [10, 11, 12] + [20, 21, 22, 23, 24] * 3 + [2]
    rejected = [15, 16, 17] + [25, 26, 27, 28, 29] * 2 + [2]
    seq = {"prompt_ids": prompt, "chosen_ids": chosen, "rejected_ids": rejected}

    class PeftStub(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        @contextmanager
        def disable_adapter(self):
            yield

        def forward(self, **kwargs):
            return self.inner(**kwargs)

    def _run_objective(*, sft_w: float, length_norm: bool, beta: float, pref_toks: int, pref_mult: float):
        torch.manual_seed(723)
        model = PeftStub(LlamaForCausalLM(cfg))
        for p in model.parameters():
            p.requires_grad_(True)
        refs = qlora_dpo.precompute_reference_logps(
            model, [seq], device="cpu", torch_mod=torch,
            length_normalize=length_norm, prefix_tokens=pref_toks, prefix_weight_multiplier=pref_mult,
        )
        # Measure initial prefix-only log-prob on chosen[:3].
        with torch.no_grad():
            p0 = float(qlora_dpo.completion_logp(
                model, prompt, chosen[:3], device="cpu", torch_mod=torch, length_normalize=True,
            ).item())
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
        for _ in range(8):
            opt.zero_grad(set_to_none=True)
            qlora_dpo.decoupled_dpo_backward_step(
                model, seq, ref_chosen_logp=refs[0][0], ref_rejected_logp=refs[0][1],
                beta=beta, accum_divisor=1, device="cpu", torch_mod=torch,
                sft_loss_weight=sft_w, length_normalize=length_norm,
                prefix_tokens=pref_toks, prefix_weight_multiplier=pref_mult,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            p1 = float(qlora_dpo.completion_logp(
                model, prompt, chosen[:3], device="cpu", torch_mod=torch, length_normalize=True,
            ).item())
        ev = qlora_dpo.evaluate_dpo_split(
            model, [seq], refs, beta=beta, device="cpu", torch_mod=torch,
            sft_loss_weight=sft_w, length_normalize=length_norm,
            prefix_tokens=pref_toks, prefix_weight_multiplier=pref_mult,
        )
        return p1 - p0, ev

    pure_prefix_gain, pure_ev = _run_objective(
        sft_w=0.0, length_norm=False, beta=0.1, pref_toks=0, pref_mult=1.0,
    )
    rpo_prefix_gain, rpo_ev = _run_objective(
        sft_w=1.0, length_norm=True, beta=2.0, pref_toks=3, pref_mult=8.0,
    )
    assert rpo_ev["eval_chosen_logp_delta"] > 0.0
    assert rpo_ev["eval_reward_accuracy"] == pytest.approx(1.0)
    assert rpo_prefix_gain > 0.0
    assert rpo_prefix_gain > pure_prefix_gain


# --------------------------------------------------------------------------- #
# 2. Cosine LR schedule + TrainingConfig validation
# --------------------------------------------------------------------------- #
def test_scheduled_learning_rate_constant_and_cosine_warmup():
    assert qlora_dpo.scheduled_learning_rate(5e-6, 0, 24, schedule="constant", warmup_steps=0) == pytest.approx(5e-6)
    assert qlora_dpo.scheduled_learning_rate(5e-6, 23, 24, schedule="constant", warmup_steps=0) == pytest.approx(5e-6)
    with pytest.raises(ValueError, match="warmup_steps == 0"):
        qlora_dpo.scheduled_learning_rate(5e-6, 0, 24, schedule="constant", warmup_steps=2)

    lrs = [
        qlora_dpo.scheduled_learning_rate(2e-5, i, 24, schedule="cosine", warmup_steps=2)
        for i in range(24)
    ]
    assert lrs[0] == pytest.approx(1e-5)
    assert lrs[1] == pytest.approx(2e-5)
    assert lrs[-1] == pytest.approx(2e-6)
    assert all(lrs[i] >= lrs[i + 1] for i in range(1, 23))

    # Single-step edge case with warmup_steps=0
    assert qlora_dpo.scheduled_learning_rate(2e-5, 0, 1, schedule="cosine", warmup_steps=0) == pytest.approx(2e-5)


def test_step_a_training_config_alignment_and_strict_validation():
    train_cfg = load_training_config(ROOT / r13_prep.TRAIN_CONFIG)
    llm_cfg = load_llm_config(ROOT / r13_prep.INFERENCE_CONFIG)
    r13_prep._check_config_alignment(ROOT / r13_prep.TRAIN_CONFIG, ROOT / r13_prep.INFERENCE_CONFIG)
    assert train_cfg.profile == "cuda_bnb_nf4_dpo_20261120"
    assert train_cfg.quantization == llm_cfg.quantization == "bnb_nf4_bf16_v1"
    assert train_cfg.max_length == llm_cfg.context_window_tokens == 49152
    assert train_cfg.learning_rate == pytest.approx(2e-5)
    assert train_cfg.lr_schedule == "cosine"
    assert train_cfg.warmup_steps == 2
    assert train_cfg.beta == pytest.approx(2.0)
    assert train_cfg.sft_loss_weight == pytest.approx(1.0)
    assert train_cfg.length_normalize_dpo is True
    assert train_cfg.prefix_tokens == 21
    assert train_cfg.prefix_weight_multiplier == pytest.approx(8.0)
    assert train_cfg.epochs == 3.0
    assert train_cfg.gradient_accumulation_steps == 4

    # All existing historical configs remain valid with default pure-DPO fields.
    for old_yaml in (
        "configs/training-gpu.yaml",
        "configs/training-qualification-v1.yaml",
        "configs/training-qualification-qlora-v1.yaml",
        "configs/training-dpo-pilot-49k-v1.yaml",
        "configs/training-dpo-round2-49k-v1.yaml",
    ):
        old_cfg = load_training_config(ROOT / old_yaml)
        assert old_cfg.sft_loss_weight == 0.0
        assert old_cfg.length_normalize_dpo is False
        assert old_cfg.prefix_tokens == 0
        assert old_cfg.prefix_weight_multiplier == 1.0
        assert old_cfg.lr_schedule == "constant"
        assert old_cfg.warmup_steps == 0

    # Misconfigurations must fail closed.
    base_qlora = dict(profile="cuda_bnb_nf4_dpo_20261120", quantization="bnb_nf4_bf16_v1")
    with pytest.raises(ValueError, match="prefix_tokens"):
        TrainingConfig(**base_qlora, prefix_tokens=21, prefix_weight_multiplier=1.0)
    with pytest.raises(ValueError, match="prefix_tokens"):
        TrainingConfig(**base_qlora, prefix_tokens=0, prefix_weight_multiplier=8.0)
    with pytest.raises(ValueError, match="length_normalize_dpo"):
        TrainingConfig(**base_qlora, beta=2.0, length_normalize_dpo=False)
    with pytest.raises(ValueError, match="warmup_steps"):
        TrainingConfig(**base_qlora, lr_schedule="constant", warmup_steps=2)
    with pytest.raises(ValueError, match="does not support"):
        TrainingConfig(profile="legacy_cuda_bf16_dpo_v1", quantization="none", sft_loss_weight=1.0)


# --------------------------------------------------------------------------- #
# 3. End-to-end QLoRA training loop passes RPO kwargs, cosine LR, and step_history
# --------------------------------------------------------------------------- #
def test_qlora_training_passes_rpo_kwargs_to_all_calls_and_logs_step_history(training_case, tmp_path, monkeypatch):
    for rec in training_case["records"]:
        prov = rec["preference_provenance"]
        prov.pop("generator_id")
        prov.update(kind="human_reviewed", reviewer_id="unit-fixture", reviewed_at="2026-11-28T00:00:00Z")
    splits = training_case["manifest"]["splits"]
    transport = [r for r in splits["splits"]["train"] if r["task"] == Task.TRANSPORT_OBJECT.value]
    splits["splits"]["dev"] = transport
    splits["splits"]["train"] = [r for r in splits["splits"]["train"] if r not in transport]
    splits["condition_assignments"][Task.TRANSPORT_OBJECT.value] = {"train": [], "dev": ["7"], "test": []}
    training_case["write"]()
    prepare_training_data(
        training_case["root"], training_case["prefs"], training_case["manifest_path"],
        training_case["output"], response_serialization="observed_json_v2",
    )
    data_dir = training_case["output"]
    cfg_path = ROOT / r13_prep.TRAIN_CONFIG

    tiny_cfg = LlamaConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )
    qual_receipt = tmp_path / "training_qualification.json"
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
        return m

    @contextmanager
    def _no_disable():
        yield

    def _wrap_peft(base_model, lora=None):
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
    from telemetry_reasoning.models import device_placement
    monkeypatch.setattr(device_placement, "validate_single_cuda_placement", lambda *a, **kw: {"cpu_unit_fixture_only": True})
    monkeypatch.setattr(qualification, "verify_qualification", lambda *a, **k: {"profile_id": "cuda_bnb_nf4_dpo_20261120"})
    monkeypatch.setattr(
        qualification, "_parameter_hashes",
        lambda m, t, trainable: (
            {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight":
             hashlib.sha256(m.lora_q.detach().view(torch.uint8).numpy().tobytes()).hexdigest()}
            if trainable else {"frozen": "0" * 64}
        ),
    )
    monkeypatch.setattr(training, "_verify_cached_tokenizer", lambda cfg, tok: {
        "lock": {"model_id": training.MODEL_ID, "revision": training.MODEL_REVISION,
                 "files": {"tokenizer.json": {"size_bytes": 2, "sha256": hashlib.sha256(b"{}").hexdigest()}}},
        "tokenizer_inventory_sha256": hashlib.sha256(b"{}").hexdigest(),
        "chat_template_sha256": hashlib.sha256(b"tpl").hexdigest(),
    })

    saved_q_holder = {}
    def _wrap_track(b, l):
        w = _wrap_peft(b, l)
        saved_q_holder["w"] = w
        return w
    def _reload_track(b, p, **kw):
        w = _wrap_peft(b)
        with torch.no_grad():
            w.lora_q.copy_(saved_q_holder["w"].lora_q)
        return w

    mods = {
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTok()),
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **kw: _make_fake_model()),
            BitsAndBytesConfig=lambda **kw: SimpleNamespace(**kw),
            set_seed=lambda s: None,
        ),
        "peft": SimpleNamespace(
            LoraConfig=lambda **kw: SimpleNamespace(**kw),
            get_peft_model=_wrap_track,
            PeftModel=SimpleNamespace(from_pretrained=_reload_track),
        ),
    }
    monkeypatch.setattr(training.importlib, "import_module", lambda n: mods[n])

    recorded_ref_calls = []
    orig_precompute = qlora_dpo.precompute_reference_logps
    def _spy_precompute(*a, **kw):
        recorded_ref_calls.append({k: kw.get(k) for k in ("length_normalize", "prefix_tokens", "prefix_weight_multiplier")})
        return orig_precompute(*a, **kw)
    monkeypatch.setattr(qlora_dpo, "precompute_reference_logps", _spy_precompute)

    recorded_step_calls = []
    orig_step = qlora_dpo.decoupled_dpo_backward_step
    def _spy_step(*a, **kw):
        recorded_step_calls.append({k: kw.get(k) for k in ("beta", "sft_loss_weight", "length_normalize", "prefix_tokens", "prefix_weight_multiplier")})
        return orig_step(*a, **kw)
    monkeypatch.setattr(qlora_dpo, "decoupled_dpo_backward_step", _spy_step)

    out_dir = tmp_path / "trained-rpo"
    report = training.run_training(Path(data_dir), cfg_path, "main", out_dir, qualification_path=qual_receipt)
    assert report["status"] == "completed"
    # Initial train + dev precompute + post-training frozen-reference recheck ALL received exact RPO kwargs!
    assert len(recorded_ref_calls) >= 3
    assert all(c == {"length_normalize": True, "prefix_tokens": 21, "prefix_weight_multiplier": 8.0} for c in recorded_ref_calls)
    assert recorded_step_calls and all(
        c == {"beta": 2.0, "sft_loss_weight": 1.0, "length_normalize": True, "prefix_tokens": 21, "prefix_weight_multiplier": 8.0}
        for c in recorded_step_calls
    )
    ref_doc = json.loads((out_dir / "ref_log_probs.json").read_text())
    assert ref_doc["length_normalize_dpo"] is True
    assert ref_doc["prefix_tokens"] == 21
    assert ref_doc["prefix_weight_multiplier"] == pytest.approx(8.0)
    assert "step_history" in report and len(report["step_history"]) == report["optimizer_steps"]
    assert "eval_chosen_logp_delta" in report["metrics"]
    assert "eval_rejected_logp_delta" in report["metrics"]
    assert "eval_dpo_loss" in report["metrics"] and "eval_nll_loss" in report["metrics"]
    assert adapters.verify_adapter(out_dir / "adapter_spec.json", expected=report["adapter_compatibility"])


def test_qlora_qualification_operations_passes_rpo_kwargs_end_to_end(tmp_path, monkeypatch):
    """Exercise training_qualification._run_qlora_operations directly with the Step-A RPO config."""
    cfg_path = ROOT / r13_prep.TRAIN_CONFIG
    config = load_training_config(cfg_path)
    tiny_cfg = LlamaConfig(
        vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
    )

    class FakeTok:
        eos_token = "[EOS]"
        eos_token_id = 2
        pad_token = "[EOS]"
        chat_template = "tpl"
        def save_pretrained(self, d):
            p = Path(d); p.mkdir(parents=True, exist_ok=True); (p / "tokenizer.json").write_text("{}")

    @contextmanager
    def _no_disable():
        yield

    saved_q_holder = {}

    def _wrap(base_model, lora=None, *, copy_from_saved=False):
        p = torch.nn.Parameter(torch.zeros((2, 8), dtype=torch.float32))
        if copy_from_saved:
            with torch.no_grad():
                p.copy_(saved_q_holder["w"].lora_q)
        for param in base_model.parameters():
            param.requires_grad_(False)

        class Wrapped(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = base_model
                self.model = base_model.model
                self.lora_q = p
                self.config = base_model.config
                self.is_gradient_checkpointing = True
                self.disable_adapter = _no_disable
            def enable_input_require_grads(self): pass
            def gradient_checkpointing_enable(self, **kw): pass
            def named_parameters(self, *a, **kw):
                yield "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight", self.lora_q
                for n, param in self.base.named_parameters():
                    yield f"base_model.model.{n}", param
            def forward(self, input_ids, **kw):
                out = self.base(input_ids=input_ids, **kw)
                out.logits = out.logits + (self.lora_q.float().sum() * 1e-3)
                return out
            def save_pretrained(self, dest, safe_serialization=True, save_embedding_layers=False):
                d = Path(dest); d.mkdir(parents=True, exist_ok=True)
                (d / "adapter_config.json").write_text(json.dumps({
                    "peft_type": "LORA", "task_type": "CAUSAL_LM",
                    "base_model_name_or_path": config.model_id,
                    "revision": getattr(lora, "revision", None),
                    "inference_mode": True,
                }))
        w = Wrapped()
        if not copy_from_saved:
            saved_q_holder["w"] = w
        return w

    def _factory():
        torch.manual_seed(723)
        return LlamaForCausalLM(tiny_cfg)

    class _FakeLoraConfig:
        def __init__(self, **kw):
            for k, v in kw.items():
                setattr(self, k, v)

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base, path, **kw):
            return _wrap(base, copy_from_saved=True)

    fake_peft = SimpleNamespace(
        LoraConfig=_FakeLoraConfig,
        PeftModel=_FakePeftModel,
        get_peft_model=lambda b, l: _wrap(b, l),
    )
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    ref_calls = []
    orig_pre = qualification.precompute_reference_logps
    def _spy_pre(*a, **kw):
        ref_calls.append({k: kw.get(k) for k in ("length_normalize", "prefix_tokens", "prefix_weight_multiplier")})
        return orig_pre(*a, **kw)
    monkeypatch.setattr(qualification, "precompute_reference_logps", _spy_pre)

    sequences = {
        "train": [
            {"prompt_ids": [1, 3, 4, 5], "chosen_ids": [6, 7, 8, 9, 2], "rejected_ids": [10, 11, 12, 2]},
        ],
        "dev": [
            {"prompt_ids": [1, 3, 4, 6], "chosen_ids": [7, 8, 9, 10, 2], "rejected_ids": [11, 12, 13, 2]},
        ],
    }
    out_dir = tmp_path / "qual-out"
    out_dir.mkdir()
    runtime = {"device": "cpu", "dtype": "float32", "quantization": config.quantization, "sdk_implementation_sha256": {}}
    measurements = qualification._run_qlora_operations(
        _factory, FakeTok(), sequences, {"train": [], "dev": []}, config, out_dir, torch, runtime,
    )
    assert measurements["optimizer_steps"] == 1
    assert measurements["adapter_save_reload_inference_matched"] is True
    assert measurements["frozen_base_unchanged"] is True
    assert len(ref_calls) == 3  # train + dev + reference_recheck
    assert all(c == {"length_normalize": True, "prefix_tokens": 21, "prefix_weight_multiplier": 8.0} for c in ref_calls)
    eff = measurements["effective_trainer_arguments"]
    assert eff["sft_loss_weight"] == pytest.approx(1.0)
    assert eff["length_normalize_dpo"] is True
    assert eff["prefix_tokens"] == 21
    assert eff["prefix_weight_multiplier"] == pytest.approx(8.0)
    assert eff["lr_schedule"] == "cosine"
    assert eff["warmup_steps"] == 2
    assert "eval_chosen_logp_delta" in measurements["dev_metrics"]
    ref_doc = json.loads((out_dir / "ref_log_probs.json").read_text())
    assert ref_doc["length_normalize_dpo"] is True and ref_doc["prefix_tokens"] == 21


# --------------------------------------------------------------------------- #
# 4. R13 pipeline plan, shell runner, no-bytecode, and 4-way verifier
# --------------------------------------------------------------------------- #
def test_r13_plan_and_no_bytecode(tmp_path):
    job = tmp_path / "dpo-rpo-step-a-20261128-r13"
    stages = r13_exec.build_plan(job, "/fixture/python")
    assert [(s["name"], s["timeout_seconds"]) for s in stages] == [
        ("kernel", 180),
        ("qualification", 2400),
        ("training", 9000),
        ("dev-control-pick_up_object", 1800),
        ("dev-control-transport_object", 1800),
        ("dev-after-pick_up_object", 1800),
        ("dev-after-transport_object", 1800),
    ]
    train_argv = stages[2]["argv"]
    assert train_argv[train_argv.index("--adapter-id") + 1] == "main-dpo-rpo-step-a-20261128-r13"
    assert train_argv[train_argv.index("--config") + 1] == str(job.resolve() / r13_exec.TRAIN_CONFIG)

    frozen = tmp_path / "source"
    for name in ("src", "scripts", "configs"):
        shutil.copytree(ROOT / name, frozen / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    env = {**os.environ, "PYTHONPATH": str(frozen / "src"), "PYTHONNOUSERSITE": "1"}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    env.pop("PYTHONPYCACHEPREFIX", None)
    for script in ("execute_rpo_step_a.py", "prepare_rpo_step_a.py", "verify_rpo_step_a.py"):
        result = subprocess.run(
            [sys.executable, str(frozen / "scripts" / script), "--help"],
            env=env, cwd=frozen, capture_output=True, text=True, timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert not list(frozen.rglob("__pycache__"))
        assert not list(frozen.rglob("*.pyc"))


@pytest.mark.parametrize("failure,expected", [("", 0), ("train", 2), ("timeout", 124), ("tamper", 2)])
def test_r13_shell_runner_enforces_allocator_and_packages_return(tmp_path, failure, expected):
    for command in ("bash", "tar", "sha256sum"):
        if not shutil.which(command):
            pytest.skip(command + " required")
    home = tmp_path / "home"
    job = tmp_path / "dpo-rpo-step-a-20261128-r13"
    (job / "source").mkdir(parents=True)
    for rel in (
        "transfer_manifest.json",
        "inputs/reviewed-data/training_manifest.json",
        "inputs/tokenizer/tokenizer.json",
        "inputs/dev_eval_cohort.json",
    ):
        p = job / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
    digest_empty = hashlib.sha256(b"{}").hexdigest()
    (job / "SHA256SUMS").write_text(
        "".join(f"{digest_empty}  {rel}\n" for rel in (
            "inputs/dev_eval_cohort.json",
            "inputs/reviewed-data/training_manifest.json",
            "inputs/tokenizer/tokenizer.json",
            "transfer_manifest.json",
        ))
    )
    py = home / "CMSC723/training-capacity-20261121-r06/.venv-training/bin/python"
    py.parent.mkdir(parents=True)
    calls = tmp_path / "calls.jsonl"
    py.write_text("#!" + sys.executable + "\n" + """
import json, os, pathlib, sys
args = sys.argv[1:]
with open(os.environ['FIXTURE_CALLS'], 'a') as f:
    f.write(json.dumps({
        'argv': args,
        'allocator': {k: os.environ.get(k) for k in ['PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING']},
    }) + '\\n')
if args and args[0] == '-':
    sys.stdin.read()
    print('{}')
if args and args[0] == 'scripts/execute_rpo_step_a.py':
    root = pathlib.Path(args[args.index('--job-root') + 1])
    (root / 'results/train_run.json').write_text(json.dumps({'status': 'explicit_fixture_only'}))
    if os.environ['FIXTURE_FAILURE'] == 'tamper':
        (root / 'transfer_manifest.json').write_text('{"tampered":true}')
    elif os.environ['FIXTURE_FAILURE'] == 'train':
        sys.exit(2)
    elif os.environ['FIXTURE_FAILURE'] == 'timeout':
        sys.exit(124)
""")
    py.chmod(0o755)
    commands = tmp_path / "commands"
    commands.mkdir()
    for name, body in {
        "timeout": 'while [[ "$1" == --* ]]; do shift; done; shift; exec "$@"',
        "nvidia-smi": "echo fixture-snapshot; exit 1",
    }.items():
        target = commands / name
        target.write_text("#!/usr/bin/env bash\n" + body + "\n")
        target.chmod(0o755)
    env = dict(
        os.environ,
        HOME=str(home),
        PATH=str(commands) + os.pathsep + os.environ["PATH"],
        FIXTURE_CALLS=str(calls),
        FIXTURE_FAILURE=failure,
        PYTORCH_ALLOC_CONF="max_split_size_mb:64",
        PYTORCH_CUDA_ALLOC_CONF="backend:cudaMallocAsync",
        PYTORCH_NO_CUDA_MEMORY_CACHING="1",
    )
    env.pop("BNB_CUDA_VERSION", None)
    cmd = ["bash", str(ROOT / "scripts/run_rpo_step_a.sh"), "--reuse-training-env", str(py.parent.parent)]
    result = subprocess.run(cmd, cwd=job, env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == expected, result.stderr
    rows = [json.loads(line) for line in calls.read_text().splitlines()]
    assert all(r["allocator"] == {
        "PYTORCH_ALLOC_CONF": "expandable_segments:True",
        "PYTORCH_CUDA_ALLOC_CONF": None,
        "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
    } for r in rows)
    archive = home / "CMSC723/dpo-rpo-step-a-results-20261128-r13.tar.gz"
    with tarfile.open(archive) as tar:
        receipt = json.load(tar.extractfile("results/runner_exit.json"))
        assert receipt["script_exit_code"] == expected
        assert receipt["hard_limit_seconds"] == 14400
        assert receipt["input_hash_recheck_exit_code"] == (1 if failure == "tamper" else 0)


def _build_verified_r13_fixture(tmp_path: Path, adapter_fixture: dict):
    job = tmp_path / "dpo-rpo-step-a-20261128-r13"
    results = tmp_path / "returned/results"
    r11_results = tmp_path / "r11-returned/results"
    r12_results = tmp_path / "r12-returned/results"
    freeze_source(job)

    data = job / "inputs/reviewed-data"
    (data / "dpo").mkdir(parents=True)
    (data / "dpo/train.jsonl").write_text('{"fixture":1}\n', encoding="utf-8")
    (data / "dpo/dev.jsonl").write_text('{"fixture":1}\n', encoding="utf-8")
    (data / "training_manifest.json").write_bytes((adapter_fixture["root"] / "training_data_manifest.json").read_bytes())
    write(job / "plan.json", {"reviewed_rows": {"train": 1, "dev": 1}})

    config_path = job / r13_verify.TRAIN_CONFIG
    config = load_training_config(config_path)
    config_bytes = config_path.read_bytes()

    cfg = LLMConfig(
        quantization="bnb_nf4_bf16_v1", prompt_serialization="telemetry_columnar_v1",
        decoding_constraint="observed_json_v2", context_window_tokens=49152, max_new_tokens=2048,
    )
    dev_pairs, dev_equiv = [], []
    memberships = ["r09_dev_packet", "unreviewed_dev", "round2_dev_packet", "unreviewed_dev"]
    idx = 0
    for task in Task:
        for local_i, pid in enumerate(("0101", "0102")):
            tree = tree_for(task, pid)
            tree.subtasks[0].failure_samples[0].ee_pos[0] += 0.001 * (idx + 1)
            bt_path = job / "inputs/dev-eval" / task.value / "bt" / f"pair_{pid}_bt.json"
            bt_path.parent.mkdir(parents=True, exist_ok=True)
            bt_path.write_text(tree.model_dump_json(indent=2) + "\n", encoding="utf-8")
            prompt = build_prompt(tree, "main", serialization=cfg.prompt_serialization)
            dev_pairs.append({
                "task": task.value, "pair_id": pid, "split": "dev",
                "initial_condition_id": f"{50 + idx}", "failure_mode": tree.metadata.failure_mode.value,
                "input_tokens": 40, "prompt_sha256": prompt.prompt_sha256,
                "dev_membership": memberships[idx],
            })
            dev_equiv.append({
                "task": task.value, "canonical_pair_id": pid,
                "initial_condition_id": f"{50 + idx}", "failure_mode": tree.metadata.failure_mode.value,
                "prompt_sha256": prompt.prompt_sha256, "input_tokens": 40,
                "equivalent_pair_ids": [pid, f"{pid}b"] if local_i == 0 else [pid],
                "multiplicity": 2 if local_i == 0 else 1,
            })
            idx += 1
    write(job / "inputs/dev_eval_cohort.json", {
        "schema_version": 1, "dev_eval_pairs": dev_pairs, "dev_prompt_equivalence": dev_equiv,
    })

    qdir = results / "qualification"
    qdir.mkdir(parents=True)
    (qdir / "training_config.yaml").write_bytes(config_bytes)
    (qdir / "training_data_manifest.json").write_bytes((data / "training_manifest.json").read_bytes())
    (qdir / "optimizer.pt").write_bytes(b"explicit non-pickle optimizer fixture")
    runtime = dict(
        device="cuda", dtype="bfloat16", quantization=config.quantization,
        cuda_build="13.0", cuda_name="unit fixture only", cuda_capability=[12, 0],
        cuda_total_bytes=32 * 1024**3, package_versions=qualification.QLORA_PINS,
        sdk_implementation_sha256={}, attention_policy="sdpa_fused_only_no_math_fallback_v1",
        allocator={"backend": "native", "environment": r13_verify.ALLOCATOR_ENV},
    )
    sources = r13_verify._model_sources(job)
    implementation = {"/home/unit/job/source/src/telemetry_reasoning/models/" + name: value for name, value in sources.items()}
    qpath = qdir / "training_qualification.json"
    q_doc = dict(
        status="completed", synthetic=False, qualified_for_project_training=True,
        training_acceptance="reviewed_annotations_supplied", optimizer_acceptance="measured_reviewed_cuda_probe",
        profile_id=config.profile, qualification_scope="reviewed_export_cuda_optimizer_probe",
        model_variant="main", runtime=runtime, configuration=config.model_dump(mode="json"),
        implementation_sha256=implementation, config_sha256=fingerprint(config_path)["sha256"],
        input_sha256=r13_verify._hashes(data), rows={"train": 1, "dev": 1},
        artifacts={p.name: hashed(p) for p in qdir.iterdir()},
        measurements=dict(
            adapter_save_reload_inference_matched=True, frozen_base_unchanged=True,
            optimizer_steps=1, changed_trainable_parameters=["explicit_fixture_only"],
            optimizer_state_reloaded=True, activation_checkpointing_enabled_for_backward=True,
            frozen_reference_checks=[{"fixture": True}], all_train_dev_rows_token_and_mask_audited=2,
            losses=[1.8], gradient_norms=[1.2],
            dev_metrics={"eval_loss": 1.7, "eval_dpo_loss": 0.65, "eval_nll_loss": 1.05,
                         "eval_reward_accuracy": 1.0, "eval_margin": 0.1,
                         "eval_chosen_logp_delta": 0.08, "eval_rejected_logp_delta": -0.02},
            effective_trainer_arguments={
                "completion_only_lm_head": True, "ref_logps_precomputed": True, "quantization": config.quantization,
            },
            cuda_ooms=0, cuda_peak_allocated_bytes=1000, cuda_peak_reserved_bytes=2000,
        ),
    )
    write(qpath, q_doc)

    r13_train_dir = results / "training"
    shutil.copytree(adapter_fixture["root"], r13_train_dir)
    r13_adp = copy.deepcopy(adapter_fixture)
    r13_adp.update(root=r13_train_dir, path=r13_train_dir / "adapter_spec.json")
    compat = r13_adp["expected"]
    compat.update(
        base_model_id=config.model_id, base_revision=config.revision,
        tokenizer_id=config.model_id, tokenizer_revision=config.revision,
        quantization=config.quantization, dtype=config.dtype,
        prompt_serialization="telemetry_columnar_v1", output_protocol="observed_json_v2",
        response_policy="strict_json_v1",
    )
    r13_adp["spec"].update(compat, adapter_id="main-dpo-rpo-step-a-20261128-r13",
                           bitsandbytes_version=qualification.QLORA_PINS["bitsandbytes"])
    r13_adp["config"].update(base_model_name_or_path=config.model_id, revision=config.revision)
    r13_adp["receipt"]["adapter_compatibility"] = copy.deepcopy(compat)
    for name, raw in (("training_config.yaml", config_bytes), ("training_qualification.json", qpath.read_bytes())):
        (r13_train_dir / name).write_bytes(raw)
        r13_adp["spec"]["files"][name] = hashed(r13_train_dir / name)
    training_names = {
        "training.py", "training_data.py", "prompts.py", "llm.py", "qlora_dpo.py",
        "adapters.py", "training_qualification.py", "prompt_serialization.py", "constrained_bytes.py",
    }
    r13_adp["receipt"].update(
        input_sha256=r13_verify._hashes(data), config_sha256=fingerprint(config_path)["sha256"],
        training_config=config.model_dump(mode="json"), runtime=runtime,
        implementation_sha256={name: sources[name] for name in training_names},
        qualification_sha256=fingerprint(qpath)["sha256"], optimizer_steps=1,
        metrics={
            "train_pairs_seen": 3, "train_loss": 1.4, "train_dpo_loss": 0.45, "train_nll_loss": 0.95,
            "final_lr": 2e-6, "eval_loss": 1.25, "eval_dpo_loss": 0.35, "eval_nll_loss": 0.90,
            "eval_reward_accuracy": 1.0, "eval_margin": 0.52,
            "eval_chosen_logp_delta": 0.44, "eval_rejected_logp_delta": -0.08,
        },
        step_history=[{"step": 1, "lr": 2e-5, "loss": 1.4, "dpo_loss": 0.45, "nll_loss": 0.95, "margin": 0.52, "grad_norm": 1.1}],
    )
    rebind(r13_adp, receipt=True, config=True)
    verified_r13 = verify_adapter(r13_adp["path"], expected=compat)

    def _clone_adapter(name: str, adp_id: str):
        pkg = tmp_path / name
        shutil.copytree(r13_train_dir, pkg)
        d = copy.deepcopy(r13_adp)
        d.update(root=pkg, path=pkg / "adapter_spec.json")
        d["spec"]["adapter_id"] = adp_id
        rebind(d, receipt=True)
        return d, verify_adapter(d["path"], expected=compat)

    r11_adp, verified_r11 = _clone_adapter("r11-adapter", "main-dpo-pilot-20261123-r09-recovered")
    r12_adp, verified_r12 = _clone_adapter("r12-adapter", "main-dpo-round2-train-20261128-r12")

    # Base: 1/4, R1: 2/4, R2: 2/4 (different item), Step-A: 4/4!
    for task in ("pick_up_object", "transport_object"):
        rows = [r for r in dev_pairs if r["task"] == task]
        base_ov = {"0102": "orientation_error"} if task == "pick_up_object" else {"0101": "early_gripper_release"}
        base_ab = {"0101"} if task == "pick_up_object" else set()
        r1_ov = {"0102": "orientation_error"} if task == "pick_up_object" else {"0101": "early_gripper_release"}
        r2_ov = {"0101": "orientation_error"} if task == "pick_up_object" else {"0101": "early_gripper_release"}
        _write_arm_outputs(results / "dev-control" / task, job / "inputs/dev-eval", rows, cfg, verified_r13,
                           "adapter_disabled", mode_override=base_ov, abstain_ids=base_ab)
        _write_arm_outputs(results / "dev-after" / task, job / "inputs/dev-eval", rows, cfg, verified_r13,
                           "adapter_enabled")
        _write_arm_outputs(r11_results / "dev-control" / task, job / "inputs/dev-eval", rows, cfg, verified_r11,
                           "adapter_disabled", mode_override=base_ov, abstain_ids=base_ab)
        _write_arm_outputs(r11_results / "dev-after" / task, job / "inputs/dev-eval", rows, cfg, verified_r11,
                           "adapter_enabled", mode_override=r1_ov)
        _write_arm_outputs(r12_results / "dev-control" / task, job / "inputs/dev-eval", rows, cfg, verified_r12,
                           "adapter_disabled", mode_override=base_ov, abstain_ids=base_ab)
        _write_arm_outputs(r12_results / "dev-after" / task, job / "inputs/dev-eval", rows, cfg, verified_r12,
                           "adapter_enabled", mode_override=r2_ov)

    write(results / "kernel-report.json", kernel())
    write(results / "environment.json", {
        "package_versions": qualification.QLORA_PINS,
        "package_installation": "not_attempted",
        "allocator": {"effective": r13_verify.ALLOCATOR_ENV},
    })
    plan = r13_exec.build_plan(job, "/home/a7l6/venv/bin/python")
    stages = []
    for st in plan:
        log = results / (st["name"] + ".log")
        log.write_text(f"fixture log for {st['name']}\n", encoding="utf-8")
        argv_remote = [a.replace(str(job), "/home/a7l6/CMSC723/dpo-rpo-step-a-20261128-r13") for a in st["argv"]]
        stages.append({
            "name": st["name"], "argv": argv_remote, "exit_code": 0,
            "elapsed_seconds": 1.0, "timeout_seconds": st["timeout_seconds"],
            "log": fingerprint(log),
        })
    write(results / "train_run.json", {
        "schema_version": 1, "kind": "rpo_step_a_train_and_dev_eval",
        "status": "completed", "project_training_executed": True, "test_data_used": False,
        "stages": stages, "kernel_report": fingerprint(results / "kernel-report.json"),
    })
    write(results / "train_exit.json", {"train_exit_code": 0, "log_exit_code": 0})
    write(results / "runner_exit.json", {
        "script_exit_code": 0, "input_hash_recheck_exit_code": 0, "hard_limit_seconds": 14400,
    })
    (job / "source/scripts/prepare_rpo_step_a.py").write_text(
        "def verify_payload(job_root): return {'status': 'verified_fixture_payload', 'test_data_used': False}\n",
        encoding="utf-8",
    )
    archive = archive_for(tmp_path, results)
    return {
        "job": job, "results": results, "archive": archive,
        "r11_results": r11_results, "r11_spec": r11_adp["path"],
        "r12_results": r12_results, "r12_spec": r12_adp["path"],
        "r13_adp": r13_adp, "cfg": cfg, "dev_pairs": dev_pairs, "verified_r13": verified_r13,
    }


def test_r13_verify_return_4way_comparison_and_zero_drift(tmp_path, adapter):
    fx = _build_verified_r13_fixture(tmp_path, adapter)
    out = tmp_path / "verification"
    report = r13_verify.verify_return(
        job_root=fx["job"], results=fx["results"], output_dir=out,
        return_archive=fx["archive"],
        r11_results=fx["r11_results"], r11_adapter_spec=fx["r11_spec"],
        r12_results=fx["r12_results"], r12_adapter_spec=fx["r12_spec"],
    )
    assert report["status"] == "verified_completed_run"
    assert report["artifact_verification"] == "passed"
    assert report["project_training_executed"] is True
    assert report["comparison_valid"] is True
    assert report["test_data_used"] is False

    comp = json.loads((out / "comparison/comparison.json").read_text(encoding="utf-8"))
    assert comp["kind"] == "rpo_step_a_4way_dev_comparison"
    assert comp["status"] == "compared"
    assert comp["baseline_drift_vs_r11"]["zero_drift"] is True
    assert comp["baseline_drift_vs_r12"]["zero_drift"] is True
    assert comp["arms"]["base"]["diagnosis"]["joint_accuracy"] == pytest.approx(0.25)
    assert comp["arms"]["round1"]["diagnosis"]["joint_accuracy"] == pytest.approx(0.50)
    assert comp["arms"]["round2"]["diagnosis"]["joint_accuracy"] == pytest.approx(0.50)
    assert comp["arms"]["step_a"]["diagnosis"]["joint_accuracy"] == pytest.approx(1.00)
    assert len(comp["transitions"]["round2_to_step_a"]["improved_joint"]) == 2
    assert comp["transitions"]["round2_to_step_a"]["regressed_joint"] == []
    report_md = (out / "comparison/report.md").read_text(encoding="utf-8")
    assert "Step-A RPO (R13)" in report_md and "chosen delta" in report_md and "R2 Pure-DPO (R12)" in report_md

    # Inject baseline drift against R12 and verify fail-open reporting as invalid comparison.
    pickup_rows = [r for r in fx["dev_pairs"] if r["task"] == "pick_up_object"]
    _write_arm_outputs(fx["results"] / "dev-control/pick_up_object", fx["job"] / "inputs/dev-eval",
                       pickup_rows, fx["cfg"], fx["verified_r13"], "adapter_disabled")
    drifted = r13_verify.verify_return(
        job_root=fx["job"], results=fx["results"], output_dir=tmp_path / "drift",
        r12_results=fx["r12_results"], r12_adapter_spec=fx["r12_spec"],
    )
    assert drifted["status"] == "verified_baseline_drift_run"
    assert drifted["comparison_valid"] is False
