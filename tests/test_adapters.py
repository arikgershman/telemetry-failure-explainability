"""Dependency-light strict adapter refusal and matched-control contracts.

All files/receipts here are explicit unit fixtures; they are never project
training evidence or claimed real human annotations.
"""

from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import pytest

from telemetry_reasoning.models.adapters import (
    AdapterCompatibility, AdapterSpec, adapter_inference_context,
    load_verified_adapter, safetensors_inventory, verify_adapter,
)


BASE = "unit-test/tiny-random-model"
REV = "a" * 40
PREFIX = "base_model.model.model.layers.0.self_attn.q_proj"


def hashed(path):
    raw = path.read_bytes()
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}


def weights(path, *, shape_a=(2, 4), shape_b=(4, 2), dtype="F32", nonfinite=False):
    header, chunks, offset = {}, [], 0
    for kind, shape in (("A", shape_a), ("B", shape_b)):
        value = float("nan") if nonfinite else 0.125
        count = shape[0] * shape[1]
        if dtype == "F32":
            raw = struct.pack("<" + "f" * count, *([value] * count))
        elif dtype == "F16":
            raw = struct.pack("<" + "e" * count, *([value] * count))
        else:
            raw = struct.pack("<" + "H" * count, *([0x7FC1 if nonfinite else 0x3E00] * count))
        header[PREFIX + f".lora_{kind}.weight"] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * ((8 - len(raw_header) % 8) % 8)
    path.write_bytes(len(raw_header).to_bytes(8, "little") + raw_header + b"".join(chunks))
    return header


@pytest.fixture
def adapter(tmp_path):
    root = tmp_path / "bundle"
    (root / "adapter").mkdir(parents=True)
    compatibility = dict(base_model_id=BASE, base_revision=REV, trained_variant="main",
        prompt_serialization="telemetry_columnar_v1", tokenizer_id=BASE, tokenizer_revision=REV,
        output_protocol="observed_json_v1", response_policy="strict_json_v1",
        tokenizer_inventory_sha256="1" * 64, chat_template_sha256="2" * 64,
        prompt_template_sha256="3" * 64, dtype="float32", quantization="none")
    config = dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path=BASE,
                  revision=REV, inference_mode=True, bias="none", r=2, lora_alpha=4,
                  target_modules=["q_proj"], modules_to_save=None, use_dora=False)
    (root / "adapter/adapter_config.json").write_text(json.dumps(config))
    tensor_header = weights(root / "adapter/adapter_model.safetensors")
    data = dict(training_acceptance="reviewed_annotations_supplied", preference_mode="human_reviewed",
        excluded_splits=["test"], split_unit="(task, initial_condition_id)",
        effective_configuration={"synthetic_demo": False, "prompt_serialization": "telemetry_columnar_v1"})
    (root / "training_data_manifest.json").write_text(json.dumps(data))
    records = []
    for split in ("train", "dev"):
        records.append(dict(task="pick_up_object", pair_id=split + "-pair", initial_condition_id=split + "-group",
            split=split, model_variant="main", prompt_sha256="4" * 64, chosen_sha256="5" * 64, rejected_sha256="6" * 64,
            preference_provenance=dict(kind="human_reviewed", annotation_id="fixture-" + split,
                reviewer_id="unit-test-provenance-only", reviewed_at="2026-11-20T00:00:00-05:00",
                rationale="Unit test assertion only; this is not genuine reviewed project data.",
                bt_sha256="7" * 64, prompt_sha256="4" * 64)))
    files = {p.relative_to(root).as_posix(): hashed(p) for p in root.rglob("*") if p.is_file()}
    receipt = dict(adapter_contract_version=1, status="completed", optimizer_acceptance="executed_on_reviewed_data",
        training_acceptance="reviewed_annotations_supplied", inputs_unchanged=True,
        parameter_update_verified=True, save_reload_verified=True, optimizer_steps=1,
        adapter_compatibility=compatibility, training_data_manifest_sha256=files["training_data_manifest.json"]["sha256"],
        artifacts=copy.deepcopy(files), selected_records=records, rows={"train": 1, "dev": 1})
    (root / "training_run_manifest.json").write_text(json.dumps(receipt))
    files["training_run_manifest.json"] = hashed(root / "training_run_manifest.json")
    spec = dict(**compatibility, schema_version=1, adapter_id="unit-fixture-only", peft_version="0.21.3",
        adapter_dir="adapter", training_run_manifest="training_run_manifest.json",
        training_data_manifest="training_data_manifest.json", files=files,
        tensor_specs={name: {"file": "adapter/adapter_model.safetensors", "shape": value["shape"], "dtype": value["dtype"]}
                      for name, value in tensor_header.items()})
    path = root / "adapter_spec.json"
    path.write_text(json.dumps(spec))
    return dict(root=root, spec=spec, path=path, expected=compatibility, receipt=receipt, data=data, config=config)


def rebind(case, *, receipt=False, config=False, data=False, weight=False):
    root, spec = case["root"], case["spec"]
    if config:
        (root / "adapter/adapter_config.json").write_text(json.dumps(case["config"]))
    if data:
        (root / "training_data_manifest.json").write_text(json.dumps(case["data"]))
    if receipt or config or data or weight:
        for name in spec["files"]:
            if name != "training_run_manifest.json":
                spec["files"][name] = hashed(root / name)
        case["receipt"]["artifacts"] = {name: info for name, info in spec["files"].items() if name != "training_run_manifest.json"}
        case["receipt"]["training_data_manifest_sha256"] = spec["files"]["training_data_manifest.json"]["sha256"]
        (root / "training_run_manifest.json").write_text(json.dumps(case["receipt"]))
        spec["files"]["training_run_manifest.json"] = hashed(root / "training_run_manifest.json")
    case["path"].write_text(json.dumps(spec))


def verified(case):
    return verify_adapter(case["path"], expected=case["expected"])


def test_strict_preweight_verification_provenance_and_no_runtime_import(adapter, monkeypatch):
    import telemetry_reasoning.models.adapters as module
    monkeypatch.setattr(module.importlib, "import_module", lambda name: (_ for _ in ()).throw(AssertionError("runtime imported")))
    result = verified(adapter)
    assert result.adapter_path == adapter["root"] / "adapter"
    assert result.provenance()["optimizer_acceptance"] == "executed_on_reviewed_data"
    assert result.provenance()["adapter_quality"] == "not_established_by_loading"


@pytest.mark.parametrize("field,value", [
    ("base_model_id", "foreign/base"), ("base_revision", "b" * 40),
    ("trained_variant", "baseline_2"), ("prompt_serialization", "legacy_json_v1"),
    ("output_protocol", "observed_json_v2"), ("response_policy", "json_or_fenced_v1"),
    ("tokenizer_inventory_sha256", "f" * 64), ("chat_template_sha256", "f" * 64),
    ("prompt_template_sha256", "f" * 64), ("dtype", "bfloat16"),
])
def test_every_compatibility_boundary_is_exact(adapter, field, value):
    expected = {**adapter["expected"], field: value}
    with pytest.raises(ValueError, match="mismatch|tokenizer"):
        verify_adapter(adapter["path"], expected=expected)


def test_quantization_and_unknown_fields_refused(adapter):
    with pytest.raises(ValueError):
        AdapterCompatibility.model_validate({**adapter["expected"], "quantization": "metal4"})
    with pytest.raises(ValueError):
        AdapterSpec.model_validate({**adapter["spec"], "allow_base_fallback": True})


@pytest.mark.parametrize("field,value", [
    ("status", "failed"), ("optimizer_acceptance", "pending"), ("training_acceptance", "synthetic_demo_only"),
    ("parameter_update_verified", False), ("save_reload_verified", False), ("inputs_unchanged", False),
    ("optimizer_steps", 0), ("optimizer_steps", True), ("adapter_contract_version", None),
])
def test_unexecuted_or_legacy_training_cannot_qualify(adapter, field, value):
    adapter["receipt"][field] = value
    rebind(adapter, receipt=True)
    with pytest.raises(ValueError, match="new completed genuine"):
        verified(adapter)


@pytest.mark.parametrize("change,match", [
    (lambda c: c["receipt"]["selected_records"][1].update(initial_condition_id="train-group"), "cross splits"),
    (lambda c: c["receipt"]["selected_records"][1].update(split="test"), "test or foreign"),
    (lambda c: c["receipt"]["selected_records"][1].update(model_variant="baseline_2"), "test or foreign"),
    (lambda c: c["receipt"].update(selected_records=c["receipt"]["selected_records"][:1], rows={"train":1,"dev":0}), "nonempty"),
    (lambda c: c["receipt"]["selected_records"][0]["preference_provenance"].update(reviewed_at="2026-11-20T00:00:00"), "timezone"),
    (lambda c: c["receipt"]["selected_records"][0].update(prompt_sha256="f" * 64), "reviewer binding"),
    (lambda c: c["data"].update(preference_mode="synthetic_demo"), "genuine reviewed"),
])
def test_reviewed_data_bindings_and_groups_are_validated(adapter, change, match):
    change(adapter)
    rebind(adapter, receipt=True, data=True)
    with pytest.raises(ValueError, match=match):
        verified(adapter)


def test_source_bytes_and_extra_files_refused(adapter):
    path = adapter["root"] / "adapter/adapter_model.safetensors"
    raw = path.read_bytes()
    path.write_bytes(raw + b"changed")
    with pytest.raises(ValueError, match="hash/size"):
        verified(adapter)
    path.write_bytes(raw)
    (adapter["root"] / "adapter/extra.safetensors").write_bytes(raw)
    with pytest.raises(ValueError, match="inventory"):
        verified(adapter)


def test_symlinked_weights_and_traversal_refused(adapter, tmp_path):
    path = adapter["root"] / "adapter/adapter_model.safetensors"
    elsewhere = tmp_path / "elsewhere.safetensors"
    path.rename(elsewhere)
    path.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="symlink"):
        verified(adapter)
    adapter["spec"]["adapter_dir"] = "../escape"
    rebind(adapter)
    with pytest.raises(ValueError, match="safe relative"):
        verified(adapter)


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_finite_supported_safetensors_and_nonfinite_refusal(adapter, dtype):
    path = adapter["root"] / "adapter/adapter_model.safetensors"
    weights(path, dtype=dtype)
    assert len(safetensors_inventory(path)) == 2
    weights(path, dtype=dtype, nonfinite=True)
    with pytest.raises(ValueError, match="nonfinite"):
        safetensors_inventory(path)


def test_declared_tensor_and_lora_rank_shape_checks(adapter):
    name = next(iter(adapter["spec"]["tensor_specs"]))
    adapter["spec"]["tensor_specs"][name]["shape"] = [3, 4]
    rebind(adapter)
    with pytest.raises(ValueError, match="shapes/dtypes"):
        verified(adapter)
    adapter["spec"]["tensor_specs"][name]["shape"] = [2, 4]
    adapter["config"]["r"] = 3
    rebind(adapter, config=True)
    with pytest.raises(ValueError, match="configured rank"):
        verified(adapter)


def test_payload_gaps_overlaps_truncation_and_empty_weights_refused(adapter):
    path = adapter["root"] / "adapter/adapter_model.safetensors"
    path.write_bytes(b"short")
    with pytest.raises(ValueError, match="truncated"):
        safetensors_inventory(path)
    path.write_bytes((2).to_bytes(8,"little") + b"{}" + b"payload")
    with pytest.raises(ValueError, match="empty"):
        safetensors_inventory(path)
    weights(path)
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8],"little")
    header = json.loads(raw[8:8+size])
    first = next(iter(header.values()))
    first["data_offsets"] = [1,33]
    encoded = json.dumps(header).encode()
    path.write_bytes(len(encoded).to_bytes(8,"little") + encoded + raw[8+size:])
    with pytest.raises(ValueError, match="gaps|overlapping"):
        safetensors_inventory(path)


def fake_base(*, dtype="torch.float32", revision=REV, shape=(4, 4)):
    return SimpleNamespace(config=SimpleNamespace(_name_or_path=BASE, _commit_hash=revision), dtype=dtype,
        named_modules=lambda: [("model.layers.0.self_attn.q_proj", SimpleNamespace(weight=SimpleNamespace(shape=shape)))])


def test_lazy_load_freezes_cacheonly_and_propagates_failure(adapter, monkeypatch):
    import telemetry_reasoning.models.adapters as module
    result = verified(adapter)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "0.21.3")
    params = [SimpleNamespace(requires_grad_=lambda value: None)]
    loaded = SimpleNamespace(eval=lambda: None, parameters=lambda: params)
    calls = []
    def from_pretrained(model, path, **kwargs):
        calls.append((model, path, kwargs))
        return loaded
    monkeypatch.setattr(module.importlib, "import_module", lambda name: SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=from_pretrained)))
    base = fake_base()
    assert load_verified_adapter(base, result) is loaded
    assert calls[0][2] == {"adapter_name":"verified","is_trainable":False,"local_files_only":True,
                           "autocast_adapter_dtype":False,"low_cpu_mem_usage":False}
    def broken(*args, **kwargs):
        raise RuntimeError("adapter load failed")
    monkeypatch.setattr(module.importlib, "import_module", lambda name: SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=broken)))
    with pytest.raises(RuntimeError, match="load failed"):
        load_verified_adapter(base, result)


@pytest.mark.parametrize("base,match", [(fake_base(dtype="torch.float16"), "precision"),
    (fake_base(revision="b" * 40), "pinned identity"), (fake_base(shape=(5, 5)), "shape")])
def test_wrong_loaded_base_refused_before_peft(adapter, monkeypatch, base, match):
    import telemetry_reasoning.models.adapters as module
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "0.21.3")
    with pytest.raises(ValueError, match=match):
        load_verified_adapter(base, verified(adapter))


def test_load_verified_adapter_handles_transformers_523_missing_commit_hash(adapter, monkeypatch):
    import telemetry_reasoning.models.adapters as module
    result = verified(adapter)
    monkeypatch.setattr(module.importlib.metadata, "version", lambda name: "0.21.3")
    loaded = SimpleNamespace(eval=lambda: None, parameters=lambda: [])
    monkeypatch.setattr(
        module.importlib, "import_module",
        lambda name: SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=lambda *a, **kw: loaded)),
    )
    # Transformers 5.23 drops config._commit_hash on local loads.
    base_no_commit = fake_base(revision=None)
    # Direct caller with neither _commit_hash nor loaded_revision still fails closed.
    with pytest.raises(ValueError, match="pinned identity"):
        load_verified_adapter(base_no_commit, result)
    # Wrong explicit loaded_revision fails closed.
    with pytest.raises(ValueError, match="pinned identity"):
        load_verified_adapter(base_no_commit, result, loaded_revision="b" * 40)
    # Exact cache-only loaded_revision succeeds when _commit_hash is absent.
    assert load_verified_adapter(base_no_commit, result, loaded_revision=REV) is loaded
    # Mismatched _commit_hash still fails closed even if loaded_revision matches.
    with pytest.raises(ValueError, match="pinned identity"):
        load_verified_adapter(fake_base(revision="b" * 40), result, loaded_revision=REV)


def test_matched_disable_context_restores_on_exception():
    state = []
    @contextmanager
    def disable():
        state.append("disabled")
        try: yield
        finally: state.append("restored")
    model = SimpleNamespace(training=False, disable_adapter=disable)
    with adapter_inference_context(model, enabled=True) as same:
        assert same is model and state == []
    with pytest.raises(RuntimeError):
        with adapter_inference_context(model, enabled=False) as same:
            assert same is model and state == ["disabled"]
            raise RuntimeError("inference failed")
    assert state == ["disabled", "restored"]


def project_adapter(case):
    from telemetry_reasoning.models import llm
    from telemetry_reasoning.models.prompts import build_prompt
    from telemetry_reasoning.schemas import Task
    from test_training_data import tree_for
    prompt = build_prompt(tree_for(Task.PICK_UP_OBJECT), "main", serialization="telemetry_columnar_v1")
    for field, value in (("base_model_id", llm.MODEL_ID), ("tokenizer_id", llm.MODEL_ID),
                         ("base_revision", llm.MODEL_REVISION), ("tokenizer_revision", llm.MODEL_REVISION),
                         ("output_protocol", "none"), ("prompt_template_sha256", prompt.template_sha256)):
        case["spec"][field] = value
        case["expected"][field] = value
    case["config"].update(base_model_name_or_path=llm.MODEL_ID, revision=llm.MODEL_REVISION)
    case["receipt"]["adapter_compatibility"] = case["expected"]
    rebind(case, config=True)
    return prompt


def test_hf_adapter_constructor_config_and_variant_refuse_before_runtime(adapter, monkeypatch):
    from telemetry_reasoning.models import llm
    prompt = project_adapter(adapter)
    config = llm.LLMConfig(device="cpu", dtype="float32", prompt_serialization="telemetry_columnar_v1")
    backend = llm.HFBackend(config, adapter_spec=adapter["path"], adapter_enabled=False)
    monkeypatch.setattr(backend, "_encode", lambda value: (_ for _ in ()).throw(AssertionError("tokenizer must not open")))
    from telemetry_reasoning.models.prompts import build_prompt
    from telemetry_reasoning.schemas import Task
    from test_training_data import tree_for
    foreign = build_prompt(tree_for(Task.PICK_UP_OBJECT), "baseline_2", serialization="telemetry_columnar_v1")
    with pytest.raises(ValueError, match="variant/template"):
        backend.count_tokens(foreign)
    with pytest.raises(ValueError, match="variant/template"):
        backend.generate_batch([foreign])
    with pytest.raises(ValueError, match="model/input/output/precision"):
        llm.HFBackend(config.model_copy(update={"dtype": "bfloat16"}), adapter_spec=adapter["path"])
    assert backend._model is None and backend._tokenizer is None
    assert backend.provenance()["adapter"]["condition"] == "adapter_disabled"
    with pytest.raises(ValueError, match="before loading model weights"):
        backend._load_model()


def test_hf_adapter_full_preflight_failure_cannot_open_base_weights(adapter, monkeypatch):
    from telemetry_reasoning.models import llm
    prompt = project_adapter(adapter)
    backend = llm.HFBackend(llm.LLMConfig(device="cpu", dtype="float32", prompt_serialization="telemetry_columnar_v1"),
                            adapter_spec=adapter["path"])
    monkeypatch.setattr(backend, "_encode", lambda value: ({}, [10]))
    def bad_provenance(prompt):
        raise ValueError("stale adapter provenance")
    monkeypatch.setattr(backend, "_preflight_adapter", bad_provenance)
    monkeypatch.setattr(backend, "_load_model", lambda: (_ for _ in ()).throw(AssertionError("base weights opened")))
    with pytest.raises(ValueError, match="stale adapter provenance"):
        backend.generate_batch([prompt])


@pytest.mark.parametrize("field,value", [("adapter_contract_version", True), ("rows", {"train":True,"dev":1})])
def test_boolean_contract_versions_and_counts_are_not_integer_evidence(adapter, field, value):
    adapter["receipt"][field] = value
    rebind(adapter, receipt=True)
    with pytest.raises(ValueError):
        verified(adapter)
    with pytest.raises(ValueError, match="integer 1"):
        AdapterSpec.model_validate({**adapter["spec"], "schema_version": True})


@pytest.mark.parametrize("name", ["adapter/adapter_config.json", "training_run_manifest.json", "training_data_manifest.json"])
def test_malformed_nonobject_source_contract_has_clean_refusal(adapter, name):
    file = adapter["root"] / name
    file.write_text("[]")
    adapter["spec"]["files"][name] = hashed(file)
    adapter["path"].write_text(json.dumps(adapter["spec"]))
    with pytest.raises(ValueError, match="JSON object"):
        verified(adapter)


@pytest.mark.parametrize("targets", [[None], [42], [["q_proj"]], [" "], ["q_proj","q_proj"]])
def test_lora_target_modules_are_explicit_unique_nonempty_strings(adapter, targets):
    adapter["config"]["target_modules"] = targets
    rebind(adapter, config=True)
    with pytest.raises(ValueError, match="target_modules"):
        verified(adapter)
