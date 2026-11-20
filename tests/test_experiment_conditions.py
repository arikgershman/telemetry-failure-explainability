"""Portable condition tests use explicit fixture-only adapter/training assertions.

No test artifact is genuine reviewed project training or actual HF acceptance.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import yaml

from scripts import run_llm
from telemetry_reasoning import experiment_results as results
from telemetry_reasoning import experiments as exp
from telemetry_reasoning.experiment_conditions import (
    ConditionSpec, compatibility, condition_for, copy_adapter_package, verify_condition_adapter,
)
from telemetry_reasoning.models.adapters import verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, load_llm_config
from telemetry_reasoning.models.prompts import DEFAULT_TEMPLATE_DIR, TEMPLATE_FILENAMES
from test_adapters import adapter as adapter_fixture, project_adapter, rebind
from test_experiment_results import _fixture as returned_fixture, _rebind as rebind_returned
from test_experiments import _bundle as minimal_bundle


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def condition_bundle(adapter_fixture, tmp_path, monkeypatch):
    adapter = adapter_fixture
    prompt = project_adapter(adapter)
    bundle = tmp_path / "condition-bundle"
    (bundle / "configs").mkdir(parents=True)
    shutil.copytree(DEFAULT_TEMPLATE_DIR, bundle / "prompts")
    (bundle / "tokenizer").mkdir()
    chat = "Unit fixture instruction chat template; not model execution."
    (bundle / "tokenizer/tokenizer_config.json").write_text(json.dumps({"chat_template": chat}))
    config = LLMConfig(device="cuda", dtype="float32", prompt_serialization="telemetry_columnar_v1",
                       prompt_dir=bundle / "prompts")
    lock = {"model_id": config.model_id, "revision": config.revision,
            "files": {"tokenizer_config.json": exp._fingerprint(bundle / "tokenizer/tokenizer_config.json")}}
    expected = compatibility(config, SimpleNamespace(chat_template=chat), lock, prompt)
    adapter["spec"].update(expected.model_dump(mode="json"))
    adapter["expected"] = expected.model_dump(mode="json")
    adapter["receipt"]["adapter_compatibility"] = expected.model_dump(mode="json")
    rebind(adapter, receipt=True)
    copied = copy_adapter_package(adapter["path"], bundle / "adapter", expected)
    config_value = config.model_dump(mode="json")
    config_value["prompt_dir"] = "../prompts"
    (bundle / "configs/llm.yaml").write_text(yaml.safe_dump({"llm": config_value}))
    source = {"unit-fixture-only": {"sha256": "f" * 64, "size_bytes": 1}}
    monkeypatch.setattr(exp, "_sources", lambda: copy.deepcopy(source))
    manifest = {"bundle_version": 1, "status": "ready_for_gpu", "source_files": source,
        "condition": ConditionSpec(name="adapter_enabled", variants=("main",),
                                   adapter_spec="adapter/adapter_spec.json").model_dump(mode="json"),
        "tokenizer": lock, "token_budget": [{"task":"pick_up_object","pair_id":"fixture","model_variant":"main","fits":True}],
        "pair_counts": {}, "split": "dev", "dataset_release_status": "fixture_only_not_accepted",
        "files": exp._inventory(bundle)}
    exp._write(bundle / "bundle_manifest.json", manifest)
    return SimpleNamespace(bundle=bundle, manifest=manifest, adapter=adapter, expected=expected,
                           copied=copied, config=config, prompt=prompt, lock=lock, chat=chat)


def write_manifest(case):
    case.manifest["files"] = exp._inventory(case.bundle, ("bundle_manifest.json",))
    exp._write(case.bundle / "bundle_manifest.json", case.manifest)


def test_legacy_defaults_remain_three_view_base_and_explicit_main_base_is_separate(tmp_path, monkeypatch):
    default = condition_for({})
    assert default.name == "base" and default.variants == ("baseline_2","baseline_3","main")
    bundle = minimal_bundle(tmp_path, monkeypatch)
    assert condition_for(exp.verify_experiment(bundle)) == default
    main_only = ConditionSpec(variants=("main",))
    assert main_only.name == "base" and main_only.variants == ("main",)


@pytest.mark.parametrize("name", ["adapter_enabled","adapter_disabled"])
def test_main_only_adapter_scope_has_portable_verified_package(condition_bundle, name):
    case = condition_bundle
    case.manifest["condition"]["name"] = name
    write_manifest(case)
    verified = exp.verify_experiment(case.bundle)
    assert condition_for(verified).variants == ("main",)
    assert verify_condition_adapter(case.bundle, verified).spec == case.copied.spec
    assert case.copied.provenance()["adapter_quality"] == "not_established_by_loading"


@pytest.mark.parametrize("variants", [(), ("main","main"), ("baseline_2",), ("baseline_2","baseline_3","main")])
def test_adapter_scope_refuses_missing_duplicate_or_foreign_views(variants):
    with pytest.raises(ValueError, match="nonempty and unique|main-only"):
        ConditionSpec(name="adapter_enabled", variants=variants, adapter_spec="adapter/adapter_spec.json")


@pytest.mark.parametrize("path", [None, "", ".", "../adapter.json", "/tmp/adapter.json", "adapter//spec.json",
                                  "adapter/./spec.json", "adapter\\spec.json", "adapter/spec\n.json"])
def test_condition_paths_are_strict_relative_posix_paths(path):
    with pytest.raises(ValueError, match="safe relative"):
        ConditionSpec(name="adapter_disabled", variants=("main",), adapter_spec=path)
    with pytest.raises(ValueError, match="cannot silently load"):
        ConditionSpec(name="base", adapter_spec="adapter/adapter_spec.json")


def test_copy_is_source_verified_and_portable_after_original_removed(condition_bundle, tmp_path):
    case = condition_bundle
    assert case.copied.spec == verify_adapter(case.adapter["path"], expected=case.expected).spec
    before = exp._inventory(case.bundle / "adapter")
    shutil.rmtree(case.adapter["root"])
    assert verify_condition_adapter(case.bundle, case.manifest).spec == case.copied.spec
    assert before == exp._inventory(case.bundle / "adapter")
    relocated = tmp_path / "relocated"
    shutil.copytree(case.bundle, relocated)
    assert exp.verify_experiment(relocated)["condition"] == case.manifest["condition"]
    assert verify_condition_adapter(relocated, case.manifest).spec == case.copied.spec
    with pytest.raises(ValueError, match="absent"):
        copy_adapter_package(case.bundle / "adapter/adapter_spec.json", case.bundle / "adapter", case.expected)


def test_copy_refuses_changed_weights_before_creating_destination(condition_bundle, tmp_path):
    case = condition_bundle
    weight = case.adapter["root"] / "adapter/adapter_model.safetensors"
    weight.write_bytes(weight.read_bytes() + b"mutated")
    output = tmp_path / "bad-copy"
    with pytest.raises(ValueError, match="hash/size"):
        copy_adapter_package(case.adapter["path"], output, case.expected)
    assert not output.exists()


def test_explicit_condition_rejects_foreign_token_budget_without_affecting_legacy_fixtures(tmp_path, monkeypatch):
    bundle = minimal_bundle(tmp_path, monkeypatch, condition=ConditionSpec(variants=("main",)).model_dump(mode="json"),
                             token_budget=[{"model_variant":"baseline_2","fits":True}])
    with pytest.raises(ValueError, match="foreign condition variant"):
        exp.verify_experiment(bundle)
    manifest = exp._json(bundle / "bundle_manifest.json")
    del manifest["condition"]
    exp._write(bundle / "bundle_manifest.json", manifest)
    assert exp.verify_experiment(bundle)["status"] == "ready_for_gpu"


def test_verified_condition_cannot_change_protocol_or_tokenizer_or_template(condition_bundle):
    case = condition_bundle
    for filename, mutate in (("configs/llm.yaml", lambda text: text.replace("decoding_constraint: none", "decoding_constraint: observed_json_v1")),
                             ("tokenizer/tokenizer_config.json", lambda text: text + " "),
                             ("prompts/paired_with_divergence.txt", lambda text: text + " ")):
        path = case.bundle / filename
        original = path.read_text()
        path.write_text(mutate(original))
        write_manifest(case)
        with pytest.raises(ValueError, match="mismatch|tokenizer differs"):
            exp.verify_experiment(case.bundle)
        path.write_text(original)
    write_manifest(case)
    assert verify_condition_adapter(case.bundle, case.manifest)


@pytest.mark.parametrize("backend,variants", [("stub",["main"]), ("hf",["baseline_2"]),
                                             ("hf",["baseline_2","main"])])
def test_adapter_cli_refuses_stub_or_foreign_scope_before_backend_creation(tmp_path, monkeypatch, capsys, backend, variants):
    monkeypatch.setattr(run_llm, "HFBackend", lambda *args, **kwargs: pytest.fail("backend created"))
    monkeypatch.setattr(run_llm, "StubBackend", lambda *args, **kwargs: pytest.fail("backend created"))
    output = tmp_path / "refused"
    assert run_llm.main(["--backend",backend,"--variants",*variants,"--adapter-spec",str(tmp_path / "unopened.json"),
        "--adapter-condition","enabled","--bt-dir",str(ROOT / "data/sample"),"--output-dir",str(output)]) == 2
    assert "main-only HF" in capsys.readouterr().err and not output.exists()


def test_adapter_cli_requires_explicit_enabled_or_disabled_condition(tmp_path, capsys):
    assert run_llm.main(["--backend","hf","--variants","main","--adapter-spec",str(tmp_path / "unopened.json")]) == 2
    assert "supplied together" in capsys.readouterr().err


def test_returned_condition_metadata_mismatch_is_rejected(tmp_path, monkeypatch):
    bundle, output = returned_fixture(tmp_path, monkeypatch)
    receipt = exp._json(output / "experiment_receipt.json")
    receipt["condition"] = ConditionSpec(variants=("main",)).model_dump(mode="json")
    exp._write(output / "experiment_receipt.json", receipt)
    with pytest.raises(ValueError, match="condition differs"):
        results.verify_gpu_results(bundle, output)


def test_recorded_inference_condition_and_decoding_cannot_claim_other_scope(tmp_path, monkeypatch):
    bundle, output = returned_fixture(tmp_path, monkeypatch)
    manifest = output / "pick_up_object/inference/run_manifest.json"
    original = exp._json(manifest)
    changed = copy.deepcopy(original)
    changed["experiment_condition"] = {"condition_version":1,"name":"base","variants":["main"]}
    exp._write(manifest, changed)
    rebind_returned(output)
    with pytest.raises(ValueError, match="condition/variant scope"):
        results.verify_gpu_results(bundle, output)
    changed = copy.deepcopy(original)
    changed["decoding"]["seed"] += 1
    exp._write(manifest, changed)
    rebind_returned(output)
    with pytest.raises(ValueError, match="decoding settings"):
        results.verify_gpu_results(bundle, output)


def test_enabled_and_disabled_conditions_share_exact_compatibility_and_precision(condition_bundle):
    case = condition_bundle
    config = load_llm_config(case.bundle / "configs/llm.yaml")
    expected = compatibility(config, SimpleNamespace(chat_template=case.chat), case.lock, case.prompt)
    packages = []
    for name in ("adapter_enabled","adapter_disabled"):
        manifest = {**case.manifest,"condition":ConditionSpec(name=name,variants=("main",),
                    adapter_spec="adapter/adapter_spec.json").model_dump(mode="json")}
        packages.append(verify_condition_adapter(case.bundle,manifest))
    assert packages[0].spec.compatibility() == packages[1].spec.compatibility() == expected
    assert expected.dtype == config.dtype and expected.quantization == config.quantization
    assert expected.output_protocol == config.decoding_constraint and expected.response_policy == config.response_policy


def test_portable_condition_verification_imports_no_optional_model_runtime(condition_bundle, monkeypatch):
    import builtins
    original = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split('.')[0] in {'torch','transformers','huggingface_hub','peft','trl','bitsandbytes'}:
            pytest.fail('condition verification imported optional model runtime: ' + name)
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,'__import__',guarded)
    assert verify_condition_adapter(condition_bundle.bundle,condition_bundle.manifest).spec == condition_bundle.copied.spec


def test_symlinked_adapter_spec_copy_is_refused_before_destination(condition_bundle, tmp_path):
    alias = tmp_path / 'adapter-alias.json'
    alias.symlink_to(condition_bundle.adapter['path'])
    output = tmp_path / 'symlink-refused'
    with pytest.raises(ValueError,match='regular local file'):
        copy_adapter_package(alias,output,condition_bundle.expected)
    assert not output.exists()


@pytest.mark.parametrize('condition,enabled',[('enabled',True),('disabled',False)])
def test_main_only_hf_cli_passes_explicit_adapter_control_without_fake_acceptance(tmp_path,monkeypatch,capsys,condition,enabled):
    calls=[]
    spec=tmp_path/'fixture-spec-not-opened.json'
    output=tmp_path/'setup-refused'
    def backend(config,**kwargs):
        calls.append(kwargs)
        raise ValueError('unit fixture stops before any actual model execution')
    monkeypatch.setattr(run_llm,'HFBackend',backend)
    assert run_llm.main(['--backend','hf','--variants','main','--adapter-spec',str(spec),
        '--adapter-condition',condition,'--bt-dir',str(ROOT/'data/sample'),'--output-dir',str(output)])==2
    assert calls==[{'adapter_spec':spec,'adapter_enabled':enabled}]
    assert 'unit fixture stops' in capsys.readouterr().err and not output.exists()


@pytest.mark.parametrize('version',[True,False,'1',1.0])
def test_condition_version_is_strict_integer_evidence(version):
    with pytest.raises(ValueError,match='must be an integer'):
        ConditionSpec(condition_version=version)
