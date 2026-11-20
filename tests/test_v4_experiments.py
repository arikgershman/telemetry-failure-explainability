"""Portable v4 lifecycle with synthetic upstreams/backends, never GPU evidence.

The public prepare, qualification, inference publication and return verifiers
run here. CUDA measurements, tokenizer counts and generation are explicit CPU
test doubles; their temporary receipts must never be reported as model results.
"""
import builtins
import copy
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from scripts import run_llm
from telemetry_reasoning import experiment_results as results_module
from telemetry_reasoning import experiments as exp
from telemetry_reasoning import gpu_qualification as qualification
from telemetry_reasoning.io import write_metadata_csv
from telemetry_reasoning.models.constrained_bytes import (
    ObservedResponseByteConstraint, validate_completion_text,
)
from telemetry_reasoning.models.llm import (
    Generation, MEMORY_POLICY, execution_policy, load_llm_config,
)
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import Task
from test_constrained import CharacterTokenizer
from test_prompts import computed, synthetic_tree

GIB = 1024 ** 3


class SyntheticTokenizer(CharacterTokenizer):
    """Small byte vocabulary and declared synthetic counts, no model tokenizer."""
    def apply_chat_template(self, messages, **options):
        assert options["truncation"] is False
        text = messages[-1]["content"]
        count = (10 if '"deterministic_divergence"' in text else
                 8 if '"success_samples"' in text else 5)
        count += '"task":"transport_object"' in text
        return {"input_ids": [1] * count, "attention_mask": [1] * count}


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _rebind_results(root):
    path = root / "experiment_receipt.json"
    receipt = exp._json(path)
    receipt["files"] = exp._inventory(root, (path.name,))
    exp._write(path, receipt)


@pytest.fixture
def portable_v4(tmp_path, monkeypatch):
    batch, handoff, production, tokens = [tmp_path / name for name in ("batch", "handoff", "production", "tokenizer")]
    (handoff / "tasks").mkdir(parents=True)
    tokens.mkdir()
    (tokens / "tokenizer.json").write_text('{"synthetic_fixture_only":true}')
    for task in Task:
        tree = computed(synthetic_tree(task, 1))
        task_dir = batch / task.value
        task_dir.mkdir(parents=True)
        write_metadata_csv(task_dir / "metadata.csv", [tree.metadata])
        bt_dir = production / task.value / "enriched-bt"
        bt_dir.mkdir(parents=True)
        (bt_dir / f"pair_{tree.metadata.pair_id}_bt.json").write_text(tree.model_dump_json())
        exp._write(handoff / "tasks" / f"{task.value}.json", {"pairs": {
            tree.metadata.pair_id: {"split": "dev", "initial_condition_id": "synthetic-condition"}}})
    exp._write(handoff / "dataset_manifest.json", {
        "manifest_version": 2, "release_status": "parser_ready_certification_failed",
        "certification": {"status": "synthetic_fixture_only"}})
    exp._write(handoff / "publication_receipt.json", {"synthetic_fixture_only": True})
    report_path = production / "production_report.json"
    exp._write(report_path, {"synthetic_fixture_only": True})
    tokenizer = SyntheticTokenizer()
    config_path = exp.ROOT / "configs/llm-production-v4.yaml"
    config = load_llm_config(config_path)
    lock = {"model_id": config.model_id, "revision": config.revision,
            "files": {"tokenizer.json": exp._fingerprint(tokens / "tokenizer.json")},
            "synthetic_fixture_only": True}
    # Upstream physical certification is outside this model-protocol test.
    monkeypatch.setattr(exp, "verify_handoff", lambda _: [])
    monkeypatch.setattr(exp, "verify_dataset", lambda *_: [])
    monkeypatch.setattr(exp, "_verify_production", lambda *_: report_path)
    monkeypatch.setattr(exp, "load_cpu_tokenizer", lambda *_: (tokenizer, copy.deepcopy(lock)))
    bundle = tmp_path / "prepared"
    manifest = exp.prepare_experiment(batch=batch, handoff=handoff, bt_root=production,
        tokenizer_dir=tokens, output_dir=bundle, llm_config=config_path)
    config = load_llm_config(bundle / "configs/llm.yaml")
    assert exp.verify_experiment(bundle) == manifest

    class SyntheticHF:
        name = "hf"
        token_count_method = "tokenizer"
        generated = 0

        def __init__(self, config):
            self.config, self.records, self.memory = config, [], []
            self._torch = SimpleNamespace(version=SimpleNamespace(cuda="13.0"), cuda=SimpleNamespace(
                current_device=lambda: 0, get_device_name=lambda _: "synthetic CPU fixture GPU",
                get_device_capability=lambda _: (12, 0), is_bf16_supported=lambda: True,
                mem_get_info=lambda: (12 * GIB, 32 * GIB)))

        def count_tokens(self, prompt):
            return exp.prompt_token_count(tokenizer, prompt)

        def generate(self, prompt):
            type(self).generated += 1
            assert prompt.serialization == self.config.prompt_serialization == "telemetry_columnar_v1"
            explanation = ("x" * 512 if prompt.payload["task"] == "transport_object" else
                           "Synthetic natural ending; no model diagnosis.")
            text = json.dumps({"predicted_failure_mode": None, "predicted_subtask": None,
                               "explanation": explanation, "evidence": [], "status": "abstain"})
            grammar = ObservedResponseByteConstraint(prompt, tokenizer, tokenizer.eos_token_id,
                                                    self.config.max_new_tokens)
            ids = [*tokenizer.encode(text), tokenizer.eos_token_id]
            metadata = grammar.completion_metadata(ids)
            assert metadata == validate_completion_text(prompt, text, max_new_tokens=self.config.max_new_tokens)
            count = self.count_tokens(prompt)
            self.records.append({"prompt_sha256": prompt.prompt_sha256, **grammar.provenance(), "completion": metadata})
            self.memory.append({"completed": True, "prompt_sha256": [prompt.prompt_sha256],
                "input_tokens": [count], "prefill_chunk_size": self.config.prefill_chunk_size,
                "kv_cache_estimate_bytes": 128 * 1024, "peak_allocated_bytes": 20 * GIB,
                "peak_reserved_bytes": 21 * GIB})
            return Generation(text, count, len(ids), "tokenizer", "eos")

        def provenance(self):
            return {"implementation": "transformers_batched_greedy_v4",
                "execution_policy": execution_policy(self.config), "weights_loaded": bool(self.records),
                "tokenizer_loaded": True, "device": "cuda", "dtype": "bfloat16", "batch_size": 1,
                "quantization": "none", "token_count_method": "tokenizer", "native_context_window_tokens": 131072,
                "resources": {"policy": MEMORY_POLICY, "host_admissible": True, "cuda_total_memory_bytes": 32 * GIB},
                "model": {"id": config.model_id, "requested_revision": config.revision, "resolved_revision": config.revision},
                "tokenizer": {"id": config.model_id, "requested_revision": config.revision, "resolved_revision": config.revision},
                "runtime": {"torch": "synthetic-fixture", "transformers": "5.23.0", "platform": "synthetic CPU fixture"},
                "constraints": self.records, "request_memory": self.memory}

    monkeypatch.setattr(qualification, "HFBackend", SyntheticHF)
    monkeypatch.setattr(run_llm, "HFBackend", SyntheticHF)
    monkeypatch.setattr(qualification.metadata, "version", lambda name: "synthetic-fixture" if name == "torch" else "5.23.0")
    probe_script = qualification._script("probe_cuda_inference.py")
    probe = {"schema_version": 1, "probe_kind": "llama31_bfloat16_sdpa_kernel_v1", "status": "passed",
        "model_weights_loaded": False, "network_access_requested": False, "math_backend_enabled": False,
        "chunk_tokens": config.prefill_chunk_size, "prefix_tokens": config.context_window_tokens,
        "cases": [{**case.description(), "status": "passed", "finite_output": True,
                   "peak_allocated_bytes": GIB, "peak_reserved_bytes": 2 * GIB, "total_memory_bytes": 32 * GIB,
                   "sdpa_operators": ["aten::scaled_dot_product_attention", "aten::_scaled_dot_product_efficient_attention"]}
                  for case in probe_script.probe_cases(config.prefill_chunk_size, config.context_window_tokens)],
        "device": {"index": 0, "name": "synthetic CPU fixture GPU", "capability": [12, 0], "bfloat16_supported": True},
        "runtime": {"torch": "synthetic-fixture", "cuda": "13.0", "python": "synthetic-fixture", "platform": "synthetic CPU fixture"},
        "transformers_package_version": "5.23.0"}
    kernel = tmp_path / "kernel.json"
    exp._write(kernel, probe)
    original_run = exp.subprocess.run
    def launch(command, **kwargs):
        if len(command) > 1 and command[1] == "scripts/run_llm.py":
            return SimpleNamespace(returncode=run_llm.main(command[2:]))
        return original_run(command, **kwargs)
    monkeypatch.setattr(exp.subprocess, "run", launch)
    return SimpleNamespace(bundle=bundle, manifest=manifest, config=config, tokenizer=tokenizer,
        backend=SyntheticHF, kernel=kernel, output=tmp_path / "qualification", results=tmp_path / "results")


def _qualify(case):
    receipt = qualification.qualify_experiment(bundle=case.bundle, kernel_report=case.kernel, output_dir=case.output)
    assert receipt["status"] == "passed", receipt["failures"]
    return receipt


def _run(case):
    _qualify(case)
    assert exp.run_experiment(case.bundle, case.results, backend="hf", inference_only=True, qualification=case.output) == 0
    return results_module.verify_gpu_results(case.bundle, case.results)


def test_public_v4_prepare_qualify_run_and_portable_cpu_verify(portable_v4, monkeypatch):
    case = portable_v4
    assert case.manifest["request_count"] == 6 and all(row["fits"] for row in case.manifest["token_budget"])
    byte_helper = "src/telemetry_reasoning/models/constrained_bytes.py"
    assert case.manifest["source_files"][byte_helper] == exp._fingerprint(exp.ROOT / byte_helper)
    assert all(row["output_constraint"]["policy"] == "observed_json_v2" for row in case.manifest["token_budget"])
    _run(case)
    assert case.backend.generated == 7  # One longest request, then six declared inference requests.
    for task, ending in (("pick_up_object", "natural_model_choice"), ("transport_object", "forced_budget_closure")):
        inference = exp._json(case.results / task / "inference/run_manifest.json")
        assert inference["backend_provenance"]["implementation"] == "transformers_batched_greedy_v4"
        assert {row["completion"]["explanation_termination"] for row in inference["backend_provenance"]["constraints"]} == {ending}
    original_import = builtins.__import__
    def no_model_runtime(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "transformers", "peft", "trl", "huggingface_hub", "bitsandbytes"}:
            pytest.fail("portable CPU verification imported an optional model runtime: " + name)
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_model_runtime)
    checked = results_module.verify_gpu_results(case.bundle, case.results)
    assert all(row["validated_fit_requests"] == 3 for row in checked["request_coverage"].values())
    # Acceptance booleans exercise receipt logic on declared fakes only.
    assert checked["acceptance_state"]["diagnostic_quality_evaluated"] is False
    transferred = case.bundle.parent / "independent-transfer"
    shutil.copytree(case.bundle, transferred / "bundle")
    shutil.copytree(case.results, transferred / "results")
    assert results_module.verify_gpu_results(transferred / "bundle", transferred / "results") == checked


@pytest.mark.parametrize("mutation", ["termination", "wire_bytes", "missing_completion", "static_constraint", "implementation"])
def test_qualification_semantics_cannot_be_replaced_by_rehashed_claims(portable_v4, mutation):
    case = portable_v4
    _qualify(case)
    path = case.output / "inference/run_manifest.json"
    inference = exp._json(path)
    provenance = inference["backend_provenance"]
    if mutation == "termination": provenance["constraints"][0]["completion"]["explanation_termination"] = "natural_model_choice"
    elif mutation == "wire_bytes": provenance["constraints"][0]["completion"]["explanation_wire_bytes"] -= 1
    elif mutation == "missing_completion": provenance["constraints"][0].pop("completion")
    elif mutation == "static_constraint": provenance["constraints"][0]["token_bytes_sha256"] = "0" * 64
    else: provenance["implementation"] = "transformers_batched_greedy_v3"
    exp._write(path, inference)
    receipt = exp._json(case.output / qualification.RECEIPT)
    receipt["backend_provenance"] = provenance
    receipt["files"] = exp._inventory(case.output, (qualification.RECEIPT,))
    exp._write(case.output / qualification.RECEIPT, receipt)
    with pytest.raises(ValueError, match="termination|bounded|provenance"):
        qualification.verify_qualification(case.bundle, case.output)


@pytest.mark.parametrize("mutation", ["natural_to_forced", "forced_to_natural", "wire_bytes", "static_constraint", "implementation"])
def test_return_verifier_independently_replays_v2_metadata_after_rehash(portable_v4, mutation):
    case = portable_v4
    _run(case)
    task = "transport_object" if mutation == "forced_to_natural" else "pick_up_object"
    path = case.results / task / "inference/run_manifest.json"
    inference = exp._json(path)
    provenance = inference["backend_provenance"]
    if mutation == "natural_to_forced": provenance["constraints"][0]["completion"]["explanation_termination"] = "forced_budget_closure"
    elif mutation == "forced_to_natural": provenance["constraints"][0]["completion"]["explanation_termination"] = "natural_model_choice"
    elif mutation == "wire_bytes": provenance["constraints"][0]["completion"]["explanation_wire_bytes"] += 1
    elif mutation == "static_constraint": provenance["constraints"][0]["worst_case_tokens_including_eos"] -= 1
    else: provenance["implementation"] = "transformers_batched_greedy_v3"
    exp._write(path, inference)
    _rebind_results(case.results)
    with pytest.raises(ValueError, match="metadata|constraints|CUDA"):
        results_module.verify_gpu_results(case.bundle, case.results)


def test_v4_output_proof_refuses_in_cpu_preparation_before_backend(portable_v4):
    case = portable_v4
    tree_path = next((case.bundle / "tasks/pick_up_object/bt").glob("*.json"))
    from telemetry_reasoning.schemas import PairedBehaviorTree
    tree = PairedBehaviorTree.model_validate_json(tree_path.read_bytes())
    prompt = build_prompt(tree, "main", template_dir=case.config.prompt_dir,
                          serialization=case.config.prompt_serialization)
    too_small = case.config.model_copy(update={"max_new_tokens": 512})
    with pytest.raises(ValueError, match="needs at least"):
        exp.request_preflight(too_small, case.tokenizer, prompt, tree.metadata.task.value, tree.metadata.pair_id, "main")
    assert case.backend.generated == 0
