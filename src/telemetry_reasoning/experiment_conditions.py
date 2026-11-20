"""Explicit model-view identities and matched adapter deployment conditions."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import shutil
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

VARIANTS = ("baseline_2", "baseline_3", "main")


class ConditionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    condition_version: Literal[1] = 1
    name: Literal["base", "adapter_disabled", "adapter_enabled"] = "base"
    variants: tuple[Literal["baseline_2", "baseline_3", "main"], ...] = VARIANTS
    adapter_spec: str | None = None

    @field_validator("condition_version", mode="before")
    @classmethod
    def version_is_integer(cls, value):
        if type(value) is not int:
            raise ValueError("condition_version must be an integer")
        return value

    @model_validator(mode="after")
    def valid_scope(self):
        if not self.variants or len(set(self.variants)) != len(self.variants):
            raise ValueError("condition variants must be nonempty and unique")
        if self.name == "base":
            if self.adapter_spec is not None:
                raise ValueError("base condition cannot silently load an adapter")
        else:
            if self.variants != ("main",):
                raise ValueError("adapter deployment conditions require a separate main-only run")
            relative = PurePosixPath(self.adapter_spec or "")
            if (not self.adapter_spec or not relative.parts or relative.is_absolute() or ".." in relative.parts
                    or relative.as_posix() != self.adapter_spec or "\\" in self.adapter_spec
                    or any(ord(c) < 32 for c in self.adapter_spec)):
                raise ValueError("adapter condition requires a safe relative adapter specification")
        return self


def condition_for(manifest):
    """Legacy bundles retain their declared three-view base condition."""
    return ConditionSpec.model_validate(manifest.get("condition", {}))


def compatibility(config, tokenizer, tokenizer_lock, prompt):
    from telemetry_reasoning.models.adapters import AdapterCompatibility
    from telemetry_reasoning.eval.review import digest
    if not isinstance(tokenizer.chat_template, str) or not tokenizer.chat_template:
        raise ValueError("adapter requires an exact instruction tokenizer template")
    return AdapterCompatibility(
        base_model_id=config.model_id, base_revision=config.revision,
        trained_variant=prompt.variant.value, prompt_serialization=config.prompt_serialization,
        tokenizer_id=tokenizer_lock["model_id"], tokenizer_revision=tokenizer_lock["revision"],
        tokenizer_inventory_sha256=digest(tokenizer_lock["files"]),
        chat_template_sha256=hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        prompt_template_sha256=prompt.template_sha256, dtype=config.dtype,
        quantization=config.quantization, output_protocol=config.decoding_constraint,
        response_policy=config.response_policy,
    )


def copy_adapter_package(spec_path, destination, expected):
    """Copy an independently verified package; never transfer weights of the base."""
    from telemetry_reasoning.models.adapters import verify_adapter
    spec_path, destination = Path(spec_path), Path(destination)
    verified = verify_adapter(spec_path, expected=expected)
    if destination.exists() or destination.is_symlink():
        raise ValueError("adapter bundle destination must be absent")
    destination.mkdir(parents=True)
    for name in verified.spec.files:
        source, target = spec_path.parent / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    shutil.copyfile(spec_path, destination / "adapter_spec.json")
    # Reverify bytes after copying, including every reviewed-data/training binding.
    copied = verify_adapter(destination / "adapter_spec.json", expected=expected)
    if copied.spec != verified.spec:
        raise ValueError("adapter specification changed during preparation")
    return copied


def verify_condition_adapter(bundle, manifest):
    """Check portable deployment compatibility without importing a tokenizer."""
    from types import SimpleNamespace
    from telemetry_reasoning import experiments as exp
    from telemetry_reasoning.models.adapters import verify_adapter
    from telemetry_reasoning.models.llm import load_llm_config
    from telemetry_reasoning.models.prompts import ModelVariant, TEMPLATE_FILENAMES
    condition = condition_for(manifest)
    if condition.name == "base":
        return None
    config = load_llm_config(Path(bundle) / "configs/llm.yaml")
    lock = manifest["tokenizer"]
    for name, expected in lock["files"].items():
        if exp._fingerprint(exp._safe(bundle, "tokenizer/" + name)) != expected:
            raise ValueError("adapter tokenizer differs from the pinned bundle")
    chat = exp._json(Path(bundle) / "tokenizer/tokenizer_config.json").get("chat_template")
    template = (config.prompt_dir / TEMPLATE_FILENAMES[ModelVariant.MAIN]).read_bytes()
    expected = compatibility(config, SimpleNamespace(chat_template=chat), lock,
        SimpleNamespace(variant=ModelVariant.MAIN, template_sha256=hashlib.sha256(template).hexdigest()))
    return verify_adapter(exp._safe(bundle, condition.adapter_spec), expected=expected)


def verify_matched_conditions(disabled_bundle, enabled_bundle, *, disabled_results=None, enabled_results=None):
    """Verify paired main-only deployment inputs and, optionally, actual runtimes.

    A static match establishes only frozen input/settings equality. Supplying
    both returned runs additionally checks independent HF receipts and actual
    recorded runtime/provenance equality. Refusals and response errors remain
    in the returned coverage; this establishes no diagnostic improvement.
    """
    from telemetry_reasoning import experiments as exp
    from telemetry_reasoning.eval.review import digest
    if (disabled_results is None) != (enabled_results is None):
        raise ValueError("both enabled and disabled result directories are required for runtime comparison")
    bundles = {"disabled": Path(disabled_bundle), "enabled": Path(enabled_bundle)}
    manifests = {name: exp.verify_experiment(path) for name, path in bundles.items()}
    conditions = {name: condition_for(manifest) for name, manifest in manifests.items()}
    for name, condition in conditions.items():
        if condition.name != "adapter_" + name or condition.variants != ("main",):
            raise ValueError("matched comparison requires disabled/enabled main-only adapter conditions in that order")
    fields = ("files", "token_budget", "split", "scope", "pair_counts", "tasks", "tokenizer",
              "source_files", "dataset_release_status", "dataset_certification")
    for field in fields:
        if any(field not in manifest for manifest in manifests.values()):
            raise ValueError(f"matched condition manifest is missing required {field}")
        if manifests["disabled"][field] != manifests["enabled"][field]:
            raise ValueError(f"enabled/disabled frozen {field} differ")
    adapters = {name: verify_condition_adapter(bundles[name], manifest) for name, manifest in manifests.items()}
    if (adapters["disabled"].spec_sha256 != adapters["enabled"].spec_sha256
            or adapters["disabled"].provenance() != adapters["enabled"].provenance()):
        raise ValueError("enabled/disabled adapter specifications or training provenance differ")
    bundle_hashes = {name: exp._fingerprint(path / "bundle_manifest.json")["sha256"]
                     for name, path in bundles.items()}
    report = {"schema_version": 1, "kind": "matched_adapter_conditions",
              "input_settings_match": True, "runtime_verified": False,
              "status": "matched_inputs_runtime_unverified", "quality_improvement_evaluated": False,
              "bundle_manifest_sha256": bundle_hashes,
              "condition": {name: value.model_dump(mode="json") for name, value in conditions.items()},
              "matched_manifest_fields": list(fields),
              "input_inventory_sha256": digest(manifests["disabled"]["files"]),
              "adapter": adapters["disabled"].provenance()}
    if disabled_results is None:
        return report
    from telemetry_reasoning import experiment_results as er
    results = {"disabled": Path(disabled_results), "enabled": Path(enabled_results)}
    result_receipts = {name: exp._fingerprint(path / "experiment_receipt.json") for name, path in results.items()}
    # Score response errors explicitly rather than dropping failed diagnoses or
    # changing the cohort to the intersection of successful requests.
    verified = {name: er.verify_gpu_results(bundles[name], path, score_response_errors=True)
                for name, path in results.items()}
    if any(value.get("backend") != "hf" or value.get("synthetic") is not False for value in verified.values()):
        raise ValueError("actual matched runtime verification requires real HF result receipts, never stubs")
    runtime_fields = ("implementation", "runtime", "model", "tokenizer", "device", "device_map", "dtype",
                      "quantization", "effective_quantization", "quantization_group_size", "kernel",
                      "execution_policy", "batch_size", "native_context_window_tokens", "token_count_method")
    runtime_by_task = {}
    for task in exp.TASKS:
        actual = {name: exp._json(path / task / "inference/run_manifest.json")["backend_provenance"]
                  for name, path in results.items()}
        for field in runtime_fields:
            if actual["disabled"].get(field) != actual["enabled"].get(field):
                raise ValueError(f"{task}: enabled/disabled actual HF {field} differ")
        adapter_values = {}
        for name, provenance in actual.items():
            adapter = provenance.get("adapter")
            if not isinstance(adapter, dict) or adapter.get("condition") != "adapter_" + name:
                raise ValueError(f"{task}: actual adapter condition is missing or reversed")
            adapter_values[name] = {key: value for key, value in adapter.items() if key != "condition"}
        if adapter_values["disabled"] != adapter_values["enabled"]:
            raise ValueError(f"{task}: enabled/disabled actual adapter provenance differ")
        runtime_by_task[task] = {field: actual["disabled"].get(field) for field in runtime_fields}
    # Bind the report to exactly the bytes independently checked above.
    for name, path in results.items():
        receipt = exp._json(path / "experiment_receipt.json")
        if (exp._fingerprint(path / "experiment_receipt.json") != result_receipts[name]
                or exp._inventory(path, ("experiment_receipt.json",)) != receipt["files"]):
            raise ValueError("matched result artifacts changed while verifying runtime settings")
    for name, path in bundles.items():
        exp.verify_experiment(path)
        if exp._fingerprint(path / "bundle_manifest.json")["sha256"] != bundle_hashes[name]:
            raise ValueError("matched bundle changed during verification")
    report.update(runtime_verified=True, status="matched_inputs_and_recorded_hf_runtime",
                  runtime_by_task=runtime_by_task,
                  experiment_receipt_sha256={name: value["sha256"] for name, value in result_receipts.items()},
                  result_verification=verified,
                  request_coverage={name: value["request_coverage"] for name, value in verified.items()})
    return report
