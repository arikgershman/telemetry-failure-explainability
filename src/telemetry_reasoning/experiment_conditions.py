"""Explicit model-view identities and matched adapter deployment conditions."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath
import shutil
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

VARIANTS = ("baseline_2", "baseline_3", "main")


class ConditionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    condition_version: Literal[1] = 1
    name: Literal["base", "adapter_disabled", "adapter_enabled"] = "base"
    variants: tuple[Literal["baseline_2", "baseline_3", "main"], ...] = VARIANTS
    adapter_spec: str | None = None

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
