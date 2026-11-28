"""Strict local LoRA provenance and shape checks before loading adapter weights.

This new contract deliberately refuses historical/synthetic training receipts.
Verification uses standard-library file/header reads and imports no Torch/PEFT.
Loading is explicit, cache-only, frozen, and never falls back to the base model.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import importlib
import importlib.metadata
import math
from pathlib import Path, PurePosixPath
import re
import struct
from typing import Annotated, Any, Iterator, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from telemetry_reasoning.eval.review import digest, loads
from telemetry_reasoning.models.training_data import PreferenceProvenance


Digest = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{64}$")]
Revision = Annotated[str, Field(strict=True, pattern=r"^[0-9a-f]{40}$")]
Nonempty = Annotated[str, Field(strict=True, min_length=1, pattern=r"\S")]
PositiveInt = Annotated[int, Field(strict=True, gt=0)]


def _relative(name: str) -> str:
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or ".." in path.parts
            or "\\" in name or path.as_posix() != name or any(ord(char) < 32 for char in name)):
        raise ValueError("adapter paths must be safe relative POSIX paths")
    if name in {".", ""}:
        raise ValueError("empty adapter path")
    return name


SemVer = Annotated[str, Field(strict=True, pattern=r"^[0-9]+\.[0-9]+\.[0-9]+(?:[a-zA-Z0-9.+-]*)$")]


class AdapterCompatibility(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    base_model_id: Nonempty
    base_revision: Revision
    trained_variant: Literal["baseline_2", "baseline_3", "main"]
    prompt_serialization: Literal["legacy_json_v1", "telemetry_columnar_v1"]
    output_protocol: Literal["none", "observed_json_v1", "observed_json_v2"]
    response_policy: Literal["strict_json_v1", "json_or_fenced_v1"]
    tokenizer_id: Nonempty
    tokenizer_revision: Revision
    tokenizer_inventory_sha256: Digest
    chat_template_sha256: Digest
    prompt_template_sha256: Digest
    dtype: Literal["float32", "float16", "bfloat16"]
    quantization: Literal["none", "bnb_nf4_bf16_v1"]

    @model_validator(mode="after")
    def _tokenizer_matches(self) -> "AdapterCompatibility":
        if (self.base_model_id, self.base_revision) != (self.tokenizer_id, self.tokenizer_revision):
            raise ValueError("adapter tokenizer must match the exact base model/revision")
        if self.quantization == "bnb_nf4_bf16_v1" and self.dtype != "bfloat16":
            raise ValueError("bnb_nf4_bf16_v1 requires bfloat16 compute precision")
        return self


class Artifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    sha256: Digest
    size_bytes: PositiveInt


class TensorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    file: Nonempty
    shape: tuple[PositiveInt, PositiveInt]
    dtype: Literal["F16", "BF16", "F32"]

    @field_validator("file")
    @classmethod
    def _file(cls, value: str) -> str:
        return _relative(value)


class AdapterSpec(AdapterCompatibility):
    schema_version: Literal[1]
    adapter_id: Nonempty
    peft_version: SemVer
    bitsandbytes_version: SemVer | None = None
    adapter_dir: Nonempty
    training_run_manifest: Nonempty
    training_data_manifest: Nonempty
    files: dict[str, Artifact]
    tensor_specs: dict[str, TensorSpec]

    @field_validator("schema_version", mode="before")
    @classmethod
    def _version(cls, value: Any) -> Any:
        if type(value) is not int:
            raise ValueError("adapter schema version must be the integer 1")
        return value

    @field_validator("adapter_dir", "training_run_manifest", "training_data_manifest")
    @classmethod
    def _path(cls, value: str) -> str:
        return _relative(value)

    @model_validator(mode="after")
    def _inventory(self) -> "AdapterSpec":
        if self.quantization == "bnb_nf4_bf16_v1" and not self.bitsandbytes_version:
            raise ValueError("bnb_nf4_bf16_v1 adapter requires pinned bitsandbytes_version")
        if self.quantization == "none" and self.bitsandbytes_version is not None:
            raise ValueError("unquantized adapter must not declare bitsandbytes_version")
        for name in self.files:
            _relative(name)
            if Path(name).suffix.lower() in {".bin", ".pt", ".pth", ".pkl", ".pickle", ".py"}:
                raise ValueError("adapter inventory must not include pickle or executable artifacts")
        required = {self.training_run_manifest, self.training_data_manifest,
                    self.adapter_dir + "/adapter_config.json"}
        if not required <= set(self.files) or not self.tensor_specs:
            raise ValueError("adapter requires complete receipt/config/weight inventories")
        if any(tensor.file not in self.files or not tensor.file.startswith(self.adapter_dir + "/")
               or not tensor.file.endswith(".safetensors") for tensor in self.tensor_specs.values()):
            raise ValueError("every tensor must name an inventoried local safetensors weight file")
        return self

    def compatibility(self) -> AdapterCompatibility:
        return AdapterCompatibility.model_validate({name: getattr(self, name) for name in AdapterCompatibility.model_fields})


def _safe_file(root: Path, name: str) -> Path:
    _relative(name)
    path = root
    for part in PurePosixPath(name).parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"adapter paths cannot contain symlinks: {name}")
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f"adapter input must be a regular unaliased file: {name}")
    return path


def _fingerprint(path: Path) -> dict[str, Any]:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return {"sha256": hasher.hexdigest(), "size_bytes": path.stat().st_size}


def safetensors_inventory(path: Path) -> dict[str, dict[str, Any]]:
    """Validate headers, exact dense offsets and finite LoRA values without Torch.

    Format: https://github.com/huggingface/safetensors#format . Unsupported
    numeric types and empty/scalar tensors are refused by this LoRA contract.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated safetensors header")
        header_size = int.from_bytes(prefix, "little")
        if header_size < 2 or header_size > 16 * 1024 * 1024 or header_size + 8 >= size:
            raise ValueError("invalid/empty safetensors header or payload")
        raw_header = handle.read(header_size)
        if not raw_header.startswith(b"{"):
            raise ValueError("safetensors header must start with a JSON object")
        header = loads(raw_header)
        if not isinstance(header, dict):
            raise ValueError("invalid safetensors header")
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in metadata.items()):
            raise ValueError("invalid safetensors metadata")
        if not header:
            raise ValueError("adapter weights cannot be empty")
        actual, regions = {}, []
        for name, tensor in header.items():
            if not isinstance(name, str) or not name or not isinstance(tensor, dict) or set(tensor) != {"dtype", "shape", "data_offsets"}:
                raise ValueError("invalid safetensors tensor entry")
            dtype, shape, offsets = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
            if (dtype not in {"F16", "BF16", "F32"} or not isinstance(shape, list) or len(shape) != 2
                    or any(type(v) is not int or v <= 0 for v in shape)
                    or not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(v) is not int or v < 0 for v in offsets)):
                raise ValueError("LoRA tensors require positive matrix shapes and floating dtype")
            width = 4 if dtype == "F32" else 2
            start, end = offsets
            if end - start != math.prod(shape) * width or end > size - 8 - header_size:
                raise ValueError("safetensors shape/offset/payload size mismatch")
            actual[name] = {"shape": shape, "dtype": dtype}
            regions.append((start, end, dtype))
        boundary = 0
        for start, end, dtype in sorted(regions):
            if start != boundary:
                raise ValueError("safetensors payload contains gaps or overlapping tensors")
            boundary = end
            handle.seek(8 + header_size + start)
            remaining = end - start
            width, format_code, exponent = (4, "I", 0x7F800000) if dtype == "F32" else (2, "H", 0x7F80 if dtype == "BF16" else 0x7C00)
            while remaining:
                block = handle.read(min(1024 * 1024, remaining))
                if not block or len(block) % width:
                    raise ValueError("truncated safetensors values")
                if any(word[0] & exponent == exponent for word in struct.iter_unpack("<" + format_code, block)):
                    raise ValueError("adapter weights contain nonfinite values")
                remaining -= len(block)
        if boundary != size - 8 - header_size:
            raise ValueError("safetensors payload has trailing bytes")
    return actual


def _validate_training(root: Path, spec: AdapterSpec) -> dict[str, Any]:
    receipt = loads(_safe_file(root, spec.training_run_manifest).read_bytes())
    data = loads(_safe_file(root, spec.training_data_manifest).read_bytes())
    if not isinstance(receipt, dict) or not isinstance(data, dict):
        raise ValueError("adapter training receipts must be JSON objects")
    if (type(receipt.get("adapter_contract_version")) is not int
            or receipt["adapter_contract_version"] != 1 or receipt.get("status") != "completed"
            or receipt.get("optimizer_acceptance") != "executed_on_reviewed_data"
            or receipt.get("training_acceptance") != "reviewed_annotations_supplied"
            or receipt.get("inputs_unchanged") is not True
            or receipt.get("parameter_update_verified") is not True
            or receipt.get("save_reload_verified") is not True
            or type(receipt.get("optimizer_steps")) is not int or receipt["optimizer_steps"] < 1):
        raise ValueError("adapter requires the new completed genuine optimizer/update/save/reload receipt")
    if AdapterCompatibility.model_validate(receipt.get("adapter_compatibility")) != spec.compatibility():
        raise ValueError("training receipt compatibility differs from adapter specification")
    if receipt.get("training_data_manifest_sha256") != spec.files[spec.training_data_manifest].sha256:
        raise ValueError("training receipt does not bind the exact reviewed-data manifest")
    if (data.get("training_acceptance") != "reviewed_annotations_supplied"
            or data.get("preference_mode") != "human_reviewed" or data.get("excluded_splits") != ["test"]
            or data.get("split_unit") != "(task, initial_condition_id)"
            or data.get("effective_configuration", {}).get("synthetic_demo") is not False
            or data.get("effective_configuration", {}).get("prompt_serialization") != spec.prompt_serialization):
        raise ValueError("adapter data must be genuine reviewed grouped train/dev with the same input protocol")
    artifacts = receipt.get("artifacts")
    expected = {name: value.model_dump(mode="json") for name, value in spec.files.items()
                if name != spec.training_run_manifest}
    if artifacts != expected:
        raise ValueError("training receipt artifact inventory differs from adapter package")
    records = receipt.get("selected_records")
    if not isinstance(records, list) or not records:
        raise ValueError("adapter receipt requires reviewed per-row provenance")
    counts, groups, identities, annotations = {"train": 0, "dev": 0}, {}, set(), set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid selected training record")
        split, variant = record.get("split"), record.get("model_variant")
        if split not in counts or variant != spec.trained_variant:
            raise ValueError("adapter selected records contain test or foreign-variant rows")
        task, pair, condition = record.get("task"), record.get("pair_id"), record.get("initial_condition_id")
        if any(not isinstance(value, str) or not value.strip() for value in (task, pair, condition)):
            raise ValueError("adapter selected records require task/pair/group identities")
        identity, group = (task, pair, variant), (task, condition)
        if identity in identities or (group in groups and groups[group] != split):
            raise ValueError("adapter training identities duplicate or condition groups cross splits")
        identities.add(identity)
        groups[group] = split
        provenance = PreferenceProvenance.model_validate(record.get("preference_provenance"))
        if provenance.kind != "human_reviewed" or provenance.annotation_id in annotations:
            raise ValueError("adapter requires unique actual human-reviewed annotation provenance")
        if provenance.packet_id is not None and provenance.packet_review_complete is not True:
            raise ValueError("adapter cannot consume incomplete/disputed annotation packets")
        annotations.add(provenance.annotation_id)
        if record.get("prompt_sha256") != provenance.prompt_sha256:
            raise ValueError("adapter training prompt hash differs from its reviewer binding")
        for field in ("chosen_sha256", "rejected_sha256"):
            if not isinstance(record.get(field), str) or not re.fullmatch("[0-9a-f]{64}", record[field]):
                raise ValueError("adapter requires exact reviewed response hashes")
        if record["chosen_sha256"] == record["rejected_sha256"]:
            raise ValueError("adapter chosen/rejected responses must differ")
        counts[split] += 1
    declared_counts = receipt.get("rows")
    if (not all(counts.values()) or not isinstance(declared_counts, dict)
            or any(type(value) is not int for value in declared_counts.values()) or declared_counts != counts):
        raise ValueError("adapter requires nonempty exact reviewed train/dev counts")
    return receipt


@dataclass(frozen=True)
class VerifiedAdapter:
    spec: AdapterSpec
    root: Path
    spec_path: Path
    spec_sha256: str
    receipt: Mapping[str, Any]

    @property
    def adapter_path(self) -> Path:
        return self.root / self.spec.adapter_dir

    def provenance(self) -> dict[str, Any]:
        return {"adapter_id": self.spec.adapter_id, "adapter_spec_sha256": self.spec_sha256,
                "training_run_manifest_sha256": self.spec.files[self.spec.training_run_manifest].sha256,
                "training_data_manifest_sha256": self.spec.files[self.spec.training_data_manifest].sha256,
                "compatibility": self.spec.compatibility().model_dump(mode="json"),
                "optimizer_acceptance": self.receipt["optimizer_acceptance"],
                "adapter_quality": "not_established_by_loading"}


def verify_adapter(spec_path: str | Path, *, expected: AdapterCompatibility | Mapping[str, Any]) -> VerifiedAdapter:
    path = Path(spec_path)
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1 or path.parent.is_symlink():
        raise ValueError("adapter specification must be a regular local file")
    root = path.parent
    spec = AdapterSpec.model_validate(loads(path.read_bytes()))
    expected = AdapterCompatibility.model_validate(expected)
    if spec.compatibility() != expected:
        raise ValueError("adapter base/variant/tokenizer/input/precision compatibility mismatch")
    files = {name: _safe_file(root, name) for name in spec.files}
    for name, file in files.items():
        if _fingerprint(file) != spec.files[name].model_dump(mode="json"):
            raise ValueError(f"adapter artifact hash/size changed: {name}")
    adapter_root = root / spec.adapter_dir
    actual = {file.relative_to(root).as_posix() for file in adapter_root.rglob("*") if file.is_file()}
    declared = {name for name in files if name.startswith(spec.adapter_dir + "/")}
    if actual != declared or any(file.is_symlink() for file in adapter_root.rglob("*")):
        raise ValueError("adapter directory inventory is incomplete or contains unexpected files")
    config = loads(files[spec.adapter_dir + "/adapter_config.json"].read_bytes())
    if not isinstance(config, dict):
        raise ValueError("adapter configuration must be a JSON object")
    if (config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM"
            or config.get("base_model_name_or_path") != spec.base_model_id
            or config.get("revision") != spec.base_revision or config.get("inference_mode") is not True
            or config.get("bias", "none") != "none" or config.get("modules_to_save")
            or config.get("use_dora", False) or config.get("use_rslora", False)
            or config.get("fan_in_fan_out", False) or config.get("rank_pattern") or config.get("alpha_pattern")):
        raise ValueError("adapter config must be a plain inference LoRA for the exact pinned base")
    rank, targets = config.get("r"), config.get("target_modules")
    if (type(rank) is not int or rank < 1 or not isinstance(targets, list) or not targets
            or any(not isinstance(target, str) or not target.strip() for target in targets)
            or len(set(targets)) != len(targets)):
        raise ValueError("adapter requires positive rank and explicit unique target_modules")
    tensors = {}
    weight_files = {tensor.file for tensor in spec.tensor_specs.values()}
    if {name for name in declared if name.endswith(".safetensors")} != weight_files:
        raise ValueError("adapter safetensors files do not match tensor inventory")
    for name in sorted(weight_files):
        for key, metadata in safetensors_inventory(files[name]).items():
            if key in tensors:
                raise ValueError("adapter tensor duplicated across weight files")
            tensors[key] = {"file": name, **metadata}
    expected_tensors = {name: {"file": tensor.file, "shape": list(tensor.shape), "dtype": tensor.dtype}
                        for name, tensor in spec.tensor_specs.items()}
    if tensors != expected_tensors:
        raise ValueError("adapter tensor names/shapes/dtypes differ from declaration")
    pairs = {}
    for name, tensor in tensors.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])\.weight", name)
        if match is None or match[1].rsplit(".", 1)[-1] not in targets:
            raise ValueError("adapter contains an undeclared or non-LoRA target tensor")
        pairs.setdefault(match[1], {})[match[2]] = tensor["shape"]
    if any(set(parts) != {"A", "B"} or parts["A"][0] != rank or parts["B"][1] != rank
           for parts in pairs.values()):
        raise ValueError("adapter LoRA A/B pairs do not match configured rank")
    receipt = _validate_training(root, spec)
    # Recheck streamed files after the header/provenance audit.
    for name, file in files.items():
        if _fingerprint(file) != spec.files[name].model_dump(mode="json"):
            raise ValueError("adapter package changed during verification")
    return VerifiedAdapter(spec, root.resolve(), path.resolve(), _fingerprint(path)["sha256"], receipt)


def load_verified_adapter(
    base_model: Any,
    verified: VerifiedAdapter,
    *,
    loaded_revision: str | None = None,
) -> Any:
    """Load only a verified local adapter; every error propagates to the caller.

    PEFT may modify the supplied model in place. Callers must discard their model
    on a load failure and must never continue with an unadapted base fallback.
    """
    current = verify_adapter(verified.spec_path, expected=verified.spec.compatibility())
    if current.spec_sha256 != verified.spec_sha256:
        raise ValueError("adapter specification changed after preflight")
    actual_peft = importlib.metadata.version("peft")
    if actual_peft != verified.spec.peft_version:
        raise ValueError(f"adapter requires pinned PEFT {verified.spec.peft_version}; found {actual_peft}")
    if verified.spec.quantization == "bnb_nf4_bf16_v1":
        try:
            actual_bnb = importlib.metadata.version("bitsandbytes")
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError("bnb_nf4_bf16_v1 adapter requires installed bitsandbytes") from exc
        if actual_bnb != verified.spec.bitsandbytes_version:
            raise ValueError(f"adapter requires pinned bitsandbytes {verified.spec.bitsandbytes_version}; found {actual_bnb}")
    config = getattr(base_model, "config", None)
    model_name = getattr(config, "_name_or_path", None)
    model_revision = getattr(config, "_commit_hash", None)
    # Transformers 5.23 drops config._commit_hash on local loads; callers that
    # loaded the pinned revision cache-only pass loaded_revision explicitly.
    # Direct callers with neither metadata nor loaded_revision still fail closed.
    if (model_name != verified.spec.base_model_id
            or (model_revision is not None and model_revision != verified.spec.base_revision)
            or (loaded_revision is not None and loaded_revision != verified.spec.base_revision)
            or (model_revision is None and loaded_revision is None)):
        raise ValueError("loaded base model does not match adapter's pinned identity")
    if str(getattr(base_model, "dtype", None)).removeprefix("torch.") != verified.spec.dtype:
        raise ValueError("loaded base model precision differs from adapter comparison requirements")
    if verified.spec.quantization == "bnb_nf4_bf16_v1":
        quant_config = (getattr(getattr(base_model, "hf_quantizer", None), "quantization_config", None)
                        or getattr(config, "quantization_config", None))
        if (getattr(base_model, "is_loaded_in_4bit", False) is not True
                or getattr(base_model, "is_loaded_in_8bit", False)
                or getattr(quant_config, "load_in_4bit", False) is not True
                or getattr(quant_config, "bnb_4bit_quant_type", None) != "nf4"
                or getattr(quant_config, "bnb_4bit_use_double_quant", False) is not True
                or str(getattr(quant_config, "bnb_4bit_compute_dtype", None)).removeprefix("torch.") != verified.spec.dtype):
            raise ValueError("adapter comparison requires the exact declared BnB NF4 BF16 base")
    elif (getattr(base_model, "is_loaded_in_4bit", False) or getattr(base_model, "is_loaded_in_8bit", False)
            or getattr(base_model, "hf_quantizer", None) is not None
            or getattr(config, "quantization_config", None) is not None):
        raise ValueError("adapter comparison requires the declared unquantized base")
    # Check base layer shapes before PEFT can mutate the supplied model.
    modules = dict(base_model.named_modules())
    for name, tensor in verified.spec.tensor_specs.items():
        match = re.fullmatch(r"base_model\.model\.(.+)\.lora_([AB])\.weight", name)
        if match is None or match[1] not in modules:
            raise ValueError("adapter target is absent from the loaded base model")
        target = modules[match[1]]
        weight = getattr(target, "weight", None)
        if verified.spec.quantization == "bnb_nf4_bf16_v1":
            in_features = getattr(target, "in_features", None)
            out_features = getattr(target, "out_features", None)
            if (type(in_features) is not int or type(out_features) is not int
                    or in_features <= 0 or out_features <= 0):
                raise ValueError("adapter target lacks valid 4-bit linear feature dimensions")
            if getattr(weight, "quant_state", None) is None and type(target).__name__ != "Linear4bit":
                raise ValueError("adapter target is not a 4-bit quantized linear layer")
            shape = (out_features, in_features)
        else:
            shape = tuple(getattr(weight, "shape", ()))
        if len(shape) != 2 or (match[2] == "A" and tensor.shape[1] != shape[1]) or (match[2] == "B" and tensor.shape[0] != shape[0]):
            raise ValueError("adapter target tensor shape is incompatible with loaded base weight")
    peft = importlib.import_module("peft")
    model = peft.PeftModel.from_pretrained(base_model, str(verified.adapter_path),
        adapter_name="verified", is_trainable=False, local_files_only=True,
        autocast_adapter_dtype=False, low_cpu_mem_usage=False)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@contextmanager
def adapter_inference_context(model: Any, *, enabled: bool) -> Iterator[Any]:
    """Use the same loaded model and precision for enabled/disabled conditions."""
    if type(enabled) is not bool or not callable(getattr(model, "disable_adapter", None)):
        raise ValueError("adapter control requires a PEFT model and explicit boolean condition")
    if getattr(model, "training", False):
        raise ValueError("adapter comparison requires model.eval()")
    if enabled:
        yield model
    else:
        with model.disable_adapter():
            yield model
