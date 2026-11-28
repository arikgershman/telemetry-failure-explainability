"""Reviewed-data-only, CUDA LoRA/DPO launch boundary.

Checking exports uses the CPU and imports no training runtime. Actual training
is opt-in, cache-only, bounded by resource/context guards, and never accepts
the formatter's synthetic demonstrations as optimization data.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import sys
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

from telemetry_reasoning.models.llm import MODEL_ID, MODEL_REVISION, _host_resources
from telemetry_reasoning.models.prompts import ModelVariant, SYSTEM_PROMPT
from telemetry_reasoning.models.training_data import PreferenceProvenance, verify_training_data
from telemetry_reasoning.schemas import Task

GIB = 1024 ** 3
RUNTIME_PINS = {"torch": "2.6.0", "transformers": "4.49.0", "trl": "0.15.2",
                "peft": "0.14.0", "datasets": "3.3.2", "accelerate": "1.4.0"}
PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class TrainingConfig(BaseModel):
    """A separate pinned DPO profile; no shared inference defaults are changed."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    profile: Literal[
        "legacy_cuda_bf16_dpo_v1",
        "cuda_bf16_dpo_20261120",
        "cuda_bnb_nf4_dpo_20261120",
    ] = "legacy_cuda_bf16_dpo_v1"
    method: Literal["dpo"] = "dpo"
    model_id: Literal["meta-llama/Llama-3.1-8B-Instruct"] = MODEL_ID
    revision: Literal["0e9e39f249a16976918f6564b8830bc894c89659"] = MODEL_REVISION
    device: Literal["cuda"] = "cuda"
    dtype: Literal["bfloat16"] = "bfloat16"
    quantization: Literal["none", "bnb_nf4_bf16_v1"] = "none"
    output_protocol: Literal["none", "observed_json_v1", "observed_json_v2"] = "observed_json_v2"
    response_policy: Literal["strict_json_v1", "json_or_fenced_v1"] = "strict_json_v1"
    local_files_only: Literal[True] = True
    max_length: Annotated[int, Field(strict=True, ge=1024, le=65536)] = 8192
    learning_rate: Annotated[float, Field(gt=0, le=1e-3)] = 5e-6
    beta: Annotated[float, Field(gt=0, le=20.0)] = 0.1
    epochs: Annotated[float, Field(gt=0, le=20)] = 1.0
    gradient_accumulation_steps: PositiveInt = 8
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**32)] = 723
    lora_rank: Annotated[int, Field(strict=True, ge=1, le=128)] = 16
    lora_alpha: PositiveInt = 32
    lora_dropout: Annotated[float, Field(ge=0, lt=1)] = 0.0
    target_modules: tuple[Literal["q_proj", "k_proj", "v_proj", "o_proj"], ...] = (
        "q_proj", "k_proj", "v_proj", "o_proj")
    sft_loss_weight: Annotated[float, Field(ge=0.0, le=10.0)] = 0.0
    length_normalize_dpo: bool = False
    prefix_tokens: Annotated[int, Field(strict=True, ge=0, le=256)] = 0
    prefix_weight_multiplier: Annotated[float, Field(ge=1.0, le=32.0)] = 1.0
    lr_schedule: Literal["constant", "cosine"] = "constant"
    warmup_steps: Annotated[int, Field(strict=True, ge=0, le=1000)] = 0

    @model_validator(mode="after")
    def targets_are_unique(self):
        if not self.target_modules or len(set(self.target_modules)) != len(self.target_modules):
            raise ValueError("LoRA target_modules must be nonempty and unique")
        has_rpo_options = (
            self.sft_loss_weight > 0.0
            or self.length_normalize_dpo
            or self.prefix_tokens > 0
            or self.prefix_weight_multiplier != 1.0
            or self.lr_schedule != "constant"
            or self.warmup_steps > 0
        )
        if self.profile == "cuda_bnb_nf4_dpo_20261120":
            if self.quantization != "bnb_nf4_bf16_v1":
                raise ValueError("cuda_bnb_nf4_dpo_20261120 requires quantization=bnb_nf4_bf16_v1")
            if self.lora_dropout != 0.0:
                raise ValueError("cuda_bnb_nf4_dpo_20261120 requires lora_dropout=0")
        else:
            if self.quantization != "none":
                raise ValueError(f"{self.profile} requires quantization=none")
            if has_rpo_options:
                raise ValueError(f"{self.profile} does not support QLoRA RPO/prefix/schedule extensions")
        if (self.prefix_tokens == 0) != (self.prefix_weight_multiplier == 1.0):
            raise ValueError("prefix_tokens > 0 and prefix_weight_multiplier > 1.0 must be enabled together")
        if self.beta > 1.0 and not self.length_normalize_dpo:
            raise ValueError("beta > 1.0 requires length_normalize_dpo=true")
        if self.warmup_steps > 0 and self.lr_schedule == "constant":
            raise ValueError("warmup_steps > 0 requires lr_schedule='cosine'")
        return self


def load_training_config(path: Path | str) -> TrainingConfig:
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or set(document) != {"training"}:
        raise ValueError("training config must contain exactly one 'training' mapping")
    return TrainingConfig.model_validate(document["training"])


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_rows(path: Path) -> list[dict]:
    def invalid_constant(value):
        raise ValueError(f"nonfinite JSON value: {value}")
    rows = [json.loads(line, parse_constant=invalid_constant)
            for line in path.read_text(encoding="utf-8").splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"expected JSONL objects: {path.name}")
    return rows


def _messages(value: Any, roles: list[str]) -> None:
    if (not isinstance(value, list) or len(value) != len(roles)
            or any(not isinstance(item, dict) or set(item) != {"role", "content"}
                   or item["role"] != role or not isinstance(item["content"], str)
                   or not item["content"].strip() for item, role in zip(value, roles))):
        raise ValueError("training messages must retain exact system/user/assistant roles and nonempty content")


def check_training(
    data_dir: Path | str, config_path: Path | str, variant: str, output_dir: Path | str,
    *, check_original_inputs: bool = False,
    tokenizer_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict]]]:
    """Check portable publication, provenance and split coverage without runtimes.

    A check establishes launch-input validity only. It neither tokenizes model
    inputs nor claims CUDA availability, optimizer execution, or adapter quality.
    All variants are checked for export integrity before one explicit variant
    is selected; no held-out test data can enter either split.
    """
    data_dir, config_path, output_dir = map(Path, (data_dir, config_path, output_dir))
    config = load_training_config(config_path)
    selected = ModelVariant(variant).value
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("training output directory must be absent")
    source, destination = data_dir.resolve(), output_dir.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("training output must be separate from the immutable export")
    receipt = verify_training_data(data_dir, check_inputs=check_original_inputs)
    if (receipt.get("training_acceptance") != "reviewed_annotations_supplied"
            or receipt.get("preference_mode") != "human_reviewed"
            or receipt.get("effective_configuration", {}).get("synthetic_demo") is not False):
        raise ValueError("GPU training requires reviewed_annotations_supplied; synthetic_demo_only exports cannot train")
    if (receipt.get("excluded_splits") != ["test"]
            or receipt.get("split_unit") != "(task, initial_condition_id)"):
        raise ValueError("training export must exclude test and preserve task/initial-condition groups")
    rows = {split: _read_rows(data_dir / f"dpo/{split}.jsonl") for split in ("train", "dev")}
    sft = {split: _read_rows(data_dir / f"sft/{split}.jsonl") for split in rows}
    sidecar = _read_rows(data_dir / "records.jsonl")
    indexes: set[tuple[str, int]] = set()
    identities, annotations = set(), set()
    groups: dict[tuple[str, str], str] = {}
    pair_groups: dict[tuple[str, str], tuple[str, str]] = {}
    variants = set()
    chosen_rows: dict[str, list[dict]] = {split: [] for split in rows}
    selected_records = []
    for record in sidecar:
        split, row_index = record.get("split"), record.get("row")
        if (split not in rows or type(row_index) is not int or not 0 <= row_index < len(rows[split])
                or (split, row_index) in indexes):
            raise ValueError("sidecar must uniquely cover every train/dev row without test entries")
        indexes.add((split, row_index))
        if record.get("dpo_file") != f"dpo/{split}.jsonl" or record.get("sft_file") != f"sft/{split}.jsonl":
            raise ValueError("sidecar filenames disagree with split")
        task, pair = Task(record["task"]).value, record["pair_id"]
        model_variant = ModelVariant(record["model_variant"]).value
        variants.add(model_variant)
        condition = record["initial_condition_id"]
        if (not isinstance(pair, str) or not pair.strip()
                or isinstance(condition, bool) or not isinstance(condition, (str, int))
                or not str(condition).strip()):
            raise ValueError("sidecar pair and condition IDs must be nonempty")
        identity = (task, pair, model_variant)
        if identity in identities:
            raise ValueError("duplicate task/pair/variant preference")
        identities.add(identity)
        group = (task, str(condition))
        if groups.get(group, split) != split:
            raise ValueError("initial-condition group overlaps train and dev")
        groups[group] = split
        assignment = (split, str(condition))
        if pair_groups.get((task, pair), assignment) != assignment:
            raise ValueError("a task-local pair cannot change split or initial condition across variants")
        pair_groups[task, pair] = assignment
        provenance = PreferenceProvenance.model_validate(record["preference_provenance"])
        if provenance.kind != "human_reviewed" or provenance.annotation_id in annotations:
            raise ValueError("every preference requires a unique human_reviewed annotation")
        annotations.add(provenance.annotation_id)
        row = rows[split][row_index]
        if set(row) != {"prompt", "chosen", "rejected"}:
            raise ValueError("DPO row must have exactly prompt/chosen/rejected")
        _messages(row["prompt"], ["system", "user"])
        _messages(row["chosen"], ["assistant"])
        _messages(row["rejected"], ["assistant"])
        if row["prompt"][0]["content"] != SYSTEM_PROMPT:
            raise ValueError("training system instructions differ from inference")
        if row["chosen"] == row["rejected"]:
            raise ValueError("chosen and rejected responses must differ")
        prompt_sha = _hash(_canonical(row["prompt"]).encode())
        if (prompt_sha != record["prompt_sha256"] or prompt_sha != provenance.prompt_sha256
                or provenance.bt_sha256 != record["bt"]["sha256"]
                or any(_hash(row[key][0]["content"].encode()) != record[f"{key}_sha256"]
                       for key in ("chosen", "rejected"))):
            raise ValueError("training row does not match reviewed prompt/response hashes")
        if row_index >= len(sft[split]) or sft[split][row_index] != {"messages": row["prompt"] + row["chosen"]}:
            raise ValueError("DPO and chosen-SFT views disagree")
        if model_variant == selected:
            chosen_rows[split].append(row)
            selected_records.append({key: record[key] for key in (
                "task", "pair_id", "model_variant", "split", "row", "initial_condition_id",
                "prompt_sha256", "chosen_sha256", "rejected_sha256", "preference_provenance")})
    expected = {(split, index) for split in rows for index in range(len(rows[split]))}
    if indexes != expected or any(len(sft[split]) != len(rows[split]) for split in rows):
        raise ValueError("sidecar/SFT coverage must match every DPO export row")
    if receipt.get("rows") != {split: len(values) for split, values in rows.items()}:
        raise ValueError("declared split counts disagree with exports")
    if variants != set(receipt.get("variants", [])):
        raise ValueError("declared variants disagree with sidecar")
    if not all(chosen_rows.values()):
        raise ValueError("selected variant requires nonempty reviewed train and dev data")
    if config.profile == "cuda_bnb_nf4_dpo_20261120":
        from telemetry_reasoning.models.prompts import restore_prompt
        from telemetry_reasoning.models.constrained_bytes import validate_completion_text
        serialization = receipt.get("effective_configuration", {}).get("prompt_serialization")
        for split, records in chosen_rows.items():
            for index, row in enumerate(records):
                prompt = restore_prompt(row["prompt"], selected, serialization=serialization)
                if config.output_protocol == "observed_json_v2":
                    for alternative in ("chosen", "rejected"):
                        try:
                            metadata = validate_completion_text(prompt, row[alternative][0]["content"],
                                                                max_new_tokens=config.max_length)
                            if metadata.get("complete") is not True:
                                raise ValueError("incomplete response")
                        except ValueError as exc:
                            raise ValueError(f"{split}/{index}/{alternative}: reviewed response cannot be emitted by declared output protocol: {exc}") from exc
    inputs = {path.relative_to(data_dir).as_posix(): _hash(path.read_bytes())
              for path in data_dir.rglob("*") if path.is_file()}
    report = {
        "schema_version": 1, "status": "inputs_validated_gpu_execution_pending",
        "model_variant": selected, "model_id": config.model_id, "revision": config.revision,
        "training_config": config.model_dump(mode="json"), "config_sha256": _hash(config_path.read_bytes()),
        "input_sha256": dict(sorted(inputs.items())), "selected_records": selected_records,
        "rows": {split: len(values) for split, values in chosen_rows.items()},
        "training_acceptance": receipt["training_acceptance"],
        "dataset_release_status": receipt["dataset_release_status"],
        "dataset_certification": receipt["dataset_certification"],
        "dataset_source_inventory_sha256": receipt["dataset_source_inventory_sha256"],
        "original_inputs_checked": check_original_inputs,
        "checks_pending": ["pinned training environment", "CUDA/BF16 and available memory",
                           "exact tokenizer context budgets", "optimizer execution", "adapter evaluation"],
        "implementation_sha256": {path.name: _hash(path.read_bytes()) for path in (
            Path(__file__), Path(__file__).with_name("training_data.py"),
            Path(__file__).with_name("prompts.py"), Path(__file__).with_name("llm.py"),
            *((Path(__file__).with_name("qlora_dpo.py"), Path(__file__).with_name("adapters.py"),
               Path(__file__).with_name("training_qualification.py"), Path(__file__).with_name("prompt_serialization.py"),
               Path(__file__).with_name("constrained_bytes.py"))
              if config.profile == "cuda_bnb_nf4_dpo_20261120" else ())
        )},
    }
    if tokenizer_dir is not None:
        # Optional CPU work only: an exact local tokenizer is useful once real
        # annotations exist. The default check never imports this optional stack.
        from telemetry_reasoning.experiments import load_cpu_tokenizer

        tokenizer, lock = load_cpu_tokenizer(tokenizer_dir)
        if (lock["model_id"], lock["revision"]) != (config.model_id, config.revision):
            raise ValueError("CPU tokenizer identity differs from training model")
        if config.profile in ("cuda_bf16_dpo_20261120", "cuda_bnb_nf4_dpo_20261120"):
            from telemetry_reasoning.models.training_qualification import audit_complete_sequences
            _, lengths = audit_complete_sequences(chosen_rows, tokenizer, config.max_length)
        else:
            _, _, lengths = _render_rows(chosen_rows, tokenizer, config)
        report["tokenizer_preflight"] = {"lock": lock, "token_lengths": lengths,
                                          "weights_loaded": False, "device_initialized": False}
        report["checks_pending"].remove("exact tokenizer context budgets")
    return report, chosen_rows


def _minimum_vram_gib(max_length: int) -> int:
    # Refusal floors for BF16 8B + LoRA, batch1, chosen/rejected concatenation,
    # SDPA and gradient checkpointing. Admission never guarantees an OOM-free run.
    return 32 if max_length <= 8192 else 48 if max_length <= 16384 else 64 if max_length <= 32768 else 80


def _gpu_runtime(config: TrainingConfig) -> tuple[Any, dict]:
    if config.profile != 'legacy_cuda_bf16_dpo_v1':
        raise ValueError('the practical profile requires scripts/qualify_training.py and a matching measured GPU qualification')
    host = _host_resources()
    if (type(host.host_memory_bytes) is not int or host.host_memory_bytes < 64 * GIB
            or type(host.available_host_memory_bytes) is not int or host.available_host_memory_bytes < 48 * GIB):
        raise ValueError("training requires verified 64 GiB host RAM and 48 GiB currently available before importing runtimes")
    versions = {}
    for name, pinned in RUNTIME_PINS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise ValueError(f"install the dedicated training profile; missing {name}=={pinned}") from exc
        if actual.split("+", 1)[0] != pinned:
            raise ValueError(f"training profile requires {name}=={pinned}; found {actual}")
        versions[name] = actual
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("training requires a CUDA GPU supporting BF16; CPU/MPS fallback is disabled")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("this training profile supports one CUDA process only")
    device = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(device)
    floor = _minimum_vram_gib(config.max_length) * GIB
    if free < floor or total < floor:
        raise ValueError(f"this {config.max_length}-token training profile requires at least {floor // GIB} GiB free/total VRAM")
    return torch, {"host_total_bytes": host.host_memory_bytes,
                   "host_available_bytes": host.available_host_memory_bytes,
                   "cuda_device": device, "cuda_name": torch.cuda.get_device_name(device),
                   "vram_free_bytes": free, "vram_total_bytes": total,
                   "minimum_vram_bytes": floor, "package_versions": versions,
                   "python": platform.python_version(), "platform": platform.platform(),
                   "admission_note": "Minimum resource floors do not guarantee that training fits."}


def _qlora_gpu_runtime(config: TrainingConfig) -> tuple[Any, dict, dict]:
    from telemetry_reasoning.models import training_qualification as qual
    host = _host_resources()
    if (type(host.host_memory_bytes) is not int or host.host_memory_bytes < 32 * GIB
            or type(host.available_host_memory_bytes) is not int or host.available_host_memory_bytes < 24 * GIB):
        raise ValueError("QLoRA training requires verified 32 GiB host RAM and 24 GiB currently available before importing runtimes")
    torch, qual_runtime = qual._runtime(profile="cuda_bnb_nf4_dpo_20261120")
    device = qual_runtime["cuda_device"]
    free, total = torch.cuda.mem_get_info(device)
    floor = 24 * GIB
    if free < floor or total < floor:
        raise ValueError(f"QLoRA {config.max_length}-token training requires at least {floor // GIB} GiB free/total VRAM")
    runtime = {
        **qual_runtime,
        "host_total_bytes": host.host_memory_bytes,
        "host_available_bytes": host.available_host_memory_bytes,
        "vram_free_bytes": free,
        "vram_total_bytes": total,
        "minimum_vram_bytes": floor,
        "admission_note": "Admission requires a matching completed scripts/qualify_training.py receipt.",
    }
    return torch, qual_runtime, runtime


def _render_rows(rows: dict[str, list[dict]], tokenizer: Any, config: TrainingConfig):
    """Render once and count the exact pinned TRL separate-tokenization policy."""
    rendered, expected_ids, lengths = {}, {}, []
    if tokenizer.eos_token_id is None:
        raise ValueError("training tokenizer must define EOS")
    for split, records in rows.items():
        rendered[split], expected_ids[split] = [], []
        for index, record in enumerate(records):
            prompt = tokenizer.apply_chat_template(record["prompt"], tokenize=False, add_generation_prompt=True)
            values = {"prompt": prompt}
            for key in ("chosen", "rejected"):
                full = tokenizer.apply_chat_template(record["prompt"] + record[key], tokenize=False,
                                                      add_generation_prompt=False)
                if not full.startswith(prompt):
                    raise ValueError("chat-template prompt is not an exact prefix of the complete conversation")
                values[key] = full[len(prompt):]
            ids = {f"{key}_input_ids": tokenizer(value, add_special_tokens=False)["input_ids"]
                   for key, value in values.items()}
            # TRL0.15.2 tokenize_row always appends EOS to completions, including
            # when the rendered chat template already ended in EOS/EOT.
            for key in ("chosen", "rejected"):
                ids[f"{key}_input_ids"].append(tokenizer.eos_token_id)
            prompt_length = len(ids["prompt_input_ids"])
            maximum = prompt_length + max(len(ids["chosen_input_ids"]), len(ids["rejected_input_ids"]))
            if maximum > config.max_length:
                raise ValueError(f"{split} row {index} requires {maximum} tokens, above max_length={config.max_length}; no truncation is allowed")
            lengths.append({"split": split, "row": index, "prompt_tokens": prompt_length,
                            "chosen_tokens": len(ids["chosen_input_ids"]),
                            "rejected_tokens": len(ids["rejected_input_ids"]), "maximum_total_tokens": maximum})
            rendered[split].append(values)
            expected_ids[split].append(ids)
    return rendered, expected_ids, lengths


def _write_report(path: Path, report: dict):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _verify_cached_tokenizer(config: TrainingConfig, tokenizer: Any) -> dict[str, Any]:
    from telemetry_reasoning.eval.review import digest, loads
    lock_path = Path(__file__).resolve().parents[3] / "configs/tokenizer-llama31.json"
    lock = loads(lock_path.read_bytes())
    if (lock.get("model_id"), lock.get("revision")) != (config.model_id, config.revision):
        raise ValueError("pinned tokenizer lock differs from training model")
    cached_file = importlib.import_module("transformers.utils.hub").cached_file
    for name, expected in lock["files"].items():
        path = Path(cached_file(config.model_id, name, revision=config.revision, local_files_only=True))
        raw = path.read_bytes()
        if len(raw) != expected["size_bytes"] or _hash(raw) != expected["sha256"]:
            raise ValueError(f"cached tokenizer file changed or missing: {name}")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("pinned tokenizer must provide its instruction chat template")
    return {
        "lock": lock,
        "tokenizer_inventory_sha256": digest(lock["files"]),
        "chat_template_sha256": _hash(tokenizer.chat_template.encode("utf-8")),
    }


def _run_qlora_training(
    data_dir: Path, config_path: Path, variant: str, output_dir: Path,
    *, check_original_inputs: bool = False, qualification_path: Path | None = None,
    prompt_dir: Path | None = None, adapter_id: str | None = None,
    llm_config_path: Path | None = None, tokenizer_dir: Path | None = None,
) -> dict:
    import gc
    from telemetry_reasoning.models import adapters as adapter_mod
    from telemetry_reasoning.models import prompts as prompts_mod
    from telemetry_reasoning.models import qlora_dpo
    from telemetry_reasoning.models import training_qualification as qual

    report, rows = check_training(data_dir, config_path, variant, output_dir,
                                 check_original_inputs=check_original_inputs)
    config = load_training_config(config_path)
    if qualification_path is None:
        raise ValueError("cuda_bnb_nf4_dpo_20261120 requires a verified --qualification receipt from scripts/qualify_training.py")
    if llm_config_path is not None:
        from telemetry_reasoning.models.llm import load_llm_config
        inference_config = load_llm_config(llm_config_path)
        exported = json.loads((Path(data_dir) / "training_manifest.json").read_text())
        if ((inference_config.model_id, inference_config.revision, inference_config.dtype,
             inference_config.quantization, inference_config.decoding_constraint, inference_config.response_policy)
                != (config.model_id, config.revision, config.dtype, config.quantization, config.output_protocol, config.response_policy)
                or inference_config.prompt_serialization != exported["effective_configuration"]["prompt_serialization"]
                or config.max_length > inference_config.context_window_tokens):
            raise ValueError("training and declared adapter inference configurations differ")
        if prompt_dir is None:
            prompt_dir = inference_config.prompt_dir
    if prompt_dir is not None:
        from telemetry_reasoning.models.prompts import restore_prompt
        serialization = json.loads((Path(data_dir) / "training_manifest.json").read_text())["effective_configuration"]["prompt_serialization"]
        for records in rows.values():
            for row in records:
                restore_prompt(row["prompt"], variant, serialization=serialization, template_dir=prompt_dir)
    torch, qual_runtime, runtime = _qlora_gpu_runtime(config)
    qual_report = qual.verify_qualification(
        qualification_path, config_path=config_path, data_dir=data_dir,
        variant=variant, runtime=qual_runtime,
    )
    transformers = importlib.import_module("transformers")
    peft = importlib.import_module("peft")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, local_files_only=True, trust_remote_code=False)
    tok_info = _verify_cached_tokenizer(config, tokenizer)
    if tokenizer_dir is not None:
        from telemetry_reasoning.experiments import load_cpu_tokenizer
        _, transferred_lock = load_cpu_tokenizer(tokenizer_dir)
        if transferred_lock != tok_info["lock"]:
            raise ValueError("transferred tokenizer lock differs from the verified cached training tokenizer")
    tokenizer.pad_token = tokenizer.eos_token
    sequences, lengths = qual.audit_complete_sequences(rows, tokenizer, config.max_length)

    data_manifest = json.loads((Path(data_dir) / "training_manifest.json").read_text(encoding="utf-8"))
    prompt_serialization = data_manifest.get("effective_configuration", {}).get("prompt_serialization")
    template_dir = Path(prompt_dir) if prompt_dir is not None else prompts_mod.DEFAULT_TEMPLATE_DIR
    template_bytes = (template_dir / prompts_mod.TEMPLATE_FILENAMES[ModelVariant(variant)]).read_bytes()
    compat = adapter_mod.AdapterCompatibility(
        base_model_id=config.model_id,
        base_revision=config.revision,
        trained_variant=variant,
        prompt_serialization=prompt_serialization,
        output_protocol=config.output_protocol,
        response_policy=config.response_policy,
        tokenizer_id=tok_info["lock"]["model_id"],
        tokenizer_revision=tok_info["lock"]["revision"],
        tokenizer_inventory_sha256=tok_info["tokenizer_inventory_sha256"],
        chat_template_sha256=tok_info["chat_template_sha256"],
        prompt_template_sha256=_hash(template_bytes),
        dtype=config.dtype,
        quantization=config.quantization,
    )
    resolved_adapter_id = adapter_id or f"{variant}-qlora-{config.profile}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    report.update(
        adapter_contract_version=1,
        status="running",
        runtime=runtime,
        token_lengths=lengths,
        started_at=datetime.now(timezone.utc).isoformat(),
        tokenizer_lock=tok_info["lock"],
        tokenizer_chat_template_sha256=tok_info["chat_template_sha256"],
        adapter_compatibility=compat.model_dump(mode="json"),
        qualification_path=str(Path(qualification_path).resolve()),
        qualification_sha256=_hash(Path(qualification_path).read_bytes()),
        qualification_profile=qual_report["profile_id"],
        reference_policy="frozen_base_with_adapter_disabled",
        quantization=config.quantization,
        completion_only_lm_head=True,
        ref_logps_precomputed=True,
        truncation_policy="complete_conversations_no_truncation_no_filtering",
        optimizer_acceptance="pending",
        adapter_quality="not_evaluated",
        parameter_update_verified=False,
        save_reload_verified=False,
    )
    receipt_path = output_dir / "training_run_manifest.json"
    _write_report(receipt_path, report)

    def load_nf4_base():
        base = transformers.AutoModelForCausalLM.from_pretrained(
            config.model_id,
            revision=config.revision,
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": runtime["cuda_device"]},
            quantization_config=transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
        if getattr(base, "is_loaded_in_4bit", False) is not True:
            raise ValueError("QLoRA base model did not load in 4-bit NF4")
        from telemetry_reasoning.models.device_placement import validate_single_cuda_placement
        validate_single_cuda_placement(base, runtime["cuda_device"], context="QLoRA base model")
        base.config.use_cache = False
        return base

    try:
        (output_dir / "training_config.yaml").write_bytes(Path(config_path).read_bytes())
        (output_dir / "training_data_manifest.json").write_bytes((Path(data_dir) / "training_manifest.json").read_bytes())
        (output_dir / "training_qualification.json").write_bytes(Path(qualification_path).read_bytes())
        if llm_config_path is not None:
            (output_dir / "llm_config.yaml").write_bytes(Path(llm_config_path).read_bytes())
        transformers.set_seed(config.seed)
        device = runtime["cuda_device"]
        autocast_ctx = lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)

        base_model = load_nf4_base()
        lora = peft.LoraConfig(
            r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.0,
            target_modules=list(config.target_modules), bias="none", task_type="CAUSAL_LM",
            revision=config.revision,
        )
        model = peft.get_peft_model(base_model, lora)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        qlora_dpo.cast_trainable_lora_dtype(model, torch.bfloat16)

        frozen_before = qual._parameter_hashes(model, torch, trainable=False)
        adapters_before = qual._parameter_hashes(model, torch, trainable=True)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

        logp_kwargs = {
            "length_normalize": config.length_normalize_dpo,
            "prefix_tokens": config.prefix_tokens,
            "prefix_weight_multiplier": config.prefix_weight_multiplier,
        }
        ref_train = qlora_dpo.precompute_reference_logps(
            model, sequences["train"], device=device, torch_mod=torch,
            autocast_ctx_factory=autocast_ctx, **logp_kwargs)
        ref_dev = qlora_dpo.precompute_reference_logps(
            model, sequences["dev"], device=device, torch_mod=torch,
            autocast_ctx_factory=autocast_ctx, **logp_kwargs)
        _write_report(output_dir / "ref_log_probs.json", {
            "schema_version": 1, "reference_policy": "frozen_base_with_adapter_disabled",
            "model_id": config.model_id, "base_revision": config.revision,
            "dtype": runtime["dtype"], "quantization": runtime["quantization"],
            "length_normalize_dpo": config.length_normalize_dpo,
            "prefix_tokens": config.prefix_tokens,
            "prefix_weight_multiplier": config.prefix_weight_multiplier,
            "tokenization_sha256": qual._digest(sequences), "tokenizer_lock": tok_info["lock"],
            "chat_template_sha256": tok_info["chat_template_sha256"],
            "input_sha256": report["input_sha256"], "train": ref_train, "dev": ref_dev,
        })

        n_train = len(sequences["train"])
        total_passes = max(1, math.ceil(config.epochs))
        target_pairs = max(1, round(config.epochs * n_train))
        order: list[int] = []
        for epoch_idx in range(total_passes):
            gen = torch.Generator().manual_seed(config.seed + epoch_idx)
            order.extend(torch.randperm(n_train, generator=gen).tolist())
        schedule = order[:target_pairs]

        optimizer_steps = 0
        train_losses: list[float] = []
        train_dpo_losses: list[float] = []
        train_nll_losses: list[float] = []
        grad_norms: list[float] = []
        step_history: list[dict[str, Any]] = []
        accum = config.gradient_accumulation_steps
        total_optimizer_steps = math.ceil(len(schedule) / accum)
        final_lr = config.learning_rate
        torch.cuda.reset_peak_memory_stats()
        for start in range(0, len(schedule), accum):
            window = schedule[start:start + accum]
            step_lr = qlora_dpo.scheduled_learning_rate(
                config.learning_rate,
                optimizer_steps,
                total_optimizer_steps,
                schedule=config.lr_schedule,
                warmup_steps=config.warmup_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = step_lr
            final_lr = step_lr
            optimizer.zero_grad(set_to_none=True)
            model.train()
            win_losses: list[float] = []
            win_dpo: list[float] = []
            win_nll: list[float] = []
            win_margins: list[float] = []
            for idx in window:
                ref_c, ref_r = ref_train[idx]
                step_stats = qlora_dpo.decoupled_dpo_backward_step(
                    model, sequences["train"][idx],
                    ref_chosen_logp=ref_c, ref_rejected_logp=ref_r,
                    beta=config.beta, accum_divisor=len(window),
                    device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
                    sft_loss_weight=config.sft_loss_weight,
                    **logp_kwargs,
                )
                train_losses.append(step_stats["loss"])
                win_losses.append(step_stats["loss"])
                dpo_l = step_stats.get("dpo_loss", step_stats["loss"])
                nll_l = step_stats.get("nll_loss", 0.0)
                train_dpo_losses.append(dpo_l)
                train_nll_losses.append(nll_l)
                win_dpo.append(dpo_l)
                win_nll.append(nll_l)
                win_margins.append(step_stats["margin"])
            grads = [p.grad for p in parameters if p.grad is not None]
            if not grads or any(not torch.isfinite(g).all() for g in grads):
                raise ValueError("missing/nonfinite gradients during QLoRA training")
            norm = sum(float(g.detach().float().norm().cpu()) ** 2 for g in grads) ** 0.5
            if norm <= 0 or not math.isfinite(norm):
                raise ValueError("zero or nonfinite optimizer gradient norm")
            grad_norms.append(norm)
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer_steps += 1
            step_history.append({
                "step": optimizer_steps,
                "lr": step_lr,
                "loss": sum(win_losses) / len(win_losses),
                "dpo_loss": sum(win_dpo) / len(win_dpo),
                "nll_loss": sum(win_nll) / len(win_nll),
                "margin": sum(win_margins) / len(win_margins),
                "grad_norm": norm,
            })

        if optimizer_steps < 1:
            raise ValueError("QLoRA training performed zero optimizer steps")
        if frozen_before != qual._parameter_hashes(model, torch, trainable=False):
            raise ValueError("QLoRA optimization altered frozen base parameters")
        adapters_after = qual._parameter_hashes(model, torch, trainable=True)
        changed = [name for name in adapters_before if adapters_before[name] != adapters_after[name]]
        if not changed or not optimizer.state:
            raise ValueError("QLoRA optimization made no trainable parameter update")
        if any(not torch.isfinite(value).all() for state in optimizer.state.values()
               for value in state.values() if torch.is_tensor(value)):
            raise ValueError("QLoRA optimization produced nonfinite optimizer state")
        reference_checks = []
        for index in qual._probe_shapes(sequences):
            actual = qlora_dpo.precompute_reference_logps(
                model, [sequences["train"][index]], device=device, torch_mod=torch,
                autocast_ctx_factory=autocast_ctx, **logp_kwargs)[0]
            if any(abs(a - b) > .02 for a, b in zip(actual, ref_train[index], strict=True)):
                raise ValueError("frozen reference changed during training")
            reference_checks.append({"row": index, "before": ref_train[index], "after": actual, "atol": .02})

        dev_metrics = qlora_dpo.evaluate_dpo_split(
            model, sequences["dev"], ref_dev, beta=config.beta,
            device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
            sft_loss_weight=config.sft_loss_weight, **logp_kwargs,
        )
        metrics = {
            "train_loss": sum(train_losses) / len(train_losses),
            "train_dpo_loss": sum(train_dpo_losses) / len(train_dpo_losses),
            "train_nll_loss": sum(train_nll_losses) / len(train_nll_losses),
            "optimizer_steps": optimizer_steps,
            "train_pairs_seen": len(schedule),
            "mean_grad_norm": sum(grad_norms) / len(grad_norms),
            "final_lr": final_lr,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            **dev_metrics,
        }
        if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in metrics.values()):
            raise ValueError("training produced nonfinite metrics")

        prompt_tensor = torch.tensor([sequences["dev"][0]["prompt_ids"]], device=device)
        model.eval()
        with torch.no_grad(), autocast_ctx():
            expected_logits = model(input_ids=prompt_tensor, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()

        adapter_dir = output_dir / "adapter"
        model.save_pretrained(str(adapter_dir), safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(str(output_dir / "tokenizer"))

        del model, base_model, optimizer, parameters, grads, prompt_tensor
        gc.collect()
        torch.cuda.empty_cache()

        restored = peft.PeftModel.from_pretrained(
            load_nf4_base(), str(adapter_dir), is_trainable=False,
            local_files_only=True, autocast_adapter_dtype=False, low_cpu_mem_usage=False,
        )
        restored.eval()
        prompt_tensor = torch.tensor([sequences["dev"][0]["prompt_ids"]], device=device)
        with torch.no_grad(), autocast_ctx():
            actual_logits = restored(input_ids=prompt_tensor, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
        if not torch.isfinite(actual_logits).all() or not torch.allclose(expected_logits, actual_logits, atol=0.02, rtol=0):
            raise ValueError("saved/reloaded adapter inference differs from pre-save logits")
        restored_values = dict(restored.named_parameters())
        for name, expected_hex in adapters_after.items():
            if name not in restored_values:
                raise ValueError(f"reloaded adapter is missing tensor: {name}")
            raw_bytes = restored_values[name].detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()
            if hashlib.sha256(raw_bytes).hexdigest() != expected_hex:
                raise ValueError(f"reloaded adapter tensor bytes changed: {name}")
        del restored, prompt_tensor
        gc.collect()
        torch.cuda.empty_cache()

        if (_hash(Path(config_path).read_bytes()) != report["config_sha256"]
                or any(_hash((Path(data_dir) / name).read_bytes()) != fp for name, fp in report["input_sha256"].items())
                or any(_hash(Path(__file__).with_name(name).read_bytes()) != fp for name, fp in report["implementation_sha256"].items())):
            raise ValueError("training inputs, configuration, or implementation changed during optimization")

        weight_files = sorted(adapter_dir.glob("adapter_model*.safetensors"))
        if not (adapter_dir / "adapter_config.json").is_file() or not weight_files:
            raise ValueError("training runtime did not save a PEFT safetensors adapter")
        saved_adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
        if (not isinstance(saved_adapter_cfg, dict)
                or saved_adapter_cfg.get("peft_type") != "LORA"
                or saved_adapter_cfg.get("task_type") != "CAUSAL_LM"
                or saved_adapter_cfg.get("base_model_name_or_path") != config.model_id
                or saved_adapter_cfg.get("revision") != config.revision
                or saved_adapter_cfg.get("inference_mode") is not True):
            raise ValueError("adapter config must be a plain inference LoRA for the exact pinned base")

        artifacts = {
            path.relative_to(output_dir).as_posix(): {"sha256": _hash(path.read_bytes()), "size_bytes": path.stat().st_size}
            for path in [output_dir / "training_config.yaml", output_dir / "training_data_manifest.json",
                         output_dir / "training_qualification.json",
                         output_dir / "ref_log_probs.json",
                         *((output_dir / "llm_config.yaml",) if llm_config_path is not None else ()),
                         *(p for d in (adapter_dir, output_dir / "tokenizer") for p in sorted(d.rglob("*")))]
            if path.is_file()
        }
        report.update(
            status="completed",
            optimizer_acceptance="executed_on_reviewed_data",
            parameter_update_verified=True,
            save_reload_verified=True,
            optimizer_steps=optimizer_steps,
            changed_trainable_parameters=changed,
            frozen_reference_checks=reference_checks,
            training_data_manifest_sha256=artifacts["training_data_manifest.json"]["sha256"],
            metrics=metrics,
            step_history=step_history,
            inputs_unchanged=True,
            artifacts=artifacts,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        _write_report(receipt_path, report)

        tensor_specs = {}
        for wf in weight_files:
            rel_wf = wf.relative_to(output_dir).as_posix()
            for tname, tmeta in adapter_mod.safetensors_inventory(wf).items():
                tensor_specs[tname] = {"file": rel_wf, "shape": tmeta["shape"], "dtype": tmeta["dtype"]}
        spec_files = {**artifacts, "training_run_manifest.json": {"sha256": _hash(receipt_path.read_bytes()), "size_bytes": receipt_path.stat().st_size}}
        spec = adapter_mod.AdapterSpec(
            schema_version=1,
            adapter_id=resolved_adapter_id,
            peft_version=runtime["package_versions"]["peft"],
            bitsandbytes_version=runtime["package_versions"]["bitsandbytes"],
            adapter_dir="adapter",
            training_run_manifest="training_run_manifest.json",
            training_data_manifest="training_data_manifest.json",
            files=spec_files,
            tensor_specs=tensor_specs,
            **compat.model_dump(mode="json"),
        )
        spec_path = output_dir / "adapter_spec.json"
        _write_report(spec_path, spec.model_dump(mode="json"))
        adapter_mod.verify_adapter(spec_path, expected=compat)
        return report
    except Exception as exc:
        spec_path = output_dir / "adapter_spec.json"
        if spec_path.is_file():
            spec_path.unlink()
        report.update(
            status="failed",
            optimizer_acceptance="not_accepted",
            failure={"type": type(exc).__name__, "message": str(exc)},
            completed_at=datetime.now(timezone.utc).isoformat(),
        )
        _write_report(receipt_path, report)
        raise


def run_training(data_dir: Path, config_path: Path, variant: str, output_dir: Path,
                 *, check_original_inputs: bool = False, qualification_path: Path | None = None,
                 prompt_dir: Path | None = None, adapter_id: str | None = None,
                 llm_config_path: Path | None = None, tokenizer_dir: Path | None = None) -> dict:
    """Launch one reviewed variant on CUDA; retain success or failure receipts."""
    config = load_training_config(config_path)
    if config.profile == "cuda_bnb_nf4_dpo_20261120":
        return _run_qlora_training(
            data_dir, config_path, variant, output_dir,
            check_original_inputs=check_original_inputs,
            qualification_path=qualification_path,
            prompt_dir=prompt_dir,
            adapter_id=adapter_id,
            llm_config_path=llm_config_path, tokenizer_dir=tokenizer_dir,
        )
    report, rows = check_training(data_dir, config_path, variant, output_dir,
                                 check_original_inputs=check_original_inputs)
    torch, runtime = _gpu_runtime(config)  # Before tokenizer or weight loading.
    transformers = importlib.import_module("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.model_id, revision=config.revision, local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template:
        raise ValueError("pinned tokenizer must provide its instruction chat template")
    tokenizer.pad_token = tokenizer.eos_token
    rendered, expected_ids, lengths = _render_rows(rows, tokenizer, config)
    output_dir = Path(output_dir)
    # Keep setup/context refusal completely free of partial training outputs.
    output_dir.mkdir(parents=True, exist_ok=False)
    report.update(status="running", runtime=runtime, token_lengths=lengths,
                  started_at=datetime.now(timezone.utc).isoformat(),
                  tokenizer_chat_template_sha256=_hash(tokenizer.chat_template.encode()),
                  reference_policy="frozen_base_with_adapter_disabled_v1",
                  truncation_policy="reject_oversize_before_weight_load",
                  optimizer_acceptance="pending", adapter_quality="not_evaluated")
    receipt_path = output_dir / "training_run_manifest.json"
    _write_report(receipt_path, report)
    try:
        (output_dir / "training_config.yaml").write_bytes(Path(config_path).read_bytes())
        (output_dir / "training_data_manifest.json").write_bytes((Path(data_dir) / "training_manifest.json").read_bytes())
        datasets = importlib.import_module("datasets")
        peft = importlib.import_module("peft")
        trl = importlib.import_module("trl")
        transformers.set_seed(config.seed)
        model = transformers.AutoModelForCausalLM.from_pretrained(
            config.model_id, revision=config.revision, local_files_only=True,
            trust_remote_code=False, use_safetensors=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", device_map={"": runtime["cuda_device"]})
        model.config.use_cache = False
        lora = peft.LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha,
                               lora_dropout=config.lora_dropout, target_modules=list(config.target_modules),
                               bias="none", task_type="CAUSAL_LM", revision=config.revision)
        arguments = trl.DPOConfig(
            output_dir=str(output_dir / "checkpoints"), beta=config.beta, loss_type="sigmoid",
            max_length=config.max_length, max_prompt_length=None, max_completion_length=None,
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate, num_train_epochs=config.epochs,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            bf16=True, fp16=False, optim="adamw_torch", seed=config.seed, data_seed=config.seed,
            eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
            logging_steps=1, report_to=[], push_to_hub=False, remove_unused_columns=True,
            dataloader_num_workers=0, dataset_num_proc=1, generate_during_eval=False,
        )
        trainer = trl.DPOTrainer(
            model=model, ref_model=None, peft_config=lora, args=arguments, processing_class=tokenizer,
            train_dataset=datasets.Dataset.from_list(rendered["train"]),
            eval_dataset=datasets.Dataset.from_list(rendered["dev"]))
        # Assert that the actual SDK preprocessing preserves every preflighted
        # token; a version/configuration change must not introduce truncation.
        for split, dataset in (("train", trainer.train_dataset), ("dev", trainer.eval_dataset)):
            if len(dataset) != len(expected_ids[split]):
                raise ValueError("training runtime changed dataset row coverage")
            for actual, expected in zip(dataset, expected_ids[split], strict=True):
                if any(actual[key] != ids for key, ids in expected.items()):
                    raise ValueError("training runtime tokenization differs from the exact context preflight")
        result = trainer.train()
        metrics = {**result.metrics, **trainer.evaluate()}
        if any(isinstance(value, (int, float)) and not math.isfinite(value) for value in metrics.values()):
            raise ValueError("training produced nonfinite metrics")
        adapter = output_dir / "adapter"
        trainer.save_model(str(adapter))
        tokenizer.save_pretrained(str(output_dir / "tokenizer"))
        trainer.save_state()
        # Verify original export/config/source bytes after the entire run.
        if (_hash(Path(config_path).read_bytes()) != report["config_sha256"]
                or any(_hash((Path(data_dir) / name).read_bytes()) != fingerprint
                       for name, fingerprint in report["input_sha256"].items())
                or any(_hash(Path(__file__).with_name(name).read_bytes()) != fingerprint
                       for name, fingerprint in report["implementation_sha256"].items())):
            raise ValueError("training inputs, configuration or implementation changed during optimization")
        if not (adapter / "adapter_config.json").is_file() or not any(adapter.glob("adapter_model*.safetensors")):
            raise ValueError("training runtime did not save a PEFT adapter")
        report.update(status="completed", optimizer_acceptance="executed_on_reviewed_data",
                      metrics=metrics, inputs_unchanged=True,
                      completed_at=datetime.now(timezone.utc).isoformat())
        report["artifacts"] = {
            path.relative_to(output_dir).as_posix(): {"sha256": _hash(path.read_bytes()), "size_bytes": path.stat().st_size}
            for path in [output_dir / "training_config.yaml", output_dir / "training_data_manifest.json",
                         *(path for directory in (adapter, output_dir / "tokenizer")
                           for path in sorted(directory.rglob("*")))]
            if path.is_file()}
        _write_report(receipt_path, report)
        return report
    except Exception as exc:
        report.update(status="failed", optimizer_acceptance="not_accepted",
                      failure={"type": type(exc).__name__, "message": str(exc)},
                      completed_at=datetime.now(timezone.utc).isoformat())
        _write_report(receipt_path, report)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/training-gpu.yaml"))
    parser.add_argument("--variant", choices=[variant.value for variant in ModelVariant], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="default: CPU input checks, no runtime imports")
    action.add_argument("--run", action="store_true", help="opt in to CUDA optimization")
    parser.add_argument("--check-original-inputs", action="store_true", help="also verify original local sources; omit after transfer")
    parser.add_argument("--tokenizer-dir", type=Path,
                        help="exact byte-locked tokenizer for CPU checks or QLoRA cache verification")
    parser.add_argument("--llm-config", type=Path, help="bind QLoRA adapter compatibility to the declared inference profile")
    parser.add_argument("--qualification", type=Path,
                        help="completed training_qualification.json required for cuda_bnb_nf4_dpo_20261120")
    parser.add_argument("--prompt-dir", type=Path, help="optional custom prompt templates matching inference")
    parser.add_argument("--adapter-id", help="optional explicit adapter identifier")
    args = parser.parse_args(argv)
    try:
        if args.run:
            if args.tokenizer_dir is not None and load_training_config(args.config).profile != "cuda_bnb_nf4_dpo_20261120":
                raise ValueError("--tokenizer-dir is a CPU --check option; --run preflights its pinned tokenizer independently")
            report = run_training(
                args.data_dir, args.config, args.variant, args.output_dir,
                check_original_inputs=args.check_original_inputs,
                qualification_path=args.qualification,
                llm_config_path=args.llm_config, tokenizer_dir=args.tokenizer_dir,
                prompt_dir=args.prompt_dir,
                adapter_id=args.adapter_id,
            )
        else:
            report, _ = check_training(args.data_dir, args.config, args.variant, args.output_dir,
                                       check_original_inputs=args.check_original_inputs,
                                       tokenizer_dir=args.tokenizer_dir)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, yaml.YAMLError) as exc:
        print(f"training error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
