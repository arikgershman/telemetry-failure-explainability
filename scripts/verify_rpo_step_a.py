#!/usr/bin/env python
"""Verify a returned Step-A RPO diagnostic job (R13) on CPU and compute a 4-way dev comparison.

Independently verifies:
  1. Immutable R13 payload (SHA256SUMS, source, reviewed-data, tokenizer lock, 24 dev BTs)
  2. Return archive + SHA-256 sidecar byte-for-byte
  3. Runner/stage receipts (hard_limit_seconds=14400, 7 exact stages, kernel probe, pinned runtime/allocator)
  4. Completed CUDA qualification receipt (verified via subprocess using frozen job/source/src)
  5. Completed Step-A RPO training receipt (32 train + 8 dev, exact optimizer steps, finite dev RPO/NLL/delta
     metrics, saved config/data/qualification bytes, and strict verify_adapter on results/training/adapter_spec.json)
  6. All 4 R13 dev inference arms (dev-control + dev-after x 2 tasks) with raw completion re-parsing
  7. Optional 3-way or 4-way comparison against verified R11 (Round-1 R09) and/or R12 (Round-2 Pure-DPO):
     - Pre-DPO Base (verified zero-drift against R11/R12 dev-control)
     - Round-1 DPO (R09, 8 train)
     - Round-2 Pure-DPO (R12, 32 train)
     - Step-A RPO (R13, 32 train: length-normalized DPO + NLL anchor + 21-tok x8 header weighting + cosine LR)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any

if __name__ == "__main__":
    sys.dont_write_bytecode = True

from telemetry_reasoning.eval.contracts import index_predictions, parse_prediction_lines
from telemetry_reasoning.eval.metrics import EvalConfig, evaluate, truth_from_rows
from telemetry_reasoning.eval.review import check_sources, fingerprint, loads, read_jsonl
from telemetry_reasoning.models import training_qualification as qualification
from telemetry_reasoning.models.adapters import AdapterSpec, verify_adapter
from telemetry_reasoning.models.llm import LLMConfig, parse_response, response_normalization
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.models.revalidation import _inventory as _arm_inventory
from telemetry_reasoning.models.training import load_training_config
from telemetry_reasoning.models.training_data import _bt_path
from telemetry_reasoning.schemas import PairedBehaviorTree


ROOT = Path(__file__).resolve().parents[1]
TASKS = ("pick_up_object", "transport_object")
TRAIN_CONFIG = "source/configs/training-rpo-step-a-49k-v1.yaml"
METRICS = ("failure_mode_accuracy", "failed_subtask_accuracy", "joint_accuracy", "coverage",
           "abstain_rate", "error_rate")
ALLOCATOR_ENV = {
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF": None,
    "PYTORCH_NO_CUDA_MEMORY_CACHING": None,
}
HARD_LIMIT_SECONDS = 14400


def _json(path: Path) -> dict[str, Any]:
    fingerprint(path)
    value = loads(Path(path).read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if (not isinstance(name, str) or not name or path.is_absolute() or ".." in path.parts
            or "\\" in name or path.as_posix() != name or any(ord(c) < 32 for c in name)):
        raise ValueError("unsafe returned artifact path")
    return path


def _inventory(root: Path) -> dict[str, dict[str, Any]]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("returned results must be a regular directory")
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or (not path.is_file() and not path.is_dir()):
            raise ValueError("returned results contain a symlink or special file")
        if path.is_file():
            found[path.relative_to(root).as_posix()] = fingerprint(path)
    return found


def _script(name: str, root: Path = ROOT) -> Any:
    path = Path(root) / "scripts" / name
    spec = importlib.util.spec_from_file_location("_r13_verify_" + Path(name).stem, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load script {path}")
    module = importlib.util.module_from_spec(spec)
    old_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = old_dont_write
    return module


def _same_file(recorded: Any, local: Path, what: str) -> None:
    current = fingerprint(local)
    if not isinstance(recorded, dict) or any(recorded.get(key) != current[key] for key in ("sha256", "size_bytes")):
        raise ValueError(what + " file hash/size mismatch")


def _hashes(root: Path) -> dict[str, str]:
    return {name: source["sha256"] for name, source in _inventory(root).items()}


def _model_sources(job: Path) -> dict[str, str]:
    return {path.name: fingerprint(path)["sha256"]
            for path in (job / "source/src/telemetry_reasoning/models").glob("*.py")}


def _named_hashes(value: Any) -> dict[str, str]:
    if not isinstance(value, dict) or len({PurePosixPath(name).name for name in value}) != len(value):
        raise ValueError("invalid or duplicate source module inventory")
    return {PurePosixPath(name).name: digest for name, digest in value.items()}


def verify_archive(archive_path: Path | str, results: Path | str) -> dict[str, Any]:
    archive_path, results = Path(archive_path), Path(results)
    actual = fingerprint(archive_path)
    sidecar = Path(str(archive_path) + ".sha256")
    fingerprint(sidecar)
    lines = sidecar.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1 or lines[0] != actual["sha256"] + "  " + archive_path.name:
        raise ValueError("return archive SHA-256 sidecar mismatch")
    local = _inventory(results)
    seen, files = set(), set()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            name = member.name.rstrip("/") if member.isdir() else member.name
            path = _relative(name)
            if path.parts[0] != "results" or name in seen or not (member.isfile() or member.isdir()):
                raise ValueError("unsafe, duplicate or unexpected return archive member")
            seen.add(name)
            if member.isdir():
                continue
            if len(path.parts) < 2:
                raise ValueError("invalid return archive file root")
            relative = PurePosixPath(*path.parts[1:]).as_posix()
            source = local.get(relative)
            if source is None or source["size_bytes"] != member.size:
                raise ValueError("return archive/extracted file set or size mismatch")
            handle, digest = archive.extractfile(member), hashlib.sha256()
            assert handle is not None
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            if digest.hexdigest() != source["sha256"]:
                raise ValueError("return archive and extracted bytes differ: " + relative)
            files.add(relative)
    if files != set(local):
        raise ValueError("return archive/extracted file set mismatch")
    return {"archive": actual, "sidecar": fingerprint(sidecar), "verified_files": len(files)}


def _verify_qualification_frozen(job: Path, qpath: Path, config_path: Path, data_dir: Path, runtime: dict[str, Any]) -> None:
    """Run qualification.verify_qualification against the exact frozen job/source/src."""
    code = (
        "import json, sys; from pathlib import Path; "
        "from telemetry_reasoning.models.training_qualification import verify_qualification; "
        "q, c, d, rt = sys.argv[1:5]; "
        "verify_qualification(Path(q), config_path=Path(c), data_dir=Path(d), variant='main', runtime=json.loads(rt))"
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(job / "source/src"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    completed = subprocess.run(
        [sys.executable, "-c", code, str(qpath), str(config_path), str(data_dir), json.dumps(runtime)],
        env=env,
        cwd=job / "source",
        capture_output=True,
        text=True,
        timeout=120,
    )
    if completed.returncode != 0:
        raise ValueError("frozen qualification verification failed: " + (completed.stderr or completed.stdout)[-2000:])


def _verify_completed_receipts(job: Path, results: Path) -> tuple[dict[str, Any], Any | None]:
    data, config_path = job / "inputs/reviewed-data", job / TRAIN_CONFIG
    config = load_training_config(config_path)
    expected_inputs = _hashes(data)
    rows = {split: len(read_jsonl(data / "dpo" / (split + ".jsonl"))) for split in ("train", "dev")}
    plan = _json(job / "plan.json")
    if rows != plan.get("reviewed_rows") or rows["train"] < 1 or rows["dev"] < 1:
        raise ValueError("reviewed export row counts disagree with frozen plan")

    qpath = results / "qualification/training_qualification.json"
    tpath = results / "training/training_run_manifest.json"
    q = _json(qpath) if qpath.exists() else None
    t = _json(tpath) if tpath.exists() else None
    qualified = q is not None and q.get("status") == "completed"
    trained = t is not None and t.get("status") == "completed"
    evidence: dict[str, Any] = {
        "qualification_verified": False,
        "training_verified": False,
        "train_preferences": rows["train"],
        "dev_preferences": rows["dev"],
    }
    if trained and not qualified:
        raise ValueError("completed training lacks completed CUDA qualification")

    expected_source = _model_sources(job)
    training_names = {
        "training.py", "training_data.py", "prompts.py", "llm.py", "qlora_dpo.py",
        "adapters.py", "training_qualification.py", "prompt_serialization.py", "constrained_bytes.py",
    }
    for receipt, label in ((q, "qualification"), (t, "training")):
        if receipt is None or receipt.get("status") != "completed":
            continue
        if (receipt.get("input_sha256") != expected_inputs
                or receipt.get("rows") != rows
                or receipt.get("config_sha256") != fingerprint(config_path)["sha256"]):
            raise ValueError(label + " reviewed export/config/count binding differs")
        recorded = _named_hashes(receipt.get("implementation_sha256"))
        if not recorded or any(expected_source.get(name) != value for name, value in recorded.items()):
            raise ValueError(label + " source module bytes differ from frozen job")
        if label == "qualification" and recorded != expected_source:
            raise ValueError("qualification source module inventory is incomplete")
        if label == "training" and set(recorded) != training_names:
            raise ValueError("training source module inventory is incomplete")

    if qualified:
        assert q is not None
        runtime = t["runtime"] if trained else q["runtime"]
        _verify_qualification_frozen(job, qpath, config_path, data, runtime)
        if (q["runtime"].get("allocator") != {"backend": "native", "environment": ALLOCATOR_ENV}
                or (results / "qualification/training_config.yaml").read_bytes() != config_path.read_bytes()
                or (results / "qualification/training_data_manifest.json").read_bytes()
                   != (data / "training_manifest.json").read_bytes()):
            raise ValueError("qualification allocator or retained config/data differs")
        evidence.update(
            qualification_verified=True,
            qualification=fingerprint(qpath),
            qualification_metrics=q.get("measurements", {}).get("dev_metrics"),
            qualification_peak_allocated_bytes=q.get("measurements", {}).get("cuda_peak_allocated_bytes"),
            qualification_peak_reserved_bytes=q.get("measurements", {}).get("cuda_peak_reserved_bytes"),
        )

    verified_adapter = None
    if trained:
        assert t is not None
        target = tpath.parent
        spec_path = target / "adapter_spec.json"
        spec = AdapterSpec.model_validate(_json(spec_path))
        verified_adapter = verify_adapter(spec_path, expected=spec.compatibility())
        expected_pairs_seen = round(config.epochs * rows["train"])
        expected_steps = math.ceil(expected_pairs_seen / config.gradient_accumulation_steps)
        if (t.get("optimizer_steps") != expected_steps
                or t.get("metrics", {}).get("train_pairs_seen") != expected_pairs_seen
                or t.get("training_config") != config.model_dump(mode="json")
                or (target / "training_config.yaml").read_bytes() != config_path.read_bytes()
                or (target / "training_data_manifest.json").read_bytes()
                   != (data / "training_manifest.json").read_bytes()
                or (target / "training_qualification.json").read_bytes() != qpath.read_bytes()
                or t.get("qualification_sha256") != fingerprint(qpath)["sha256"]
                or spec.quantization != config.quantization or spec.dtype != config.dtype
                or spec.base_model_id != config.model_id or spec.base_revision != config.revision):
            raise ValueError("completed Step-A RPO training steps/config/data/qualification/adapter differ")
        evidence.update(
            training_verified=True,
            training=fingerprint(tpath),
            adapter_spec=fingerprint(spec_path),
            optimizer_steps=expected_steps,
            train_pairs_seen=expected_pairs_seen,
            training_metrics=t.get("metrics"),
            step_history=t.get("step_history"),
            adapter=verified_adapter.provenance(),
        )
    return evidence, verified_adapter


def _verify_stages(job: Path, results: Path, pipeline: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    plan = _script("execute_rpo_step_a.py", job / "source").build_plan(job)
    stages = pipeline.get("stages")
    if not isinstance(stages, list) or len(stages) > len(plan):
        raise ValueError("invalid pipeline stage list")
    for event, expected in zip(stages, plan):
        if (not isinstance(event, dict) or event.get("name") != expected["name"]
                or event.get("timeout_seconds") != expected["timeout_seconds"]
                or type(event.get("exit_code")) is not int or not isinstance(event.get("argv"), list)
                or len(event["argv"]) != len(expected["argv"])):
            raise ValueError("stage ordering/timeout/identity differs from frozen plan")
        old_root = None
        for arg in event["argv"]:
            marker = "/source/scripts/"
            if isinstance(arg, str) and marker in arg:
                old_root = arg.split(marker, 1)[0]
                break
        if old_root is None:
            raise ValueError("stage lacks an explicit frozen source script")
        expected_args = [str(arg).replace(str(job), "<JOB>") for arg in expected["argv"][1:]]
        actual_args = [str(arg).replace(old_root, "<JOB>") for arg in event["argv"][1:]]
        if actual_args != expected_args:
            raise ValueError(f"stage arguments differ from frozen plan at {expected['name']}")
        _same_file(event.get("log"), results / (event["name"] + ".log"), f"stage log {event['name']}")
    if any(event["exit_code"] not in stage["allowed_exit_codes"] for event, stage in zip(stages[:-1], plan)):
        raise ValueError("pipeline proceeded beyond a rejected stage")
    return stages, plan


def _load_and_verify_arm(
    directory: Path,
    bt_dir: Path,
    expected_rows: list[dict[str, Any]],
    adapter: Any,
    condition: str,
    *,
    bt_subdir: str = "bt",
) -> dict[str, Any]:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"missing inference arm directory: {directory}")
    manifest_path = directory / "run_manifest.json"
    manifest = _json(manifest_path)
    if manifest.get("schema_version") != 2 or manifest.get("variants") != ["main"]:
        raise ValueError(f"expected main-only schema v2 manifest: {manifest_path}")
    cfg = LLMConfig.model_validate(manifest["config"])
    runtime = manifest.get("backend_provenance") or {}
    if (manifest.get("backend") != "hf" or manifest.get("synthetic") is not False
            or runtime.get("weights_loaded") is not True or runtime.get("tokenizer_loaded") is not True):
        raise ValueError(f"HF weights/tokenizer did not load cleanly: {manifest_path}")
    placement = runtime.get("device_placement")
    if not isinstance(placement, dict) or placement.get("validated") is not True:
        raise ValueError(f"device placement not validated: {manifest_path}")
    if runtime.get("effective_quantization") != {
        "load_in_4bit": True, "quant_type": "nf4", "use_double_quant": True, "compute_dtype": "bfloat16",
    }:
        raise ValueError(f"expected NF4/BF16 effective quantization: {manifest_path}")
    if runtime.get("adapter") != {"condition": condition, "verified": True, **adapter.provenance()}:
        raise ValueError(f"adapter provenance or condition mismatch ({condition}): {manifest_path}")
    if manifest.get("experiment_condition") != {"condition_version": 1, "name": condition, "variants": ["main"]}:
        raise ValueError(f"experiment_condition mismatch ({condition}): {manifest_path}")

    predictions, completions = _arm_inventory(directory, manifest, ["main"])
    pred_map = {row["pair_id"]: row for row in predictions}
    comp_map = {row["pair_id"]: row for row in completions}
    req_map = {row["pair_id"]: row for row in manifest.get("requests", [])}
    expected_ids = {row["pair_id"] for row in expected_rows}
    if set(pred_map) != expected_ids or set(req_map) != expected_ids or not set(comp_map) <= expected_ids:
        raise ValueError(f"request/prediction/completion coverage mismatch in {directory}")

    trees: list[PairedBehaviorTree] = []
    effective: list[dict[str, Any]] = []
    details: dict[str, dict[str, Any]] = {}
    for row in sorted(expected_rows, key=lambda r: r["pair_id"]):
        pid = row["pair_id"]
        bt_path = _bt_path(bt_dir, row["task"], pid, bt_subdir)
        tree = PairedBehaviorTree.model_validate_json(bt_path.read_bytes())
        trees.append(tree)
        prompt = build_prompt(tree, "main", serialization=cfg.prompt_serialization)
        req, pred, comp = req_map[pid], pred_map[pid], comp_map.get(pid)
        if req.get("prompt_sha256") != prompt.prompt_sha256 or prompt.prompt_sha256 != row["prompt_sha256"]:
            raise ValueError(f"prompt hash drift for {row['task']}/{pid}")
        if req.get("input_tokens") != row["input_tokens"] or req.get("token_count_method") != "tokenizer":
            raise ValueError(f"token count mismatch for {row['task']}/{pid}")
        if comp is None:
            if pred.get("status") != "error":
                raise ValueError(f"missing completion for non-error prediction: {row['task']}/{pid}")
            effective.append(pred)
            details[pid] = {
                "prediction": pred, "scored_status": "error", "raw_completion_sha256": None,
                "finish_reason": None, "generation_complete": False,
                "error_type": req.get("error_type"), "error_message": req.get("error_message"),
            }
            continue
        text = comp.get("text")
        if (not isinstance(text, str)
                or comp.get("completion_sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest()
                or comp.get("messages") != prompt.messages
                or comp.get("prompt_sha256") != prompt.prompt_sha256
                or comp.get("response_normalization") != response_normalization(text, cfg.response_policy)):
            raise ValueError(f"completion text/messages/hash mismatch: {row['task']}/{pid}")
        try:
            reparsed = parse_response(text, prompt, pid, "hf", response_policy=cfg.response_policy)
        except (TypeError, ValueError) as exc:
            reparsed = {
                "pair_id": pid, "model_variant": "main", "predicted_failure_mode": None,
                "predicted_subtask": None, "explanation": f"Inference rejected ({type(exc).__name__}): {str(exc)[:240]}",
                "evidence": [], "status": "error", "backend": "hf",
            }
        if reparsed != pred:
            raise ValueError(f"saved prediction does not reproduce from raw completion: {row['task']}/{pid}")
        complete = comp.get("finish_reason") == "eos" and type(comp.get("output_tokens")) is int and comp["output_tokens"] > 0
        scored = pred if complete else {
            **pred, "status": "error", "predicted_failure_mode": None, "predicted_subtask": None, "evidence": [],
        }
        effective.append(scored)
        details[pid] = {
            "prediction": pred, "scored_status": scored["status"],
            "raw_completion_sha256": comp["completion_sha256"],
            "finish_reason": comp.get("finish_reason"), "generation_complete": complete,
            "output_tokens": comp.get("output_tokens"),
            "error_type": req.get("error_type"), "error_message": req.get("error_message"),
        }

    parsed = parse_prediction_lines(json.dumps(r, allow_nan=False) for r in effective)
    if parsed.invalid:
        raise ValueError(f"invalid prediction contract in {directory}")
    truth = truth_from_rows(tree.metadata for tree in trees)
    indexed = index_predictions(parsed, expected_ids)
    metrics = evaluate(
        truth, indexed, EvalConfig(), variants=["main"],
        views={tree.metadata.pair_id: tree.to_failure_only() for tree in trees},
    )["variants"]["main"]
    return {
        "manifest": manifest,
        "manifest_file": fingerprint(manifest_path),
        "config": cfg,
        "metrics": metrics,
        "details": details,
        "scored": {r["pair_id"]: r for r in effective},
        "trees": {t.metadata.pair_id: t for t in trees},
    }


def _correct(row: dict[str, Any], tree: PairedBehaviorTree) -> dict[str, bool]:
    mode = row["status"] == "ok" and row["predicted_failure_mode"] == tree.metadata.failure_mode.value
    subtask = row["status"] == "ok" and row["predicted_subtask"] == tree.metadata.failed_subtask.value
    return {"mode": mode, "subtask": subtask, "joint": mode and subtask}


def _aggregate_arms(arms: list[dict[str, Any]]) -> dict[str, Any]:
    total = sum(arm["metrics"]["slices"]["all"]["n"] for arm in arms)
    counts = {
        key: sum(arm["metrics"]["slices"]["all"][key] for arm in arms)
        for key in ("n", "n_ok", "n_abstain", "n_error", "n_invalid", "n_missing")
    }
    counts.update({
        name: sum(arm["metrics"]["slices"]["all"][name] * arm["metrics"]["slices"]["all"]["n"] for arm in arms) / total
        for name in METRICS
    })
    evidence = {
        key: sum(arm["metrics"]["evidence"][key] for arm in arms)
        for key in ("n_items", "n_supported", "n_unsupported", "n_unverifiable",
                    "n_records_with_evidence", "n_records_with_unsupported", "n_ok_without_evidence")
    }
    denom = evidence["n_items"] - evidence["n_unverifiable"]
    evidence["support_rate"] = evidence["n_supported"] / denom if denom else None
    return {
        "diagnosis": counts,
        "evidence": evidence,
        "n_non_eos_or_generation_errors": sum(
            not row["generation_complete"] for arm in arms for row in arm["details"].values()
        ),
    }


def _weighted_summary(per_item: list[dict[str, Any]], arm_key: str) -> dict[str, Any]:
    total_w = sum(row["multiplicity"] for row in per_item)
    ok_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["scored_status"] == "ok")
    abstain_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["scored_status"] == "abstain")
    error_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["scored_status"] == "error")
    mode_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["correct"]["mode"])
    sub_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["correct"]["subtask"])
    joint_w = sum(row["multiplicity"] for row in per_item if row[arm_key]["correct"]["joint"])
    return {
        "n_weighted_pairs": total_w,
        "failure_mode_accuracy": mode_w / total_w,
        "failed_subtask_accuracy": sub_w / total_w,
        "joint_accuracy": joint_w / total_w,
        "coverage": ok_w / total_w,
        "abstain_rate": abstain_w / total_w,
        "error_rate": error_w / total_w,
    }


def _transition(ca: dict[str, bool], cb: dict[str, bool]) -> dict[str, str]:
    return {
        name: (
            "improved" if not ca[name] and cb[name]
            else "regressed" if ca[name] and not cb[name]
            else "unchanged"
        )
        for name in ("mode", "subtask", "joint")
    }


def _slice_summary(items: list[dict[str, Any]], arm_keys: tuple[str, ...]) -> dict[str, Any]:
    n = len(items)
    if n == 0:
        return {"n_unique": 0}
    out: dict[str, Any] = {"n_unique": n}
    for arm in arm_keys:
        out[arm] = {
            "joint_accuracy": sum(r[arm]["correct"]["joint"] for r in items) / n,
            "failure_mode_accuracy": sum(r[arm]["correct"]["mode"] for r in items) / n,
            "failed_subtask_accuracy": sum(r[arm]["correct"]["subtask"] for r in items) / n,
            "abstain_rate": sum(r[arm]["scored_status"] == "abstain" for r in items) / n,
            "error_rate": sum(r[arm]["scored_status"] == "error" for r in items) / n,
            "n_joint_correct": sum(r[arm]["correct"]["joint"] for r in items),
        }
    return out


def _render_report_md(comp: dict[str, Any], evidence: dict[str, Any]) -> str:
    has_r1 = "round1" in comp["arms"]
    has_r2 = "round2" in comp["arms"]
    lines = [
        "# Step-A RPO Diagnostic (R13) Verification and Dev Comparison Report",
        "",
        f"- **Comparison status**: `{comp['status']}` (`comparison_valid={comp['comparison_valid']}`)",
        "- **Test data used**: `false`",
        f"- **Reviewed training/dev preferences**: `{evidence['train_preferences']} train / {evidence['dev_preferences']} dev` (byte-identical to R12)",
        f"- **Optimizer steps**: `{evidence.get('optimizer_steps')}` (`{evidence.get('train_pairs_seen')}` pair exposures)",
    ]
    tm = evidence.get("training_metrics") or {}
    if tm:
        lines.append(
            f"- **Post-training dev RPO metrics**: total loss `{tm.get('eval_loss', float('nan')):.4f}`, "
            f"DPO loss `{tm.get('eval_dpo_loss', float('nan')):.4f}`, "
            f"NLL loss `{tm.get('eval_nll_loss', float('nan')):.4f}`, "
            f"reward acc `{tm.get('eval_reward_accuracy', float('nan')):.3f}`, "
            f"margin `{tm.get('eval_margin', float('nan')):.4f}`, "
            f"chosen delta `{tm.get('eval_chosen_logp_delta', float('nan')):+.4f}`, "
            f"rejected delta `{tm.get('eval_rejected_logp_delta', float('nan')):+.4f}`"
        )
    for label, drift_key in (("R11", "baseline_drift_vs_r11"), ("R12", "baseline_drift_vs_r12")):
        drift = comp.get(drift_key)
        if drift is not None:
            lines.append(
                f"- **Baseline drift check (R13 dev-control vs {label} dev-control)**: "
                f"`exact_completions_matched={drift['n_exact_completion_matches']}/{drift['n_prompts']}`, "
                f"`diagnosis_matches={drift['n_diagnosis_matches']}/{drift['n_prompts']}`, "
                f"`zero_drift={drift['zero_drift']}`"
            )
    lines.extend(["", "## Aggregate Dev Metrics (24 Unique Fitting Prompts)", ""])
    header = (
        "| Metric | Pre-DPO Base |"
        + (" R1 DPO (R09) |" if has_r1 else "")
        + (" R2 Pure-DPO (R12) |" if has_r2 else "")
        + " Step-A RPO (R13) | Delta vs Base |"
        + (" Delta vs R1 |" if has_r1 else "")
        + (" Delta vs R2 |" if has_r2 else "")
    )
    sep = (
        "|---|---:|"
        + ("---:|" if has_r1 else "")
        + ("---:|" if has_r2 else "")
        + "---:|---:|"
        + ("---:|" if has_r1 else "")
        + ("---:|" if has_r2 else "")
    )
    lines.extend([header, sep])
    for metric in METRICS:
        base_v = comp["arms"]["base"]["diagnosis"][metric]
        sa_v = comp["arms"]["step_a"]["diagnosis"][metric]
        row = f"| `{metric}` | {base_v:.3f} |"
        if has_r1:
            row += f" {comp['arms']['round1']['diagnosis'][metric]:.3f} |"
        if has_r2:
            row += f" {comp['arms']['round2']['diagnosis'][metric]:.3f} |"
        row += f" {sa_v:.3f} | {sa_v - base_v:+.3f} |"
        if has_r1:
            row += f" {sa_v - comp['arms']['round1']['diagnosis'][metric]:+.3f} |"
        if has_r2:
            row += f" {sa_v - comp['arms']['round2']['diagnosis'][metric]:+.3f} |"
        lines.append(row)

    lines.extend(["", "## Multiplicity-Weighted Dev Metrics (All 48 Fitting Dev Pairs)", ""])
    lines.extend([header, sep])
    for metric in METRICS:
        base_v = comp["weighted"]["base"][metric]
        sa_v = comp["weighted"]["step_a"][metric]
        row = f"| `{metric}` | {base_v:.3f} |"
        if has_r1:
            row += f" {comp['weighted']['round1'][metric]:.3f} |"
        if has_r2:
            row += f" {comp['weighted']['round2'][metric]:.3f} |"
        row += f" {sa_v:.3f} | {sa_v - base_v:+.3f} |"
        if has_r1:
            row += f" {sa_v - comp['weighted']['round1'][metric]:+.3f} |"
        if has_r2:
            row += f" {sa_v - comp['weighted']['round2'][metric]:+.3f} |"
        lines.append(row)

    lines.extend(["", "## Breakdown by Dev Membership Slice (Zero Gradients on All 24 Dev Prompts)", ""])
    s_header = (
        "| Slice | n | Base Joint |"
        + (" R1 Joint |" if has_r1 else "")
        + (" R2 Joint |" if has_r2 else "")
        + " Step-A Joint |"
    )
    s_sep = "|---|---:|---:|" + ("---:|" if has_r1 else "") + ("---:|" if has_r2 else "") + "---:|"
    lines.extend([s_header, s_sep])
    for sname, sdata in comp["by_dev_membership"].items():
        row = f"| `{sname}` | {sdata['n_unique']} | {sdata['base']['joint_accuracy']:.3f} ({sdata['base']['n_joint_correct']}/{sdata['n_unique']}) |"
        if has_r1:
            row += f" {sdata['round1']['joint_accuracy']:.3f} ({sdata['round1']['n_joint_correct']}/{sdata['n_unique']}) |"
        if has_r2:
            row += f" {sdata['round2']['joint_accuracy']:.3f} ({sdata['round2']['n_joint_correct']}/{sdata['n_unique']}) |"
        row += f" {sdata['step_a']['joint_accuracy']:.3f} ({sdata['step_a']['n_joint_correct']}/{sdata['n_unique']}) |"
        lines.append(row)

    lines.extend(["", "## Breakdown by Task & Failure Mode (24 Unique Dev Prompts)", ""])
    lines.extend([s_header.replace("Slice", "Task:Mode"), s_sep])
    for cname, cdata in comp["per_cell"].items():
        row = f"| `{cname}` | {cdata['n_unique']} | {cdata['base']['joint_accuracy']:.3f} ({cdata['base']['n_joint_correct']}/{cdata['n_unique']}) |"
        if has_r1:
            row += f" {cdata['round1']['joint_accuracy']:.3f} ({cdata['round1']['n_joint_correct']}/{cdata['n_unique']}) |"
        if has_r2:
            row += f" {cdata['round2']['joint_accuracy']:.3f} ({cdata['round2']['n_joint_correct']}/{cdata['n_unique']}) |"
        row += f" {cdata['step_a']['joint_accuracy']:.3f} ({cdata['step_a']['n_joint_correct']}/{cdata['n_unique']}) |"
        lines.append(row)

    lines.extend(["", "## Paired Transitions (Joint Accuracy)", ""])
    t_bs = comp["transitions"]["base_to_step_a"]
    lines.append(f"- **Base → Step-A**: `+{len(t_bs['improved_joint'])}` improved, `-{len(t_bs['regressed_joint'])}` regressed (`improved={t_bs['improved_joint']}`, `regressed={t_bs['regressed_joint']}`)")
    if has_r1:
        t_r1s = comp["transitions"]["round1_to_step_a"]
        lines.append(f"- **Round-1 → Step-A**: `+{len(t_r1s['improved_joint'])}` improved, `-{len(t_r1s['regressed_joint'])}` regressed (`improved={t_r1s['improved_joint']}`, `regressed={t_r1s['regressed_joint']}`)")
    if has_r2:
        t_r2s = comp["transitions"]["round2_to_step_a"]
        lines.append(f"- **Round-2 → Step-A**: `+{len(t_r2s['improved_joint'])}` improved, `-{len(t_r2s['regressed_joint'])}` regressed (`improved={t_r2s['improved_joint']}`, `regressed={t_r2s['regressed_joint']}`)")
    return "\n".join(lines) + "\n"


def _check_control_drift(ctrl_arms: dict[str, dict[str, Any]], ref_ctrl_arms: dict[str, dict[str, Any]], cohort: dict[str, Any]) -> dict[str, Any]:
    exact_completion_matches = 0
    diagnosis_matches = 0
    mismatches: list[dict[str, Any]] = []
    n_prompts = 0
    for task in TASKS:
        dev_rows = sorted((r for r in cohort["dev_eval_pairs"] if r["task"] == task), key=lambda r: r["pair_id"])
        ctrl, ref_ctrl = ctrl_arms[task], ref_ctrl_arms[task]
        for row in dev_rows:
            pid = row["pair_id"]
            n_prompts += 1
            c_det, rc_det = ctrl["details"][pid], ref_ctrl["details"][pid]
            c_sc, rc_sc = ctrl["scored"][pid], ref_ctrl["scored"][pid]
            same_comp = c_det["raw_completion_sha256"] == rc_det["raw_completion_sha256"]
            same_diag = (
                c_sc["status"] == rc_sc["status"]
                and c_sc["predicted_failure_mode"] == rc_sc["predicted_failure_mode"]
                and c_sc["predicted_subtask"] == rc_sc["predicted_subtask"]
            )
            if same_comp:
                exact_completion_matches += 1
            if same_diag:
                diagnosis_matches += 1
            if not same_comp or not same_diag:
                mismatches.append({
                    "task": task, "pair_id": pid,
                    "same_completion_sha256": same_comp, "same_diagnosis": same_diag,
                    "r13_control_sha256": c_det["raw_completion_sha256"],
                    "ref_control_sha256": rc_det["raw_completion_sha256"],
                })
    return {
        "n_prompts": n_prompts,
        "n_exact_completion_matches": exact_completion_matches,
        "n_diagnosis_matches": diagnosis_matches,
        "zero_drift": exact_completion_matches == n_prompts and diagnosis_matches == n_prompts,
        "mismatches": mismatches,
    }


def verify_return(
    *,
    job_root: Path,
    results: Path,
    output_dir: Path,
    return_archive: Path | None = None,
    r11_results: Path | None = None,
    r11_adapter_spec: Path | None = None,
    r12_results: Path | None = None,
    r12_adapter_spec: Path | None = None,
) -> dict[str, Any]:
    job, results_dir, output = Path(job_root).resolve(), Path(results).resolve(), Path(output_dir)
    if (r11_results is None) != (r11_adapter_spec is None):
        raise ValueError("--r11-results and --r11-adapter-spec must be supplied together")
    if (r12_results is None) != (r12_adapter_spec is None):
        raise ValueError("--r12-results and --r12-adapter-spec must be supplied together")
    if output.exists() or output.is_symlink():
        raise ValueError("verification output must be absent")
    resolved_out = output.resolve()
    immutables = [job, results_dir]
    if r11_results:
        immutables.append(Path(r11_results).resolve())
    if r12_results:
        immutables.append(Path(r12_results).resolve())
    for immutable in immutables:
        if resolved_out == immutable or resolved_out.is_relative_to(immutable) or immutable.is_relative_to(resolved_out):
            raise ValueError("verification output must be separate from immutable job/results inputs")

    prep_mod = _script("prepare_rpo_step_a.py", job / "source")
    exec_mod = _script("execute_rpo_step_a.py", job / "source")

    payload = prep_mod.verify_payload(job)
    sources = list(_inventory(results_dir).values())
    archive = verify_archive(return_archive, results_dir) if return_archive else None

    runner = _json(results_dir / "runner_exit.json")
    if (runner.get("input_hash_recheck_exit_code") != 0
            or runner.get("hard_limit_seconds") != HARD_LIMIT_SECONDS
            or type(runner.get("script_exit_code")) is not int):
        raise ValueError("runner input hash recheck failed or exit/timeout contract differs")

    pipeline_path, exit_path = results_dir / "train_run.json", results_dir / "train_exit.json"
    pipeline = _json(pipeline_path) if pipeline_path.exists() else None
    exited = _json(exit_path) if exit_path.exists() else None
    if exited is not None and (type(exited.get("train_exit_code")) is not int
                               or exited.get("log_exit_code") != 0
                               or exited["train_exit_code"] != runner["script_exit_code"]):
        raise ValueError("train pipeline/tee/runner exit receipts disagree")

    completed = pipeline is not None and pipeline.get("status") in ("completed", "completed_with_generation_errors")
    if pipeline is not None:
        if (pipeline.get("schema_version") != 1
                or pipeline.get("kind") != "rpo_step_a_train_and_dev_eval"
                or pipeline.get("test_data_used") is not False):
            raise ValueError("unknown Step-A RPO pipeline receipt or test violation")
        stages, plan = _verify_stages(job, results_dir, pipeline)
        if completed and (len(stages) != len(plan)
                          or any(event["exit_code"] not in stage["allowed_exit_codes"]
                                 for event, stage in zip(stages, plan))
                          or exited is None):
            raise ValueError("completed Step-A RPO pipeline lacks all accepted bounded stages")
        if not completed and pipeline.get("status") not in ("failed", "running"):
            raise ValueError("unknown incomplete Step-A RPO pipeline state")
    elif runner["script_exit_code"] == 0:
        raise ValueError("successful runner lacks train pipeline execution receipt")

    evidence, r13_adapter = _verify_completed_receipts(job, results_dir)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + "-", dir=output.parent))
    comparison: dict[str, Any] | None = None
    try:
        if completed:
            assert pipeline is not None and r13_adapter is not None
            if not evidence["training_verified"] or pipeline.get("project_training_executed") is not True:
                raise ValueError("completed pipeline lacks verified genuine reviewed-data training")
            expected_exit = 0 if pipeline["status"] == "completed" else 1
            if runner["script_exit_code"] != expected_exit:
                raise ValueError("completed pipeline and runner status disagree")
            exec_mod.validate_kernel(results_dir / "kernel-report.json")
            _same_file(pipeline.get("kernel_report"), results_dir / "kernel-report.json", "kernel report")
            env = _json(results_dir / "environment.json")
            if (env.get("allocator", {}).get("effective") != ALLOCATOR_ENV
                    or env.get("package_versions") != qualification.QLORA_PINS
                    or env.get("package_installation") != "not_attempted"):
                raise ValueError("runner environment differs from reused pinned allocator/runtime")

            cohort = _json(job / "inputs/dev_eval_cohort.json")
            equiv_map = {(e["task"], e["canonical_pair_id"]): e for e in cohort["dev_prompt_equivalence"]}
            r13_ctrl_arms: dict[str, dict[str, Any]] = {}
            r13_after_arms: dict[str, dict[str, Any]] = {}
            for task in TASKS:
                dev_rows = [r for r in cohort["dev_eval_pairs"] if r["task"] == task]
                r13_ctrl_arms[task] = _load_and_verify_arm(
                    results_dir / "dev-control" / task, job / "inputs/dev-eval", dev_rows, r13_adapter, "adapter_disabled",
                )
                r13_after_arms[task] = _load_and_verify_arm(
                    results_dir / "dev-after" / task, job / "inputs/dev-eval", dev_rows, r13_adapter, "adapter_enabled",
                )

            def _load_ref_run(res_path: Path | None, spec_path_arg: Path | None):
                if res_path is None or spec_path_arg is None:
                    return None, None, None
                rdir, spath = Path(res_path).resolve(), Path(spec_path_arg).resolve()
                spec = AdapterSpec.model_validate(_json(spath))
                adp = verify_adapter(spath, expected=spec.compatibility())
                c_arms, a_arms = {}, {}
                for task in TASKS:
                    dev_rows = [r for r in cohort["dev_eval_pairs"] if r["task"] == task]
                    c_arms[task] = _load_and_verify_arm(rdir / "dev-control" / task, job / "inputs/dev-eval", dev_rows, adp, "adapter_disabled")
                    a_arms[task] = _load_and_verify_arm(rdir / "dev-after" / task, job / "inputs/dev-eval", dev_rows, adp, "adapter_enabled")
                return c_arms, a_arms, adp.provenance()

            r11_ctrl_arms, r11_after_arms, r11_adapter_prov = _load_ref_run(r11_results, r11_adapter_spec)
            r12_ctrl_arms, r12_after_arms, r12_adapter_prov = _load_ref_run(r12_results, r12_adapter_spec)

            per_item: list[dict[str, Any]] = []
            for task in TASKS:
                dev_rows = sorted((r for r in cohort["dev_eval_pairs"] if r["task"] == task), key=lambda r: r["pair_id"])
                ctrl, sa = r13_ctrl_arms[task], r13_after_arms[task]
                r1_after = r11_after_arms[task] if r11_after_arms is not None else None
                r2_after = r12_after_arms[task] if r12_after_arms is not None else None
                for row in dev_rows:
                    pid = row["pair_id"]
                    tree = ctrl["trees"][pid]
                    base_sc, sa_sc = ctrl["scored"][pid], sa["scored"][pid]
                    c_base, c_sa = _correct(base_sc, tree), _correct(sa_sc, tree)
                    eq = equiv_map[(task, pid)]
                    entry: dict[str, Any] = {
                        "task": task, "pair_id": pid, "split": "dev",
                        "initial_condition_id": row["initial_condition_id"],
                        "dev_membership": row["dev_membership"],
                        "multiplicity": eq["multiplicity"],
                        "equivalent_pair_ids": eq["equivalent_pair_ids"],
                        "prompt_sha256": row["prompt_sha256"],
                        "reference": {
                            "failure_mode": tree.metadata.failure_mode.value,
                            "failed_subtask": tree.metadata.failed_subtask.value,
                        },
                        "base": {**ctrl["details"][pid], "correct": c_base},
                        "step_a": {**sa["details"][pid], "correct": c_sa},
                        "base_to_step_a": _transition(c_base, c_sa),
                    }
                    if r1_after is not None:
                        c_r1 = _correct(r1_after["scored"][pid], tree)
                        entry["round1"] = {**r1_after["details"][pid], "correct": c_r1}
                        entry["round1_to_step_a"] = _transition(c_r1, c_sa)
                    if r2_after is not None:
                        c_r2 = _correct(r2_after["scored"][pid], tree)
                        entry["round2"] = {**r2_after["details"][pid], "correct": c_r2}
                        entry["round2_to_step_a"] = _transition(c_r2, c_sa)
                    per_item.append(entry)

            arm_keys_list = ["base"]
            arms_summary: dict[str, Any] = {"base": _aggregate_arms(list(r13_ctrl_arms.values()))}
            if r11_after_arms is not None:
                arm_keys_list.append("round1")
                arms_summary["round1"] = _aggregate_arms(list(r11_after_arms.values()))
            if r12_after_arms is not None:
                arm_keys_list.append("round2")
                arms_summary["round2"] = _aggregate_arms(list(r12_after_arms.values()))
            arm_keys_list.append("step_a")
            arms_summary["step_a"] = _aggregate_arms(list(r13_after_arms.values()))
            arm_keys = tuple(arm_keys_list)

            weighted = {arm: _weighted_summary(per_item, arm) for arm in arm_keys}
            deltas: dict[str, dict[str, float]] = {
                "step_a_minus_base": {
                    m: arms_summary["step_a"]["diagnosis"][m] - arms_summary["base"]["diagnosis"][m] for m in METRICS
                },
            }
            if r11_after_arms is not None:
                deltas["step_a_minus_round1"] = {
                    m: arms_summary["step_a"]["diagnosis"][m] - arms_summary["round1"]["diagnosis"][m] for m in METRICS
                }
            if r12_after_arms is not None:
                deltas["step_a_minus_round2"] = {
                    m: arms_summary["step_a"]["diagnosis"][m] - arms_summary["round2"]["diagnosis"][m] for m in METRICS
                }

            memberships = sorted({r["dev_membership"] for r in per_item})
            by_membership = {
                m: _slice_summary([r for r in per_item if r["dev_membership"] == m], arm_keys) for m in memberships
            }
            cells = sorted({f"{r['task']}:{r['reference']['failure_mode']}" for r in per_item})
            per_cell = {
                c: _slice_summary([r for r in per_item if f"{r['task']}:{r['reference']['failure_mode']}" == c], arm_keys)
                for c in cells
            }

            def _trans_lists(field: str) -> dict[str, Any]:
                return {
                    "improved_joint": [f"{r['task']}/{r['pair_id']}" for r in per_item if r[field]["joint"] == "improved"],
                    "regressed_joint": [f"{r['task']}/{r['pair_id']}" for r in per_item if r[field]["joint"] == "regressed"],
                    "improved_mode": [f"{r['task']}/{r['pair_id']}" for r in per_item if r[field]["mode"] == "improved"],
                    "regressed_mode": [f"{r['task']}/{r['pair_id']}" for r in per_item if r[field]["mode"] == "regressed"],
                }

            transitions: dict[str, Any] = {"base_to_step_a": _trans_lists("base_to_step_a")}
            if r11_after_arms is not None:
                transitions["round1_to_step_a"] = _trans_lists("round1_to_step_a")
            if r12_after_arms is not None:
                transitions["round2_to_step_a"] = _trans_lists("round2_to_step_a")

            drift_r11 = _check_control_drift(r13_ctrl_arms, r11_ctrl_arms, cohort) if r11_ctrl_arms is not None else None
            drift_r12 = _check_control_drift(r13_ctrl_arms, r12_ctrl_arms, cohort) if r12_ctrl_arms is not None else None

            any_gen_errors = any(arms_summary[arm]["n_non_eos_or_generation_errors"] > 0 for arm in arm_keys)
            has_drift = (
                (drift_r11 is not None and not drift_r11["zero_drift"])
                or (drift_r12 is not None and not drift_r12["zero_drift"])
            )
            comp_status = (
                "baseline_drift" if has_drift
                else "compared_with_generation_errors" if any_gen_errors
                else "compared"
            )
            comparison_valid = not has_drift

            comp_dir = temporary / "comparison"
            comp_dir.mkdir(parents=True, exist_ok=True)
            per_item_path = comp_dir / "per_item.jsonl"
            per_item_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in per_item),
                encoding="utf-8",
            )
            comparison = {
                "schema_version": 1,
                "kind": f"rpo_step_a_{len(arm_keys)}way_dev_comparison",
                "status": comp_status,
                "comparison_valid": comparison_valid,
                "test_data_used": False,
                "n_unique_dev_prompts": len(per_item),
                "n_weighted_fitting_dev_pairs": sum(r["multiplicity"] for r in per_item),
                "step_a_adapter": r13_adapter.provenance(),
                "round2_adapter": r12_adapter_prov,
                "round1_adapter": r11_adapter_prov,
                "baseline_drift_vs_r11": drift_r11,
                "baseline_drift_vs_r12": drift_r12,
                "arms": arms_summary,
                "weighted": weighted,
                "deltas": deltas,
                "by_dev_membership": by_membership,
                "per_cell": per_cell,
                "transitions": transitions,
                "artifacts": {"per_item.jsonl": fingerprint(per_item_path)},
            }
            _write_json(comp_dir / "comparison.json", comparison)
            (comp_dir / "report.md").write_text(_render_report_md(comparison, evidence), encoding="utf-8")
            status = "verified_baseline_drift_run" if has_drift else ("verified_" + pipeline["status"] + "_run")
        else:
            if runner["script_exit_code"] == 0:
                raise ValueError("incomplete pipeline cannot have successful runner exit")
            status = "verified_failed_run"

        check_sources(sources)
        report = {
            "schema_version": 1,
            "kind": "independent_rpo_step_a_return_verification",
            "status": status,
            "artifact_verification": "passed",
            "portable_payload": payload,
            "runner_exit": runner,
            "pipeline_status": pipeline.get("status") if pipeline else "not_started_or_no_receipt",
            "evidence": evidence,
            "project_training_executed": evidence["training_verified"],
            "comparison_valid": comparison.get("comparison_valid") if comparison else False,
            "comparison_status": comparison.get("status") if comparison else "not_verified",
            "explanation_quality_improvement_established": False,
            "test_data_used": False,
            "return_archive": archive,
            "returned_files": sources,
            "limitations": [
                "CPU verification confirms integrity, training receipts, adapter validity, and exact dev scoring.",
                "All 24 unique fitting dev prompts received zero gradients; 16/24 were never in any dev review packet.",
                "Explanation quality changes still require blinded human comparison.",
            ],
        }
        _write_json(temporary / "verification.json", report)
        if output.exists() or output.is_symlink():
            raise ValueError("verification output appeared during staging")
        os.rename(temporary, output)
        return report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("job-root", "results", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--return-archive", type=Path)
    parser.add_argument("--r11-results", type=Path, help="optional verified R11 returned/results dir for Round-1 comparison")
    parser.add_argument("--r11-adapter-spec", type=Path, help="R09 recovered adapter_spec.json matching --r11-results")
    parser.add_argument("--r12-results", type=Path, help="optional verified R12 returned/results dir for Round-2 comparison")
    parser.add_argument("--r12-adapter-spec", type=Path, help="R12 adapter_spec.json matching --r12-results")
    try:
        report = verify_return(**vars(parser.parse_args(argv)))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print("Step-A RPO verification error: " + str(exc), file=sys.stderr)
        return 2
    print(json.dumps({
        key: report[key] for key in ("status", "artifact_verification", "project_training_executed", "comparison_valid")
    }))
    return 0 if report["status"] == "verified_completed_run" else 1


if __name__ == "__main__":
    raise SystemExit(main())
