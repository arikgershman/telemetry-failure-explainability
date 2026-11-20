"""Import authentic, source-bound producer sidecars without modifying a batch.

This is a format/integrity boundary, not proof of a human assertion's truth.
The original capture origin is retained explicitly; retrospective records cannot
establish original clocks or terminal states. Exact replay remains a separate
certification gate.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile

from telemetry_reasoning.io import read_metadata_csv
from telemetry_reasoning.sim.dataset_certification import (
    inventory_sha256, inventory_sources, producer_certification, sha256_file,
)


def _read(path):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    def invalid(value):
        raise ValueError(f"nonfinite JSON value: {value}")
    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=invalid)


def _validate_record(record, files, expected=None):
    if not isinstance(record, dict) or type(record.get("record_version")) is not int or record["record_version"] != 1:
        raise ValueError("external sidecar requires record_version=1")
    identity = record.get("task"), record.get("pair_id"), record.get("role")
    if (identity[0] not in ("pick_up_object", "transport_object")
            or not isinstance(identity[1], str) or not identity[1]
            or identity[2] not in ("nominal", "injected") or expected not in (None, identity)):
        raise ValueError("external sidecar task/pair/run role differs")
    if (record.get("evidence_origin") != "recorded_at_generation"
            or record.get("recorded_at_generation") is not True):
        raise ValueError("retrospective or inferred sidecars cannot certify original capture")
    captured = datetime.fromisoformat(record.get("captured_at", ""))
    if captured.tzinfo is None or captured.utcoffset() is None:
        raise ValueError("sidecar captured_at requires a timezone")
    bound = record.get("source_files")
    if not isinstance(bound, dict) or len(bound) != 4:
        raise ValueError("sidecar must bind both traces, metadata and diagnostics")
    if any(files.get(name) != value for name, value in bound.items()):
        raise ValueError("sidecar source fingerprints differ from the original batch")
    task = identity[0]
    if any(f"{task}/{name}" not in bound for name in ("metadata.csv", "diagnostics.jsonl")):
        raise ValueError("sidecar lacks task-local metadata/diagnostics binding")
    if record.get("file") not in bound:
        raise ValueError("sidecar run file lacks source binding")
    origin = record.get("telemetry_start_sim_s")
    if type(origin) not in (int, float) or not math.isfinite(origin) or origin < 0:
        raise ValueError("sidecar requires independently recorded finite clock origin")
    terminal = record.get("terminal_state")
    if (not isinstance(terminal, dict) or terminal.get("terminal_observed") is not True
            or record.get("units") != {"position": "m", "velocity": "m/s", "time": "s"}):
        raise ValueError("sidecar requires terminal measurements with explicit SI units")
    # This validates shape/finiteness and independently recomputes the objective.
    from telemetry_reasoning.sim.outcomes import assess_physical_outcome
    assess_physical_outcome(task, terminal["initial_position"], terminal["final_position"],
                            terminal.get("final_velocity"), terminal_observed=True)
    if producer_certification({"producer_provenance": record.get("producer_provenance")})["status"] != "passed":
        raise ValueError("sidecar requires complete version 2 producer provenance")
    return identity


def verify_external_records(batch, document, pairs, evidence_root):
    """Verify preserved sidecar bytes and attach internal results to copied runs."""
    if evidence_root is None:
        raise ValueError("external evidence must be loaded from its preserved publication path")
    files = document["source_files"]
    used = set()
    for identity, pair in pairs.items():
        metas = {m.pair_id: m for m in read_metadata_csv(Path(batch) / identity[0] / "metadata.csv")}
        meta = metas[identity[1]]
        expected_files = {f"{identity[0]}/{name}" for name in (
            meta.success_file, meta.failure_file, "metadata.csv", "diagnostics.jsonl")}
        for role in ("nominal", "injected"):
            run = pair.get(role, {})
            ref = run.get("external_record")
            if ref is None:
                continue
            relative = ref.get("file") if isinstance(ref, dict) else None
            pure = PurePosixPath(relative) if isinstance(relative, str) else None
            if (pure is None or pure.is_absolute() or str(pure) != relative
                    or len(pure.parts) != 2 or pure.parts[0] != "original_sidecars"
                    or ".." in pure.parts or "\\" in relative):
                raise ValueError("unsafe original sidecar path")
            path = Path(evidence_root) / relative
            if (path.is_symlink() or path.parent.is_symlink() or not path.is_file()
                    or sha256_file(path) != ref.get("sha256")):
                raise ValueError("original sidecar bytes changed")
            if relative in used:
                raise ValueError("a sidecar cannot establish multiple run identities")
            used.add(relative)
            record = _read(path)
            _validate_record(record, files, (*identity, role))
            if set(record["source_files"]) != expected_files:
                raise ValueError("sidecar binds the wrong task-local paired traces")
            expected_file = f"{identity[0]}/{meta.success_file if role == 'nominal' else meta.failure_file}"
            if (record["file"] != expected_file or run.get("file") != expected_file
                    or run.get("source_sha256") != files[expected_file]["sha256"]
                    or run.get("terminal_state") != record["terminal_state"]
                    or run.get("origin") != {"timestamp_s": record["telemetry_start_sim_s"],
                                              "basis": "recorded_external_timing"}
                    or run.get("producer_provenance") != record["producer_provenance"]):
                raise ValueError("imported clock/terminal/producer fields differ from original sidecar")
            run["external_record_verified"] = True


def import_records(batch, records, output_dir):
    """Publish byte-for-byte sidecars plus a new evidence document atomically."""
    batch, output = Path(batch), Path(output_dir)
    if output.exists() or output.is_symlink():
        raise ValueError("evidence output directory must be absent")
    if batch.resolve() == output.resolve() or batch.resolve() in output.resolve().parents or output.resolve() in batch.resolve().parents:
        raise ValueError("evidence must be separate from the immutable source batch")
    files = inventory_sources(batch)
    pairs, originals = {}, {}
    for path in map(Path, records):
        if path.is_symlink() or not path.is_file():
            raise ValueError("sidecar must be a regular file")
        record = _read(path)
        task, pair_id, role = _validate_record(record, files)
        pair = pairs.setdefault((task, pair_id), {"task": task, "pair_id": pair_id})
        if role in pair:
            raise ValueError("duplicate external task/pair/run role")
        digest = sha256_file(path)
        name = f"original_sidecars/{digest}.json"
        originals[name] = path.read_bytes()
        pair[role] = {"file": record["file"], "source_sha256": files[record["file"]]["sha256"],
                      "origin": {"timestamp_s": record["telemetry_start_sim_s"], "basis": "recorded_external_timing"},
                      "terminal_state": record["terminal_state"], "producer_provenance": record["producer_provenance"],
                      "external_record": {"file": name, "sha256": digest}}
    if not pairs or any(not all(role in pair for role in ("nominal", "injected")) for pair in pairs.values()):
        raise ValueError("supply independent original records for both nominal and injected runs")
    document = {"schema_version": 2, "source_files": files,
                "source_inventory_sha256": inventory_sha256(files),
                "pairs": [pairs[key] for key in sorted(pairs)],
                "evidence_scope": "original_sidecars_only_replay_remains_required"}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-staging-", dir=output.parent))
    try:
        for name, data in originals.items():
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        (staging / "evidence.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
        verify_external_records(batch, document, pairs, staging)
        if inventory_sources(batch) != files or any(Path(p).read_bytes() != originals[f"original_sidecars/{sha256_file(p)}.json"] for p in map(Path, records)):
            raise ValueError("source records changed during import")
        if output.exists() or output.is_symlink():
            raise ValueError("evidence destination appeared during import")
        staging.rename(output)
    except Exception:
        # Failed staging is retained as evidence; it never looks like a release.
        (staging / "IMPORT_FAILED").write_text("Import failed; this staging directory is not certified.\n")
        raise
    return output / "evidence.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--sidecars", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        print(import_records(args.batch, args.sidecars, args.output_dir))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"producer evidence error: {exc}", file=sys.stderr)
        return 2
    return 0
