import copy
import json

import pytest

from telemetry_reasoning.io import read_metadata_csv, read_telemetry_csv
from telemetry_reasoning.sim.dataset_certification import inventory_sources, load_evidence, producer_certification
from telemetry_reasoning.sim.producer_records import import_records
from telemetry_reasoning.sim.validate_dataset import validate_dataset
from test_dataset_acceptance import tiny_batch  # noqa: F401


def provenance():
    return {"contract_version": 2, "evidence_origin": "recorded_at_generation",
            "recorded_at_generation": True, "revision": "a" * 40, "tree_clean": False,
            "source_files": {"runner.py": "b" * 64}, "model_files": {"scene.xml": "c" * 64},
            "source_snapshot_sha256": "d" * 64,
            "runtime": {"python": "3.11.9", "mujoco": "3.2.0", "numpy": "2.0.0"},
            "config_files": {"config.json": "e" * 64}, "calibration_files": {"calibration.csv": "f" * 64},
            "invocation": ["python", "-m", "generator"]}


@pytest.mark.parametrize("missing", ["runtime", "config_files", "calibration_files", "invocation", "source_snapshot_sha256", "evidence_origin"])
def test_complete_provenance_cannot_omit_required_original_inputs(missing):
    value = provenance()
    assert producer_certification({"producer_provenance": value})["status"] == "passed"
    value.pop(missing)
    assert producer_certification({"producer_provenance": value})["status"] == "pending"


def sidecars(batch, folder):
    task = "pick_up_object"
    meta = read_metadata_csv(batch / task / "metadata.csv")[0]
    files = inventory_sources(batch)
    bound = {f"{task}/{n}": files[f"{task}/{n}"] for n in (
        meta.success_file, meta.failure_file, "metadata.csv", "diagnostics.jsonl")}
    paths = []
    for role, filename, rise in (("nominal", meta.success_file, .2), ("injected", meta.failure_file, 0)):
        initial = read_telemetry_csv(batch / task / filename)[0].obj_pos
        final = list(initial); final[2] += rise
        record = {"record_version": 1, "task": task, "pair_id": meta.pair_id, "role": role,
                  "file": f"{task}/{filename}", "source_files": bound,
                  "evidence_origin": "recorded_at_generation", "recorded_at_generation": True,
                  "captured_at": "2026-10-30T10:00:00+00:00", "telemetry_start_sim_s": 0.,
                  "units": {"position": "m", "velocity": "m/s", "time": "s"},
                  "terminal_state": {"initial_position": initial, "final_position": final,
                                     "final_velocity": [0, 0, 0], "terminal_observed": True},
                  "producer_provenance": provenance()}
        path = folder / f"{role}.json"
        path.write_text(json.dumps(record))
        paths.append(path)
    return paths


def test_import_original_records_preserves_bytes_and_separates_replay(tiny_batch, tmp_path, tmp_path_factory):
    originals = sidecars(tiny_batch, tmp_path)
    before = inventory_sources(tiny_batch)
    evidence = import_records(tiny_batch, originals, tmp_path_factory.mktemp("evidence-parent") / "publication")
    doc, pairs, errors = load_evidence(tiny_batch, evidence)
    assert not errors
    for path, role in zip(originals, ("nominal", "injected")):
        run = next(iter(pairs.values()))[role]
        assert run["external_record_verified"] is True
        assert (evidence.parent / run["external_record"]["file"]).read_bytes() == path.read_bytes()
    result = validate_dataset(tiny_batch, evidence=evidence)["pairs"][0]
    assert result["certification"]["independent_physical_outcomes"]["status"] == "passed"
    assert result["certification"]["producer_provenance"]["status"] == "passed"
    assert result["certification"]["deterministic_replay"]["status"] == "pending"
    assert result["clock_origins"]["injected"]["basis"] == "recorded_external_timing"
    assert inventory_sources(tiny_batch) == before


@pytest.mark.parametrize("mutation", ["retrospective", "role", "clock", "units", "source", "runtime"])
def test_invalid_original_record_is_rejected(tiny_batch, tmp_path, tmp_path_factory, mutation):
    paths = sidecars(tiny_batch, tmp_path)
    record = json.loads(paths[1].read_text())
    if mutation == "retrospective": record["evidence_origin"] = "inferred"
    elif mutation == "role": record["role"] = "nominal"
    elif mutation == "clock": record["telemetry_start_sim_s"] = -1
    elif mutation == "units": record["units"]["position"] = "cm"
    elif mutation == "source": next(iter(record["source_files"].values()))["sha256"] = "0" * 64
    else: record["producer_provenance"].pop("runtime")
    paths[1].write_text(json.dumps(record))
    with pytest.raises(ValueError): import_records(tiny_batch, paths, tmp_path_factory.mktemp("evidence-parent") / "publication")
    assert not (tmp_path_factory.mktemp("evidence-parent") / "publication").exists()


@pytest.mark.parametrize("mutation", ["bytes", "role", "terminal", "path"])
def test_imported_evidence_cannot_change_original_records(tiny_batch, tmp_path, tmp_path_factory, mutation):
    path = import_records(tiny_batch, sidecars(tiny_batch, tmp_path), tmp_path_factory.mktemp("evidence-parent") / "publication")
    doc = json.loads(path.read_text())
    run = doc["pairs"][0]["injected"]
    if mutation == "bytes":
        p = path.parent / run["external_record"]["file"]
        p.write_bytes(p.read_bytes().replace(b'"injected"', b'"nominal!"'))
    elif mutation == "terminal": run["terminal_state"]["final_position"][2] += 1
    elif mutation == "role": doc["pairs"][0]["nominal"] = copy.deepcopy(run)
    else: run["external_record"]["file"] = "../original.json"
    path.write_text(json.dumps(doc))
    assert load_evidence(tiny_batch, path)[2]


def test_forged_internal_flag_cannot_certify_original_records(tiny_batch):
    from test_dataset_certification import evidence_for
    doc = evidence_for(tiny_batch)
    doc["pairs"][0]["injected"]["external_record_verified"] = True
    original = copy.deepcopy(doc)
    assert not load_evidence(tiny_batch, doc)[1][("pick_up_object", "000")]["injected"].get("external_record_verified")
    assert doc == original
