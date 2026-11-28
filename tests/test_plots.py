"""Tests for telemetry and evaluation figures.

Figures are checked through the Matplotlib objects themselves (axes, line data,
labels, marker positions), not just "a file was written", and everything runs
headless on the Agg canvas.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from telemetry_reasoning.eval.contracts import write_predictions
from telemetry_reasoning.eval.metrics import EvalConfig, TruthRecord, evaluate
from telemetry_reasoning.eval.contracts import index_predictions, parse_prediction_lines
from telemetry_reasoning.eval.plots import (
    C_DIVERGENCE,
    C_FAILURE,
    C_INJECTION,
    C_ONSET,
    C_SUCCESS,
    DEFAULT_PANELS,
    PanelSpec,
    Series,
    TelemetryTrace,
    _divergence_nodes,
    plot_confusion_matrix,
    plot_pair_telemetry,
    plot_variant_comparison,
    save_figure,
    trace_from_rows,
)
from telemetry_reasoning.config import CompressionConfig
from telemetry_reasoning.io import write_metadata_csv, write_telemetry_csv
from telemetry_reasoning.parser import build_paired_bt
from telemetry_reasoning.parser.divergence_metrics import enrich_paired_bt, load_divergence_config
from telemetry_reasoning.schemas import TASK_SUBTASKS, MetadataRow, PairedBehaviorTree, RawTelemetryRow, Task

ROOT = Path(__file__).resolve().parents[1]
STAGE_BOUNDS = [("approach", 0.0), ("align", 2.0), ("grasp", 4.0), ("lift", 6.0)]


# --------------------------------------------------------------------------- #
# Synthetic pair: 400 rows at 50 Hz, grip drops 15 -> 3 N at 5.10 s in the failure run
# --------------------------------------------------------------------------- #
def stage_of(t):
    return [name for name, start in STAGE_BOUNDS if t >= start - 1e-9][-1]


def make_row(i, failure):
    t = round(i * 0.02, 2)
    stage = stage_of(t)
    closed = t >= 4.4
    dropped = failure and t >= 5.1
    ee_z = {"approach": 0.2, "align": 0.2 - 0.1 * (t - 2.0) / 1.98, "grasp": 0.1, "lift": 0.1 + 0.2 * (t - 6.0) / 1.98}[stage]
    obj_z = 0.05 if (failure or stage != "lift") else ee_z - 0.05
    return {
        "timestamp": t, "subtask": stage,
        "gripper_state": 1.0 if closed else 0.0,
        "gripper_force": (3.0 if dropped else 15.0) if closed else 0.2,
        "contact_force": (2.4 if dropped else 12.0) if closed else 0.0,
        "ee_pos": [0.4, 0.0, ee_z], "obj_pos": [0.4, 0.0, obj_z],
    }


def make_rows(failure):
    return [make_row(i, failure) for i in range(400)]


RETAINED_IDX = [0, 50, 99, 100, 150, 199, 200, 215, 219, 220, 221, 254, 255, 256, 280, 299, 300, 350, 399]


def make_bt(divergence="computed"):
    """Compressed BT (as ``model_dump``) built from every retained index, grouped by subtask."""
    nodes = []
    for name, _ in STAGE_BOUNDS:
        pick = lambda failure: [make_row(i, failure) for i in RETAINED_IDX if stage_of(round(i * 0.02, 2)) == name]
        div = None
        if divergence == "computed":
            div = {
                "first_divergence_timestamp": 5.1 if name == "grasp" else None,
                "max_abs_deltas": {"gripper_force": 12.0 if name in ("grasp", "lift") else 0.0},
            }
        nodes.append({"subtask": name, "success_samples": pick(False), "failure_samples": pick(True),
                      "deterministic_divergence": div})
    return {"schema_version": "1.0", "pair_id": "000", "task": "pick_up_object", "subtasks": nodes}


@pytest.fixture(scope="module")
def traces():
    return trace_from_rows(make_rows(False)), trace_from_rows(make_rows(True))


def bars(ax):
    """Divergence bars only; the subtask band shading is also a patch, so use containers."""
    return [p for c in ax.containers for p in c.patches]


def lines_labelled(ax, label):
    return [ln for ln in ax.lines if ln.get_label() == label]


# --------------------------------------------------------------------------- #
# Traces
# --------------------------------------------------------------------------- #
def test_trace_from_mapping_rows_dataframe_and_json_cells():
    rows = make_rows(True)[:5]
    from_maps = trace_from_rows(rows)
    assert from_maps.t.shape == (5,) and from_maps.features["ee_pos"].shape == (5, 3)
    assert from_maps.series("ee_pos", 2)[0] == pytest.approx(0.2) and from_maps.series("gripper_force")[0] == 0.2

    frame = pd.DataFrame([{**r, "ee_pos": json.dumps(r["ee_pos"]), "obj_pos": json.dumps(r["obj_pos"])} for r in rows])
    from_frame = trace_from_rows(frame)  # vector cells stored as JSON strings, as in the CSVs
    np.testing.assert_allclose(from_frame.features["ee_pos"], from_maps.features["ee_pos"])

    class Row:  # validated-row style: attributes, enum-like subtask
        def __init__(self, d):
            self.__dict__.update(d, subtask=SimpleNamespace(value=d["subtask"]))

    from_objects = trace_from_rows([Row(r) for r in rows])
    assert from_objects.subtask == from_maps.subtask


def test_trace_spans_and_missing_feature_handling():
    t = trace_from_rows(make_rows(True))
    assert [(n, a) for n, a, _ in t.spans()] == [(n, pytest.approx(s)) for n, s in STAGE_BOUNDS]
    assert t.spans()[-1][2] == pytest.approx(7.98)
    partial = trace_from_rows([{k: v for k, v in r.items() if k != "contact_force"} for r in make_rows(True)[:3]])
    assert "contact_force" not in partial.features and "gripper_force" in partial.features
    with pytest.raises(ValueError):
        trace_from_rows([])
    with pytest.raises(ValueError, match="choose a component"):
        t.series("ee_pos")


# --------------------------------------------------------------------------- #
# Telemetry figure
# --------------------------------------------------------------------------- #
def test_figure_structure_axes_labels_and_units(traces):
    fig = plot_pair_telemetry(*traces, bt=make_bt(), injection_time=5.1, title="demo")
    assert isinstance(fig, Figure) and isinstance(fig.canvas, FigureCanvasAgg)  # headless; no pyplot
    assert len(fig.axes) == len(DEFAULT_PANELS) + 1
    assert fig.axes[-1].get_xlabel() == "Time (s)"
    assert all(ax.get_xlabel() == "" for ax in fig.axes[:-1])
    ylabels = [ax.get_ylabel() for ax in fig.axes]
    assert "(N)" in ylabels[0] and "(N)" in ylabels[1] and "(m)" in ylabels[3] and "max |Δ|" in ylabels[-1]
    assert fig._suptitle.get_text() == "demo"
    xlim = fig.axes[0].get_xlim()
    assert all(ax.get_xlim() == xlim for ax in fig.axes)  # one shared time axis


def test_raw_traces_are_plotted_exactly_with_distinct_run_colours(traces):
    success, failure = traces
    fig = plot_pair_telemetry(success, failure)
    ax = fig.axes[0]
    (s_line,) = lines_labelled(ax, "success: gripper force")
    (f_line,) = lines_labelled(ax, "failure: gripper force")
    np.testing.assert_array_equal(s_line.get_xdata(), success.t)
    np.testing.assert_array_equal(f_line.get_ydata(), failure.series("gripper_force"))
    assert f_line.get_ydata().min() == 0.2 and f_line.get_ydata()[-1] == 3.0 and s_line.get_ydata()[-1] == 15.0
    assert s_line.get_color() == C_SUCCESS and f_line.get_color() == C_FAILURE

    # two-series panel: height of end effector and object, line styles differ per series
    h = fig.axes[3]
    ee, obj = lines_labelled(h, "failure: end effector z")[0], lines_labelled(h, "failure: object z")[0]
    assert ee.get_ydata()[-1] == pytest.approx(0.3) and obj.get_ydata()[-1] == pytest.approx(0.05)  # object left behind
    assert ee.get_linestyle() != obj.get_linestyle()
    assert h.get_legend() is not None and len(h.get_legend().get_texts()) == 4


def test_retained_samples_are_drawn_as_markers_at_the_bt_timestamps(traces):
    bt = make_bt()
    fig = plot_pair_telemetry(*traces, bt=bt)
    ax = fig.axes[0]
    (fail_pts,) = lines_labelled(ax, "failure retained samples")
    (succ_pts,) = lines_labelled(ax, "success retained samples")
    expected = sorted(t for n in bt["subtasks"] for t in (r["timestamp"] for r in n["failure_samples"]))
    np.testing.assert_allclose(fail_pts.get_xdata(), expected)
    assert len(expected) == len(RETAINED_IDX) and fail_pts.get_linestyle() == "None" and fail_pts.get_marker() == "o"
    assert fail_pts.get_markerfacecolor() == C_FAILURE and succ_pts.get_markerfacecolor() == "white"  # filled vs hollow
    assert 5.08 in set(np.round(fail_pts.get_xdata(), 2)) and 5.1 in set(np.round(fail_pts.get_xdata(), 2))
    # without a BT there is nothing to mark
    bare = plot_pair_telemetry(*traces).axes[0]
    assert not lines_labelled(bare, "failure retained samples")


def test_subtask_boundaries_on_every_panel_and_names_on_top(traces):
    fig = plot_pair_telemetry(*traces)
    for ax in fig.axes:
        xs = sorted(round(float(ln.get_xdata()[0]), 6) for ln in ax.lines if ln.get_color() == "0.35")
        assert xs == [2.0, 4.0, 6.0]
    names = [t.get_text() for t in fig.axes[0].texts]
    assert names == ["approach", "align", "grasp", "lift"]
    # a success run with different boundaries is drawn separately (dotted, success colour)
    shifted = TelemetryTrace(traces[0].t, tuple(("align" if 1.9 <= t < 2.0 else s) for s, t in zip(traces[0].subtask, traces[0].t)),
                             traces[0].features)
    fig2 = plot_pair_telemetry(shifted, traces[1])
    dotted = [ln for ln in fig2.axes[0].lines if ln.get_label() == "subtask boundary (success run)"]
    assert len(dotted) == 1 and dotted[0].get_xdata()[0] == pytest.approx(1.9) and dotted[0].get_linestyle() == ":"


def test_injection_onset_and_divergence_markers_are_distinct_events(traces):
    fig = plot_pair_telemetry(*traces, bt=make_bt(), injection_time=5.10, predicted_onset=5.12)
    for ax in fig.axes:
        by_color = {ln.get_color(): ln for ln in ax.lines if ln.get_color() in (C_INJECTION, C_ONSET, C_DIVERGENCE)}
        assert set(by_color) == {C_INJECTION, C_ONSET, C_DIVERGENCE}
        assert by_color[C_INJECTION].get_xdata()[0] == 5.10
        assert by_color[C_ONSET].get_xdata()[0] == 5.12
        assert by_color[C_DIVERGENCE].get_xdata()[0] == 5.10  # computed first divergence from the BT
        styles = {ln.get_linestyle() for ln in by_color.values()}
        assert len(styles) == 3  # colour AND line style differ, so they survive greyscale printing
    labels = {ln.get_label() for ln in fig.axes[0].lines}
    assert {"injection time (manifest)", "predicted onset", "first divergence (computed)"} <= labels
    legend_texts = [t.get_text() for leg in fig.legends for t in leg.get_texts()]
    assert {"injection time (manifest)", "predicted onset", "first divergence (computed)",
            "failure retained samples", "success retained samples"} <= set(legend_texts)


def test_optional_markers_are_absent_when_not_supplied(traces):
    fig = plot_pair_telemetry(*traces, bt=make_bt())
    labels = {ln.get_label() for ln in fig.axes[0].lines}
    assert "injection time (manifest)" not in labels and "predicted onset" not in labels


def test_divergence_panel_shows_computed_values_per_subtask(traces):
    fig = plot_pair_telemetry(*traces, bt=make_bt("computed"), divergence_feature="gripper_force")
    ax = fig.axes[-1]
    heights = {round(p.get_x(), 6): p.get_height() for p in bars(ax)}
    assert heights == {0.0: 0.0, 2.0: 0.0, 4.0: 12.0, 6.0: 12.0}
    widths = [p.get_width() for p in bars(ax)]
    assert widths == pytest.approx([2.0, 2.0, 2.0, 1.98])  # each bar spans its subtask
    assert "gripper_force" in ax.get_ylabel() and "(N)" in ax.get_ylabel()
    assert [t.get_text() for t in ax.texts] == ["0 (computed)", "0 (computed)"]


def test_null_divergence_is_labelled_not_computed_and_never_drawn_as_zero(traces):
    ax = plot_pair_telemetry(*traces, bt=make_bt("null")).axes[-1]
    assert bars(ax) == [] and any("not computed" in t.get_text() for t in ax.texts)
    ax = plot_pair_telemetry(*traces).axes[-1]
    assert bars(ax) == [] and any("no behavior tree" in t.get_text() for t in ax.texts)


def test_divergence_feature_absent_from_a_node_draws_no_bar_for_it(traces):
    bt = make_bt("computed")
    ax = plot_pair_telemetry(*traces, bt=bt, divergence_feature="obj_vel").axes[-1]
    assert bars(ax) == []  # no obj_vel deltas anywhere: nothing invented
    assert len(ax.texts) == 4 and all("feature unavailable" in t.get_text() for t in ax.texts)


def test_mixed_uncomputed_and_computed_zero_stages_are_distinguishable(traces):
    bt = make_bt("computed")
    bt["subtasks"][1]["deterministic_divergence"] = None
    ax = plot_pair_telemetry(*traces, bt=bt).axes[-1]
    assert {p.get_x(): p.get_height() for p in bars(ax)} == {0.0: 0.0, 4.0: 12.0, 6.0: 12.0}
    assert any("align:" in t.get_text() and "not computed" in t.get_text() for t in ax.texts)
    assert sum(t.get_text() == "0 (computed)" for t in ax.texts) == 1


def partial_pair(tmp_path, task, prefix_length, *, final_samples=3, computed=False):
    """Actual schema-valid raw CSVs and BT, ending inside the final observed stage."""
    stages = TASK_SUBTASKS[task]
    rows = []
    for stage in stages:
        for _ in range(9):
            rows.append(RawTelemetryRow(
                timestamp=round(len(rows) * 0.02, 8), subtask=stage,
                joint_positions=[0.0] * 6, joint_velocities=[0.0] * 6,
                joint_torques=[0.0] * 6, gripper_state=1.0, gripper_force=10.0,
                ee_pos=[0.0, 0.0, 0.2], ee_quat=[1.0, 0.0, 0.0, 0.0],
                obj_pos=[0.0, 0.0, 0.15], obj_quat=[1.0, 0.0, 0.0, 0.0],
                obj_vel=[0.0, 0.0, 0.0], contact_force=10.0,
            ))
    metadata = MetadataRow(
        pair_id="partial", task=task, success_file="success.csv", failure_file="failure.csv",
        failed_subtask=stages[0], failure_mode="position_error", perturbation_param="offset_m",
        perturbation_value=0.1, seed=723,
    )
    failure = rows[:(prefix_length - 1) * 9 + final_samples]
    write_telemetry_csv(tmp_path / metadata.success_file, rows)
    write_telemetry_csv(tmp_path / metadata.failure_file, failure)
    write_metadata_csv(tmp_path / "metadata.csv", [metadata])
    tree = build_paired_bt(metadata, tmp_path, CompressionConfig(k_uniform_samples=1))
    if computed:
        tree = enrich_paired_bt(tree, load_divergence_config(ROOT / "configs/divergence.yaml"))
    assert PairedBehaviorTree.model_validate_json(tree.model_dump_json()) == tree
    return rows, failure, tree


@pytest.mark.parametrize("task,length", [
    (task, length) for task in Task for length in range(1, len(TASK_SUBTASKS[task]) + 1)
])
@pytest.mark.parametrize("computed", [False, True])
def test_every_valid_failure_prefix_plots_only_observed_markers_and_comparisons(tmp_path, task, length, computed):
    success, failure, tree = partial_pair(tmp_path, task, length, computed=computed)
    fig = plot_pair_telemetry(trace_from_rows(success), trace_from_rows(failure), bt=tree.model_dump(mode="json"))
    top, div_ax = fig.axes[0], fig.axes[-1]
    retained = [row for node in tree.subtasks for row in node.failure_samples]
    (markers,) = lines_labelled(top, "failure retained samples")
    np.testing.assert_array_equal(markers.get_xdata(), [row.timestamp for row in retained])
    assert max(markers.get_xdata()) == failure[-1].timestamp
    (raw_failure,) = lines_labelled(top, "failure: gripper force")
    np.testing.assert_array_equal(raw_failure.get_xdata(), [row.timestamp for row in failure])
    # Zero comparisons are legitimate only for observed stages. Missing suffix
    # nodes have neither bars nor numerical zeros nor first-divergence events.
    assert len(bars(div_ax)) == (length if computed else 0)
    assert sum(t.get_text() == "0 (computed)" for t in div_ax.texts) == (length if computed else 0)
    assert all(p.get_x() + p.get_width() <= failure[-1].timestamp for p in bars(div_ax))
    assert not any(ln.get_color() == C_DIVERGENCE for ax in fig.axes for ln in ax.lines)
    notices = [t.get_text() for t in div_ax.texts if "not observed" in t.get_text()]
    unobserved = [node.subtask.value for node in tree.subtasks[length:]]
    assert bool(notices) == bool(unobserved)
    if unobserved:
        assert "not comparable" in notices[0]
        assert all(name in notices[0] for name in unobserved)
    assert sum("not computed" in t.get_text() for t in div_ax.texts) == (0 if computed else length)


@pytest.mark.parametrize("task", list(Task))
def test_single_observation_has_a_point_comparison_without_invented_time_span(tmp_path, task):
    success, failure, tree = partial_pair(tmp_path, task, 1, final_samples=1, computed=True)
    fig = plot_pair_telemetry(trace_from_rows(success), trace_from_rows(failure), bt=tree.model_dump(mode="json"))
    ax = fig.axes[-1]
    assert bars(ax) == []
    (point,) = [ln for ln in ax.lines if ln.get_label().startswith("single-sample comparison")]
    np.testing.assert_array_equal(point.get_xdata(), [failure[0].timestamp])
    np.testing.assert_array_equal(point.get_ydata(), [0.0])
    assert point.get_linestyle() == "None"
    assert sum(t.get_text() == "0 (computed)" for t in ax.texts) == 1
    assert not any(ln.get_label() == "first divergence (computed)" for ln in ax.lines)


@pytest.mark.parametrize("task", list(Task))
@pytest.mark.parametrize("computed", [False, True])
def test_public_plot_cli_accepts_actual_partial_failure_csv_and_schema_bt(tmp_path, task, computed):
    _, failure, tree = partial_pair(tmp_path, task, 1, computed=computed)
    assert tree.subtasks[1].failure_samples == []
    assert tree.subtasks[0].failure_samples[-1].timestamp == failure[-1].timestamp
    bt_dir = tmp_path / "bt"
    bt_dir.mkdir()
    (bt_dir / "pair_partial_bt.json").write_text(tree.model_dump_json(indent=2))
    output = tmp_path / "plots"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/plot_telemetry.py"), "--data-dir", str(tmp_path),
         "--bt-dir", str(bt_dir), "--output-dir", str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "Traceback" not in result.stderr
    png = output / "telemetry_partial.png"
    assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert png.stat().st_size > 5_000


def test_custom_panels_and_synthetic_note(traces):
    panels = (PanelSpec("Contact", "Force (N)", (Series("contact_force", None, "contact"),)),)
    fig = plot_pair_telemetry(*traces, panels=panels, note="SYNTHETIC: stub predictions")
    assert len(fig.axes) == 2
    assert any(t.get_text() == "SYNTHETIC: stub predictions" for t in fig.texts)


def test_figure_saves_as_a_real_png_headlessly(traces, tmp_path):
    fig = plot_pair_telemetry(*traces, bt=make_bt(), injection_time=5.1, predicted_onset=5.1)
    path = save_figure(fig, tmp_path / "nested" / "pair.png", dpi=60)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 5_000


# --------------------------------------------------------------------------- #
# Evaluation figures
# --------------------------------------------------------------------------- #
def eval_result(backend="rules"):
    mk = lambda mode, variant, status="ok", b=backend: {
        "pair_id": "A", "model_variant": variant, "predicted_failure_mode": mode if status == "ok" else None,
        "predicted_subtask": "grasp" if status == "ok" else None, "explanation": "x", "evidence": [],
        "status": status, "backend": b}
    idx = index_predictions(parse_prediction_lines(json.dumps(r) for r in
                            [mk("inadequate_grip_strength", "baseline_1"), mk(None, "main", "abstain")]), ["A"])
    truth = [TruthRecord("A", "pick_up_object", "grasp", "inadequate_grip_strength")]
    return evaluate(truth, idx, EvalConfig())


def test_confusion_figure_shows_the_counts_and_the_synthetic_banner():
    res = eval_result()
    sl = res["variants"]["baseline_1"]["slices"]["all"]
    fig = plot_confusion_matrix(sl, "baseline_1 / all")
    ax = fig.axes[0]
    image = ax.images[0].get_array()
    labels, columns = sl["confusion"]["labels"], sl["confusion"]["columns"]
    assert image.shape == (len(labels), len(columns))
    assert image[labels.index("inadequate_grip_strength"), columns.index("inadequate_grip_strength")] == 1
    assert image.sum() == 1 and "n=1" in ax.get_title()
    assert [t.get_text() for t in ax.get_yticklabels()] == labels
    assert not any(t.get_text() == "SYNTHETIC" for t in fig.texts)
    assert any(t.get_text() == "SYNTHETIC" for t in plot_confusion_matrix(sl, "x", synthetic=True).texts)


def test_variant_comparison_bars_values_and_synthetic_labels():
    res = eval_result()
    fig = plot_variant_comparison(res)
    ax = fig.axes[0]
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert ticks == ["baseline_1", "main"]
    heights = [round(p.get_height(), 6) for p in bars(ax)]
    assert heights[:2] == [1.0, 0.0]  # failure_mode_accuracy: baseline_1 right, main abstained
    assert not any(t.get_text() == "SYNTHETIC" for t in fig.texts)

    synthetic = plot_variant_comparison(eval_result(backend="stub"))
    assert all("SYNTHETIC" in t.get_text() for t in synthetic.axes[0].get_xticklabels())
    assert any(t.get_text() == "SYNTHETIC" for t in synthetic.texts)


def test_unavailable_metrics_are_labelled_na_not_plotted_as_perfect():
    res = evaluate([], index_predictions(parse_prediction_lines([]), []), EvalConfig(expected_variants=("main",)))
    ax = plot_variant_comparison(res).axes[0]
    assert [round(p.get_height(), 6) for p in bars(ax)] == [0.0] * 4
    assert {t.get_text() for t in ax.texts} == {"n/a"}


# --------------------------------------------------------------------------- #
# plot_telemetry script (shared readers stubbed out)
# --------------------------------------------------------------------------- #
def load_script(name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def script(monkeypatch, tmp_path):
    module = load_script("plot_telemetry")
    row = SimpleNamespace(pair_id="000", task=SimpleNamespace(value="pick_up_object"),
                          success_file="success_000.csv", failure_file="failure_000.csv",
                          failed_subtask=SimpleNamespace(value="grasp"), failure_mode=SimpleNamespace(value="inadequate_grip_strength"))
    monkeypatch.setattr(module, "_read_metadata", lambda p: [row])
    monkeypatch.setattr(module, "_read_telemetry", lambda p: make_rows("failure" in p.name))
    monkeypatch.setattr(module, "_load_bt", lambda p: make_bt())
    bt = tmp_path / "bt"
    bt.mkdir()
    (bt / "pair_000_bt.json").write_text("{}")  # existence only; _load_bt is stubbed
    return module, bt


def test_script_writes_one_png_per_pair(script, tmp_path, capsys):
    module, bt = script
    out = tmp_path / "plots"
    assert module.main(["--data-dir", str(tmp_path), "--bt-dir", str(bt), "--output-dir", str(out)]) == 0
    png = out / "telemetry_000.png"
    assert png.read_bytes()[:4] == b"\x89PNG" and str(png) in capsys.readouterr().out


def test_script_adds_injection_and_predicted_onset_markers(script, tmp_path, monkeypatch):
    module, bt = script
    seen = {}
    real = module.plot_pair_telemetry
    monkeypatch.setattr(module, "plot_pair_telemetry", lambda *a, **k: seen.update(k) or real(*a, **k))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"pairs": {"000": {"injection_timestamp": 5.1}}}))
    preds = tmp_path / "p.jsonl"
    write_predictions(preds, [{
        "pair_id": "000", "model_variant": "baseline_1", "predicted_failure_mode": "inadequate_grip_strength",
        "predicted_subtask": "grasp", "explanation": "x", "status": "ok", "backend": "stub",
        "evidence": [{"subtask": "grasp", "timestamp": 5.12, "feature": "gripper_force", "value": 3.0}]}])
    args = ["--data-dir", str(tmp_path), "--bt-dir", str(bt), "--output-dir", str(tmp_path / "o"),
            "--manifest", str(manifest), "--predictions", str(preds)]
    assert module.main(args) == 0
    assert seen["injection_time"] == 5.1 and seen["predicted_onset"] == 5.12
    assert "injected inadequate_grip_strength in grasp" in seen["title"]
    assert "SYNTHETIC" in seen["note"]  # stub predictions are labelled on the figure


def test_script_still_plots_raw_traces_when_the_bt_is_missing(script, tmp_path):
    module, bt = script
    (bt / "pair_000_bt.json").unlink()
    out = tmp_path / "o"
    assert module.main(["--data-dir", str(tmp_path), "--bt-dir", str(bt), "--output-dir", str(out)]) == 0
    assert (out / "telemetry_000.png").is_file()


def test_script_rejects_unknown_pair_ids(script, tmp_path, capsys):
    module, bt = script
    assert module.main(["--data-dir", str(tmp_path), "--bt-dir", str(bt), "--output-dir", str(tmp_path / "o"),
                        "--pair-id", "999"]) == 2
    assert "999" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


# --------------------------------------------------------------------------- #
# Partial (early-terminated) failure traces: hatched unobserved suffix bands
# (Track 4 regression coverage merged with single-sample / prefix tests above)
# --------------------------------------------------------------------------- #
def make_partial_bt(unobserved=("lift",), divergence="computed"):
    """``make_bt`` with the named trailing subtasks never observed in the failure run."""
    bt = make_bt(divergence)
    for node in bt["subtasks"]:
        if node["subtask"] in unobserved:
            node.update(failure_samples=[], deterministic_divergence=None,
                        failure_observation_status="not_observed", divergence_status="not_comparable")
    return bt


def partial_traces(n_failure_rows=300):
    """Failure run stops before 6.00 s (so ``lift`` is unobserved); the success run is complete."""
    return trace_from_rows(make_rows(False)), trace_from_rows(make_rows(True)[:n_failure_rows])


def hatched(ax):
    return [p for p in ax.patches if p.get_hatch()]


def x_extent(patch):
    verts = patch.get_path().transformed(patch.get_patch_transform()).vertices
    return float(verts[:, 0].min()), float(verts[:, 0].max())


def test_divergence_nodes_skip_unobserved_subtasks_without_inventing_values():
    nodes = _divergence_nodes(make_partial_bt())
    assert [(n["subtask"], n["observed"]) for n in nodes] == [
        ("approach", True), ("align", True), ("grasp", True), ("lift", False)]
    lift = nodes[-1]
    assert lift["start"] is None and lift["end"] is None and lift["divergence"] is None
    assert lift["status"] == "not_comparable"
    grasp = nodes[2]  # the last observed node ends at its own final sample, not at a later stage
    assert grasp["start"] == pytest.approx(4.0) and grasp["end"] == pytest.approx(5.98)
    assert nodes[0]["end"] == pytest.approx(nodes[1]["start"])


def test_divergence_nodes_handle_several_unobserved_stages_and_dicts_without_status_fields():
    nodes = _divergence_nodes(make_partial_bt(unobserved=("grasp", "lift")))
    assert [n["observed"] for n in nodes] == [True, True, False, False]
    align = nodes[1]  # now the last observed stage: it ends at its own final sample, not at a later stage
    assert align["start"] == pytest.approx(2.0) and align["end"] == pytest.approx(3.98)
    assert all(n["start"] is None and n["status"] == "not_comparable" for n in nodes[2:])
    assert _divergence_nodes(None) == [] and _divergence_nodes({}) == []


def test_partial_trace_figure_builds_and_draws_no_bar_for_the_unobserved_stage():
    success, failure = partial_traces()
    fig = plot_pair_telemetry(success, failure, bt=make_partial_bt(), divergence_feature="gripper_force")
    ax = fig.axes[-1]
    heights = {round(p.get_x(), 6): p.get_height() for p in bars(ax)}
    assert heights == {0.0: 0.0, 2.0: 0.0, 4.0: 12.0}  # no bar at 6.0: lift is not comparable, never zero
    assert not any("not computed" in t.get_text() for t in ax.texts)


def test_unobserved_band_is_hatched_on_every_panel_and_spans_trace_end_to_success_end():
    success, failure = partial_traces()
    fig = plot_pair_telemetry(success, failure, bt=make_partial_bt())
    for ax in fig.axes:
        spans = [x_extent(p) for p in hatched(ax)]
        assert len(spans) == 1, ax.get_title()
        assert spans[0] == pytest.approx((5.98, 7.98))
    top_texts = [t.get_text() for t in fig.axes[0].texts]
    assert "lift\n(not observed)" in top_texts
    assert any("not comparable" in t.get_text() for t in fig.axes[-1].texts)
    legend_labels = [t.get_text() for t in fig.legends[0].get_texts()]
    assert "failure trace ended (not observed)" in legend_labels


def test_full_traces_have_no_unobserved_band_or_label(traces):
    fig = plot_pair_telemetry(*traces, bt=make_bt())
    assert all(not hatched(ax) for ax in fig.axes)
    assert not any("not observed" in t.get_text() for ax in fig.axes for t in ax.texts)


def test_several_unobserved_stages_are_named_together():
    success, failure = partial_traces(200)  # failure stops at 3.98 s, inside align
    bt = make_partial_bt(unobserved=("grasp", "lift"))
    fig = plot_pair_telemetry(success, failure, bt=bt)
    assert "grasp, lift\n(not observed)" in [t.get_text() for t in fig.axes[0].texts]
    assert [x_extent(p) for p in hatched(fig.axes[-1])] == [pytest.approx((3.98, 7.98))]


def test_unobserved_band_is_skipped_when_it_would_have_no_width():
    success = trace_from_rows(make_rows(False)[:100])      # success run stops at 1.98 s ...
    failure = trace_from_rows(make_rows(True)[:100])       # ... exactly where the failure run stops
    fig = plot_pair_telemetry(success, failure, bt=make_partial_bt(unobserved=("lift",)))
    assert all(not hatched(ax) for ax in fig.axes)  # nothing to hatch, and no exception


def test_observed_but_uncomputed_stage_is_labelled_not_drawn_as_zero_next_to_computed_ones():
    success, failure = partial_traces()
    bt = make_partial_bt()
    bt["subtasks"][1]["deterministic_divergence"] = None  # align: observed, divergence still uncomputed
    ax = plot_pair_telemetry(success, failure, bt=bt, divergence_feature="gripper_force").axes[-1]
    heights = {round(p.get_x(), 6): p.get_height() for p in bars(ax)}
    assert heights == {0.0: 0.0, 4.0: 12.0}  # no bar for align (2.0)
    assert sum("not computed" in t.get_text() for t in ax.texts) == 1


def test_partial_trace_figure_saves_as_a_png(tmp_path):
    success, failure = partial_traces()
    path = save_figure(plot_pair_telemetry(success, failure, bt=make_partial_bt(), injection_time=5.1,
                                           predicted_onset=5.12), tmp_path / "partial.png", dpi=60)
    assert path.read_bytes()[:4] == b"\x89PNG" and path.stat().st_size > 1000


def test_plot_script_handles_a_real_partial_trace_through_the_real_parser(tmp_path, capsys):
    """Real loaders, no stubs: truncated failure CSV -> parse_dataset -> BT with an unobserved suffix -> PNG."""
    sample = ROOT / "data" / "sample"
    data = tmp_path / "data"
    data.mkdir()
    (data / "metadata.csv").write_bytes((sample / "metadata.csv").read_bytes())
    (data / "success_000.csv").write_bytes((sample / "success_000.csv").read_bytes())
    failure = pd.read_csv(sample / "failure_000.csv")
    failure[failure["subtask"] != "lift"].to_csv(data / "failure_000.csv", index=False)

    bt_dir = tmp_path / "bt"
    assert load_script("parse_dataset").main(["--metadata", str(data / "metadata.csv"), "--data-dir", str(data),
                                              "--output-dir", str(bt_dir)]) == 0
    tree = json.loads((bt_dir / "pair_000_bt.json").read_text())
    assert [n["failure_observation_status"] for n in tree["subtasks"]] == ["observed"] * 3 + ["not_observed"]

    out = tmp_path / "plots"
    assert load_script("plot_telemetry").main(["--data-dir", str(data), "--bt-dir", str(bt_dir),
                                               "--output-dir", str(out)]) == 0
    png = out / "telemetry_000.png"
    assert png.read_bytes()[:4] == b"\x89PNG" and png.stat().st_size > 5000
