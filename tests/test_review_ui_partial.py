"""Execute the actual browser download function with a minimal Node DOM shim."""

import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("review_ui_partial", ROOT / "scripts/render_review_ui.py")
UI = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(UI)


def test_partial_download_exports_only_actual_completed_decisions():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node runtime needed to execute browser download function")
    items = [{"item_id": f"P{i}", "item_sha256": "a" * 64, "task": "pick_up_object",
              "messages": [], "candidates": []} for i in range(1, 6)]
    page = UI._render_preference_html("r1", "packet", items, {item["item_id"]: {} for item in items})
    assert 'onclick="downloadJsonl(true)">Download completed items (partial)' in page
    script = re.search(r"<script>(.*?)</script>", page, re.S).group(1)
    # Keep the actual generated constants and download function; rendering and
    # localStorage are irrelevant to the JSONL export contract under test.
    constants = script[:script.index("try {")]
    function = script[script.index("function downloadJsonl("):script.rindex("render();")]
    harness = """
const alerts = [], downloads = [];
globalThis.alert = value => alerts.push(value);
globalThis.Blob = class { constructor(parts) { this.text = parts.join(''); } };
globalThis.URL = {createObjectURL: blob => blob.text};
globalThis.document = {
  getElementById: () => ({value: 'reviewer'}),
  createElement: () => ({click() {downloads.push({filename: this.download, text: this.href});}})
};
""" + constants + function + """
downloadJsonl(true);
if (downloads.length !== 0 || !alerts[0].includes('No completed')) throw Error('empty partial accepted');
state.P1 = {decision:'prefer', chosen_candidate_id:'C1', rejected_candidate_id:'C2', rationale:'Grounded first response.', reviewed_at:'2026-11-21T12:00:00Z'};
state.P2 = {decision:'tie', rationale:'Both express the same uncertainty.', reviewed_at:'2026-11-21T12:00:01Z'};
state.P3 = {decision:'skip', rationale:'I cannot assess this observation.', reviewed_at:'2026-11-21T12:00:02Z'};
state.P4 = {decision:'prefer', rationale:'   '};
// P5 is untouched. A partial export may not manufacture a skip for either.
downloadJsonl(true);
const partial = downloads[0];
const rows = partial.text.trim().split('\\n').map(JSON.parse);
if (rows.length !== 3 || rows.map(row=>row.item_id).join() !== 'P1,P2,P3') throw Error('partial coverage wrong');
if (rows.map(row=>row.decision).join() !== 'prefer,tie,skip') throw Error('actual tie/skip lost');
if (!partial.filename.endsWith('_partial.jsonl')) throw Error('partial filename ambiguous');
downloadJsonl();
if (downloads.length !== 1 || !alerts.at(-1).includes('Incomplete item: P4')) throw Error('full export accepted incomplete');
state.P4 = {decision:'tie', rationale:'Actual completed fourth review.'};
state.P5 = {decision:'skip', rationale:'Actual completed fifth review.'};
downloadJsonl();
if (downloads.length !== 2 || downloads[1].text.trim().split('\\n').length !== 5) throw Error('full export failed');
if (downloads[1].filename !== 'decisions_reviewer.jsonl') throw Error('full filename changed');
console.log(JSON.stringify({partial: rows.length, full: 5}));
"""
    result = subprocess.run([node, "-e", harness], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"partial": 3, "full": 5}
