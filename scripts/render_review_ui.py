#!/usr/bin/env python
"""Render blinded human-review workbooks from verified packet reviewer files only."""

from __future__ import annotations

import argparse
import html
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Mapping, Sequence

from telemetry_reasoning.eval.review import SCORES, digest, loads, read_jsonl, verify_packet
from telemetry_reasoning.models.prompt_serialization import expand_view

FORBIDDEN_UNBLINDED_KEYS = frozenset({
    "pair_id", "model_variant", "baseline_1", "baseline_2", "baseline_3",
    "proposal_id", "prediction_file", "run_file", "source",
})


def _extract_payload(user_content: str) -> dict[str, Any] | None:
    start = user_content.find("{")
    end = user_content.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        raw = loads(user_content[start:end + 1])
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("serialization") == "telemetry_columnar_v1" or "rows" in str(raw)[:200]:
        try:
            return expand_view(raw)
        except Exception:
            return raw
    return raw


def _summarize_observations(
    obs: Mapping[str, Any] | None,
    cited_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not isinstance(obs, dict):
        return {"overall_goal": None, "subtasks": [], "divergences": [], "cited_rows": []}
    if obs.get("serialization") == "telemetry_columnar_v1":
        try:
            obs = expand_view(dict(obs))
        except Exception:
            pass
    subtasks = []
    cited_timestamps: set[tuple[str, float]] = set()
    for ev in cited_items:
        ts = ev.get("timestamp")
        if isinstance(ts, (int, float)) and not isinstance(ts, bool):
            cited_timestamps.add((ev.get("subtask"), float(ts)))

    sub_list = obs.get("subtasks") or []
    divergences = []
    cited_rows = []
    for st in sub_list:
        if not isinstance(st, dict):
            continue
        name = st.get("subtask") or st.get("name") or "?"
        subtasks.append({
            "subtask": name,
            "failure_observation_status": st.get("failure_observation_status") or st.get("status"),
            "failure_segment_end": st.get("failure_segment_end") or st.get("duration_s"),
            "divergence_status": st.get("divergence_status"),
            "metadata": st.get("metadata"),
        })
        div = st.get("deterministic_divergence") or st.get("divergence")
        if isinstance(div, dict) and div:
            divergences.append({"subtask": name, **div})
        for sample_key in ("failure_samples", "samples"):
            for sample in st.get(sample_key) or []:
                if not isinstance(sample, dict):
                    continue
                t_val = sample.get("timestamp")
                if isinstance(t_val, (int, float)) and (name, float(t_val)) in cited_timestamps:
                    cited_rows.append({"subtask": name, "stream": sample_key, **sample})
    if not divergences and isinstance(obs.get("divergence"), dict):
        divergences.append(obs["divergence"])
    return {
        "overall_goal": obs.get("overall_goal"),
        "subtasks": subtasks,
        "divergences": divergences[:6],
        "cited_rows": cited_rows[:40],
    }


def _scan_for_leaks(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_UNBLINDED_KEYS:
                raise ValueError(f"blindness violation: forbidden unblinded key {k!r} found at {path}")
            _scan_for_leaks(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_for_leaks(item, f"{path}[{idx}]")


def _assign_reviewer_cohorts(
    items: Sequence[dict[str, Any]],
    reviewers: Sequence[str] | None,
    overlap_count: int,
    seed: int,
    min_raters: int = 1,
) -> list[tuple[str, list[dict[str, Any]]]]:
    if not reviewers:
        return [("all", list(items))]
    if len(set(reviewers)) != len(reviewers) or any(not r.strip() or not re.fullmatch(r"[A-Za-z0-9._-]+", r) for r in reviewers):
        raise ValueError("reviewer IDs must be unique nonempty safe identifiers [A-Za-z0-9._-]+")
    if type(min_raters) is not int or not 1 <= min_raters <= len(reviewers):
        raise ValueError("reviewer allocation cannot meet packet min_raters")
    if overlap_count < 0 or overlap_count > len(items):
        raise ValueError("overlap_count must be between 0 and total item count")
    indices = list(range(len(items)))
    rng = random.Random(seed)
    shared_idx = sorted(rng.sample(indices, overlap_count)) if overlap_count else []
    shared_set = set(shared_idx)
    remaining_idx = [i for i in indices if i not in shared_set]
    n_rev = len(reviewers)
    buckets: list[list[int]] = [list(shared_idx) for _ in range(n_rev)]
    for pos, idx in enumerate(remaining_idx):
        for offset in range(min_raters):
            buckets[(pos * min_raters + offset) % n_rev].append(idx)
    return [(rev, [items[i] for i in sorted(b)]) for rev, b in zip(reviewers, buckets)]


def _render_preference_html(
    reviewer: str,
    packet_id: str,
    items: Sequence[dict[str, Any]],
    template_by_id: Mapping[str, dict[str, Any]],
) -> str:
    cards_data = []
    for item in items:
        iid = item["item_id"]
        msgs = item.get("messages") or []
        user_text = msgs[1]["content"] if len(msgs) > 1 and isinstance(msgs[1], dict) else ""
        payload = _extract_payload(user_text)
        cands = item.get("candidates") or []
        all_ev = [
            ev
            for c in cands
            for ev in (c.get("response") or {}).get("evidence", [])
            if isinstance(ev, dict)
        ]
        summary = _summarize_observations(payload, all_ev)
        tmpl = template_by_id[iid]
        cards_data.append({
            "item_id": iid,
            "item_sha256": item["item_sha256"],
            "packet_id": packet_id,
            "task": item["task"],
            "review_mode": item.get("review_mode", "comparison"),
            "template_extra": {
                k: tmpl[k] for k in tmpl
                if k not in ("item_id", "item_sha256", "packet_id", "annotation_id", "reviewer_id",
                             "reviewed_at", "decision", "chosen_candidate_id", "rejected_candidate_id",
                             "chosen_response", "rejected_response", "rationale")
            },
            "summary": summary,
            "raw_payload_pretty": json.dumps(payload, indent=2, ensure_ascii=False) if payload else user_text,
            "exact_messages_pretty": json.dumps(msgs, indent=2, ensure_ascii=False),
            "candidates": cands,
            "reference_failure_mode": item.get("reference_failure_mode"),
            "reference_failed_subtask": item.get("reference_failed_subtask"),
        })

    payload_json = json.dumps(cards_data, ensure_ascii=False).replace("</", "<\\/")
    correction_js = Path(__file__).with_name("review_corrections.js").read_text(encoding="utf-8")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Blinded Preference Review — {html.escape(reviewer)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 20px auto; max-width: 1180px; color: #1b1f23; background: #f6f8fa; }}
  .topbar {{ position: sticky; top: 0; background: #fff; border: 1px solid #d0d7de; padding: 12px 16px; border-radius: 8px; display: flex; gap: 16px; align-items: center; justify-content: space-between; z-index: 10; box-shadow: 0 2px 6px rgba(0,0,0,0.06); }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-top: 16px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; background: #ddf4ff; color: #0969da; }}
  .badge.abstain {{ background: #fff8c5; color: #9a6700; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 10px; }}
  .cand {{ border: 1px solid #d0d7de; border-radius: 6px; padding: 12px; background: #fafbfc; }}
  pre {{ background: #f1f4f8; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; max-height: 260px; }}
  button {{ cursor: pointer; padding: 8px 14px; border-radius: 6px; border: 1px solid #d0d7de; background: #fff; font-weight: 600; }}
  button.primary {{ background: #1f883d; color: #fff; border-color: #1f883d; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }}
  .controls label.btn {{ display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px; border: 1px solid #d0d7de; border-radius: 6px; cursor: pointer; background: #fff; }}
  .controls input[type="radio"]:checked + span {{ font-weight: 700; color: #0969da; }}
  textarea {{ width: 100%; min-height: 54px; margin-top: 8px; padding: 8px; border-radius: 6px; border: 1px solid #d0d7de; font-family: inherit; }}
  .correction textarea {{ min-height: 160px; box-sizing: border-box; font-family: monospace; }}
  @media (max-width: 750px) {{ .grid {{ grid-template-columns: 1fr; }} .topbar {{ position: static; flex-wrap: wrap; }} }}
</style>
</head>
<body>
<div class="topbar">
  <div>
    <strong>Blinded Preference Review</strong> · Reviewer:
    <input id="reviewerId" value="{html.escape(reviewer)}" style="padding:4px 8px;border:1px solid #d0d7de;border-radius:4px;">
    <span id="progress" style="margin-left:12px;font-weight:600;">0 / {len(cards_data)} done</span>
  </div>
  <div>
    <button class="primary" onclick="downloadJsonl()">Download decisions_{html.escape(reviewer)}.jsonl</button>
    <button onclick="downloadJsonl(true)">Download completed items (partial)</button>
  </div>
</div>
<div id="cards"></div>
<script>
const ITEMS = {payload_json};
const state = {{}};
const storeKey = "pref_review_" + "{html.escape(packet_id[:12])}" + "_" + "{html.escape(reviewer)}";
try {{ Object.assign(state, JSON.parse(localStorage.getItem(storeKey) || "{{}}")); }} catch (e) {{}}
function saveLocal() {{ try {{ localStorage.setItem(storeKey, JSON.stringify(state)); }} catch (e) {{}} updateProgress(); }}
function updateProgress() {{
  const done = ITEMS.filter(it => state[it.item_id] && state[it.item_id].decision && (state[it.item_id].rationale || "").trim().length > 0).length;
  document.getElementById("progress").textContent = done + " / " + ITEMS.length + " done";
}}
function setDecision(itemId, decision, chosen, rejected) {{
  state[itemId] = state[itemId] || {{ rationale: "" }};
  state[itemId].decision = decision;
  state[itemId].chosen_candidate_id = chosen;
  state[itemId].rejected_candidate_id = rejected;
  state[itemId].chosen_response = null;
  state[itemId].rejected_response = null;
  state[itemId].correction_applied = false;
  const correctionStatus = document.getElementById(itemId + "_correction_status");
  if (correctionStatus) correctionStatus.textContent = "No correction ordering applied.";
  state[itemId].reviewed_at = new Date().toISOString();
  saveLocal();
}}
function setRationale(itemId, text) {{
  state[itemId] = state[itemId] || {{}};
  state[itemId].rationale = text;
  if (!state[itemId].reviewed_at) state[itemId].reviewed_at = new Date().toISOString();
  saveLocal();
}}
function esc(s) {{ return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}
function render() {{
  const root = document.getElementById("cards");
  root.innerHTML = ITEMS.map((it, idx) => {{
    const st = state[it.item_id] || {{}};
    const candsHtml = it.candidates.map(c => {{
      const r = c.response || {{}};
      const badgeCls = r.status === "abstain" ? "badge abstain" : "badge";
      return `<div class="cand">
        <div><strong>${{esc(c.candidate_id)}}</strong> <span class="${{badgeCls}}">${{esc(r.status)}}</span></div>
        <p style="margin:6px 0;"><strong>Mode:</strong> ${{esc(r.predicted_failure_mode)}} · <strong>Subtask:</strong> ${{esc(r.predicted_subtask)}}</p>
        <p>${{esc(r.explanation)}}</p>
        <pre>${{esc(JSON.stringify(r.evidence || [], null, 2))}}</pre>
      </div>`;
    }}).join("");
    const choicesHtml = it.candidates.flatMap(a => it.candidates.filter(b => b.candidate_id !== a.candidate_id).map(b => {{
      const checked = st.decision === "prefer" && st.chosen_candidate_id === a.candidate_id && st.rejected_candidate_id === b.candidate_id;
      return `<label class="btn"><input type="radio" name="dec_${{it.item_id}}" ${{checked?"checked":""}} onclick="setDecision('${{it.item_id}}','prefer','${{a.candidate_id}}','${{b.candidate_id}}')"><span>Prefer ${{esc(a.candidate_id)}} over ${{esc(b.candidate_id)}}</span></label>`;
    }})).join("");
    const dec = st.decision || "";
    return `<div class="card">
      <div><strong>${{idx + 1}}. ${{esc(it.item_id)}}</strong> <span class="badge">${{esc(it.task)}}</span></div>
      <p style="margin:6px 0;"><strong>Goal:</strong> ${{esc(it.summary.overall_goal || "See observations below")}}</p>
      ${{it.reference_failure_mode ? `<p><strong>Dataset reference:</strong> ${{esc(it.reference_failure_mode)}} @ ${{esc(it.reference_failed_subtask)}}. Assess explanation support separately from this recorded label.</p>` : ""}}
      <details open><summary><strong>Subtasks, Divergence &amp; Cited Telemetry Samples</strong></summary>
        <pre>${{esc(JSON.stringify({{subtasks: it.summary.subtasks, divergences: it.summary.divergences, cited_rows: it.summary.cited_rows}}, null, 2))}}</pre>
      </details>
      <details><summary>Full Verbatim Telemetry Payload</summary><pre>${{esc(it.raw_payload_pretty)}}</pre></details>
      <details><summary>Exact Model Messages (system and user)</summary><pre>${{esc(it.exact_messages_pretty)}}</pre></details>
      <div class="grid">${{candsHtml}}</div>
      <div class="controls">
        ${{choicesHtml}}
        <label class="btn"><input type="radio" name="dec_${{it.item_id}}" ${{dec==="tie"?"checked":""}} onclick="setDecision('${{it.item_id}}','tie',null,null)"><span>${{it.review_mode === "correction" ? "No change needed / no strict preference" : "Tie"}}</span></label>
        <label class="btn"><input type="radio" name="dec_${{it.item_id}}" ${{dec==="skip"?"checked":""}} onclick="setDecision('${{it.item_id}}','skip',null,null)"><span>Skip</span></label>
        <label class="btn"><input type="radio" name="dec_${{it.item_id}}" ${{dec==="disputed"?"checked":""}} onclick="setDecision('${{it.item_id}}','disputed',null,null)"><span>Needs adjudication</span></label>
      </div>
      ${{correctionEditor(it, st)}}
      <textarea placeholder="Brief grounded rationale (required)..." oninput="setRationale('${{it.item_id}}', this.value)">${{esc(st.rationale || "")}}</textarea>
    </div>`;
  }}).join("");
  updateProgress();
}}
{correction_js}
function downloadJsonl(partial = false) {{
  const rev = document.getElementById("reviewerId").value.trim() || "{html.escape(reviewer)}";
  const lines = [];
  for (const it of ITEMS) {{
    const st = state[it.item_id];
    if (!st || !st.decision || !(st.rationale || "").trim()) {{
      if (partial) continue;
      alert("Incomplete item: " + it.item_id + ". Choose a decision and enter a rationale for all items.");
      return;
    }}
    lines.push(JSON.stringify({{
      ...it.template_extra,
      packet_id: it.packet_id,
      item_id: it.item_id,
      item_sha256: it.item_sha256,
      annotation_id: rev + "-" + it.item_id + "-" + it.item_sha256.slice(0, 8),
      reviewer_id: rev,
      reviewed_at: st.reviewed_at || new Date().toISOString(),
      decision: st.decision,
      chosen_candidate_id: st.chosen_candidate_id ?? null,
      rejected_candidate_id: st.rejected_candidate_id ?? null,
      chosen_response: st.chosen_response ?? null,
      rejected_response: st.rejected_response ?? null,
      rationale: st.rationale.trim(),
    }}));
  }}
  if (!lines.length) {{
    alert("No completed items to download. Choose a decision and enter a rationale for at least one item.");
    return;
  }}
  const blob = new Blob([lines.join("\\n") + "\\n"], {{type: "application/x-ndjson"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "decisions_" + rev + (partial ? "_partial" : "") + ".jsonl";
  a.click();
}}
render();
</script>
</body>
</html>
"""


def _render_explanation_html(
    reviewer: str,
    packet_id: str,
    items: Sequence[dict[str, Any]],
) -> str:
    cards_data = []
    for item in items:
        ev = item.get("evidence") or []
        na = ["causal_support"] if item["status"] == "abstain" else ["abstention_appropriateness"]
        if not ev:
            na.append("evidence_support")
        summary = _summarize_observations(item.get("observations"), ev)
        cards_data.append({
            "item_id": item["item_id"],
            "item_sha256": item["item_sha256"],
            "packet_id": packet_id,
            "task": item["task"],
            "status": item["status"],
            "reference_failure_mode": item["reference_failure_mode"],
            "reference_failed_subtask": item["reference_failed_subtask"],
            "predicted_failure_mode": item.get("predicted_failure_mode"),
            "predicted_subtask": item.get("predicted_subtask"),
            "explanation": item.get("explanation"),
            "evidence": ev,
            "expected_na": na,
            "summary": summary,
            "raw_obs": json.dumps(item.get("observations"), indent=2, ensure_ascii=False),
            "model_context": json.dumps(item.get("model_input_messages"), indent=2, ensure_ascii=False)
                if item.get("model_input_messages") is not None else None,
        })
    payload_json = json.dumps(cards_data, ensure_ascii=False).replace("</", "<\\/")
    score_names_json = json.dumps(list(SCORES))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Blinded Explanation Rubric — {html.escape(reviewer)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 20px auto; max-width: 1100px; color: #1b1f23; background: #f6f8fa; }}
  .topbar {{ position: sticky; top: 0; background: #fff; border: 1px solid #d0d7de; padding: 12px 16px; border-radius: 8px; display: flex; justify-content: space-between; align-items: center; z-index: 10; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-top: 16px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; background: #ddf4ff; color: #0969da; }}
  .badge.abstain {{ background: #fff8c5; color: #9a6700; }}
  .score-row {{ display: flex; align-items: center; gap: 10px; margin: 6px 0; }}
  .score-row span.label {{ width: 230px; font-weight: 600; font-size: 13px; }}
  pre {{ background: #f1f4f8; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; max-height: 240px; }}
  button.primary {{ background: #1f883d; color: #fff; border: 1px solid #1f883d; padding: 8px 14px; border-radius: 6px; font-weight: 600; cursor: pointer; }}
  textarea {{ width: 100%; min-height: 46px; margin-top: 8px; padding: 6px; border: 1px solid #d0d7de; border-radius: 6px; }}
</style>
</head>
<body>
<div class="topbar">
  <div>
    <strong>Blinded Explanation Review</strong> · All scores: 1 = worst, 5 = best (including absence of unsupported claims). · Reviewer:
    <input id="reviewerId" value="{html.escape(reviewer)}" style="padding:4px 8px;border:1px solid #d0d7de;border-radius:4px;">
    <span id="progress" style="margin-left:12px;font-weight:600;">0 / {len(cards_data)} done</span>
  </div>
  <button class="primary" onclick="downloadJsonl()">Download ratings_{html.escape(reviewer)}.jsonl</button>
</div>
<div id="cards"></div>
<script>
const ITEMS = {payload_json};
const SCORES = {score_names_json};
const NA_REASONS = {{
  causal_support: "No causal diagnosis is asserted (abstention).",
  evidence_support: "No evidence items were cited.",
  abstention_appropriateness: "Model supplied an active failure diagnosis."
}};
const state = {{}};
function esc(s) {{ return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c])); }}
function updateProgress() {{
  const done = ITEMS.filter(it => {{
    const st = state[it.item_id];
    if (!st) return false;
    return SCORES.every(s => it.expected_na.includes(s) || (st.scores && st.scores[s] != null));
  }}).length;
  document.getElementById("progress").textContent = done + " / " + ITEMS.length + " done";
}}
function setScore(iid, metric, val) {{
  state[iid] = state[iid] || {{ scores: {{}}, notes: "" }};
  state[iid].scores[metric] = val;
  state[iid].reviewed_at = new Date().toISOString();
  updateProgress();
}}
function setNotes(iid, txt) {{
  state[iid] = state[iid] || {{ scores: {{}}, notes: "" }};
  state[iid].notes = txt;
}}
function render() {{
  document.getElementById("cards").innerHTML = ITEMS.map((it, idx) => {{
    const badgeCls = it.status === "abstain" ? "badge abstain" : "badge";
    const scoresHtml = SCORES.map(s => {{
      if (it.expected_na.includes(s)) {{
        return `<div class="score-row"><span class="label">${{esc(s)}}</span> <em>N/A (${{esc(NA_REASONS[s])}})</em></div>`;
      }}
      const radios = [1,2,3,4,5].map(v => `<label><input type="radio" name="r_${{it.item_id}}_${{s}}" onclick="setScore('${{it.item_id}}','${{s}}',${{v}})"> ${{v}}</label>`).join(" ");
      return `<div class="score-row"><span class="label">${{esc(s)}}</span> ${{radios}}</div>`;
    }}).join("");
    return `<div class="card">
      <div><strong>${{idx+1}}. ${{esc(it.item_id)}}</strong> <span class="badge">${{esc(it.task)}}</span> <span class="${{badgeCls}}">${{esc(it.status)}}</span></div>
      <p><strong>Dataset reference:</strong> ${{esc(it.reference_failure_mode)}} @ ${{esc(it.reference_failed_subtask)}}. Judge explanation support separately from this recorded label.</p>
      <p><strong>Model prediction:</strong> ${{esc(it.predicted_failure_mode)}} @ ${{esc(it.predicted_subtask)}}</p>
      ${{it.model_context ? `<details><summary>Exact input supplied to the model (including paired context)</summary><pre>${{esc(it.model_context)}}</pre></details>` : ""}}
      <p><strong>Explanation:</strong> ${{esc(it.explanation)}}</p>
      <details><summary>Cited Evidence (${{it.evidence.length}}) &amp; Observation Summary</summary><pre>${{esc(JSON.stringify({{evidence: it.evidence, summary: it.summary}}, null, 2))}}</pre></details>
      <details><summary>Full Observations</summary><pre>${{esc(it.raw_obs)}}</pre></details>
      <div style="margin-top:10px;">${{scoresHtml}}</div>
      <textarea placeholder="Optional reviewer notes..." oninput="setNotes('${{it.item_id}}', this.value)"></textarea>
    </div>`;
  }}).join("");
}}
function downloadJsonl() {{
  const rev = document.getElementById("reviewerId").value.trim() || "{html.escape(reviewer)}";
  const lines = [];
  for (const it of ITEMS) {{
    const st = state[it.item_id] || {{ scores: {{}}, notes: "" }};
    const scores = {{}};
    const notApplicable = {{}};
    for (const s of SCORES) {{
      if (it.expected_na.includes(s)) {{
        scores[s] = null;
        notApplicable[s] = NA_REASONS[s];
      }} else if (st.scores && st.scores[s] != null) {{
        scores[s] = st.scores[s];
      }} else {{
        alert("Incomplete score on " + it.item_id + ": " + s);
        return;
      }}
    }}
    lines.push(JSON.stringify({{
      annotation_id: rev + "-" + it.item_id + "-" + it.item_sha256.slice(0, 8),
      item_id: it.item_id,
      item_sha256: it.item_sha256,
      packet_id: it.packet_id,
      reviewer_id: rev,
      reviewed_at: st.reviewed_at || new Date().toISOString(),
      scores: scores,
      not_applicable: notApplicable,
      notes: (st.notes || "").trim(),
    }}));
  }}
  const blob = new Blob([lines.join("\\n") + "\\n"], {{type: "application/x-ndjson"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "ratings_" + rev + ".jsonl";
  a.click();
}}
render();
</script>
</body>
</html>
"""


def _render_markdown(reviewer: str, kind: str, items: Sequence[dict[str, Any]]) -> str:
    lines = [f"# Blinded {kind.replace('_', ' ').title()} Workbook — `{reviewer}`", ""]
    for idx, item in enumerate(items, 1):
        lines.append(f"## {idx}. `{item['item_id']}` (`{item['task']}`)")
        if kind == "preference_review":
            msgs = item.get("messages") or []
            payload = _extract_payload(msgs[1]["content"] if len(msgs) > 1 else "")
            ev = [e for c in item["candidates"] for e in (c["response"].get("evidence") or [])]
            summary = _summarize_observations(payload, ev)
            lines.append(f"- **Goal:** {summary['overall_goal']}")
            lines.append(f"- **Subtasks:** `{json.dumps(summary['subtasks'])}`")
            if summary["divergences"]:
                lines.append(f"- **Divergence:** `{json.dumps(summary['divergences'])}`")
            for c in item["candidates"]:
                r = c["response"]
                lines.append(f"- **{c['candidate_id']} (`{r.get('status')}`):** mode=`{r.get('predicted_failure_mode')}`, subtask=`{r.get('predicted_subtask')}` — {r.get('explanation')}")
        else:
            lines.append(f"- **Reference:** `{item['reference_failure_mode']}` @ `{item['reference_failed_subtask']}`")
            lines.append(f"- **Status:** `{item['status']}` | mode=`{item.get('predicted_failure_mode')}` @ `{item.get('predicted_subtask')}`")
            lines.append(f"- **Explanation:** {item.get('explanation')}")
        lines.append("")
    return "\n".join(lines)


def render_review_ui(
    *,
    packet_dir: Path,
    output_dir: Path,
    reviewers: Sequence[str] | None = None,
    overlap_count: int = 0,
    seed: int = 723,
    instructions: str | None = None,
) -> dict[str, Any]:
    packet_dir = Path(packet_dir)
    output_dir = Path(output_dir)
    if instructions is not None and (not isinstance(instructions, str) or not instructions.strip()):
        raise ValueError('review instructions must be nonempty text')
    if output_dir.exists() or output_dir.is_symlink():
        raise ValueError("review UI output directory must be absent")
    if packet_dir.is_symlink() or not packet_dir.is_dir():
        raise ValueError("packet must be a real directory")
    manifest_path = packet_dir / "packet_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("packet manifest must be a regular file")
    manifest_raw = loads(manifest_path.read_bytes())
    if not isinstance(manifest_raw, dict) or type(manifest_raw.get("schema_version")) is not int or manifest_raw["schema_version"] != 1:
        raise ValueError("unsupported review packet version")
    kind = manifest_raw.get("kind")
    if not isinstance(manifest_raw.get("packet_id"), str) or not re.fullmatch(r"[0-9a-f]{64}", manifest_raw["packet_id"]):
        raise ValueError("packet ID must be a SHA-256 digest")
    if kind not in ("explanation_review", "preference_review"):
        raise ValueError(f"unsupported packet kind: {kind!r}")
    # Verify packet using only manifest and reviewer-visible files (never private key files).
    reviewer_files = manifest_raw.get("reviewer_files")
    if not isinstance(reviewer_files, list) or "blinded.jsonl" not in reviewer_files:
        raise ValueError("packet manifest is missing blinded.jsonl in reviewer_files")
    for fname in reviewer_files:
        rel = Path(fname)
        if rel.is_absolute() or len(rel.parts) != 1 or "\\" in fname or fname in set(manifest_raw.get("private_files") or []):
            raise ValueError(f"unsafe or private file referenced in reviewer_files: {fname}")
        target = packet_dir / rel
        if not target.is_file() or target.is_symlink() or target.stat().st_nlink != 1:
            raise ValueError(f"missing reviewer file: {fname}")
    # Check blinded fingerprint matches manifest artifacts.
    files_meta = manifest_raw.get("artifacts") or manifest_raw.get("files") or {}
    for fname in reviewer_files:
        expected = files_meta.get(fname)
        if not isinstance(expected, dict):
            raise ValueError(f"reviewer file lacks a fingerprint: {fname}")
        raw = (packet_dir / fname).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected["sha256"] or len(raw) != expected["size_bytes"]:
            raise ValueError(f"reviewer file changed: {fname}")

    blinded_items = read_jsonl(packet_dir / "blinded.jsonl")
    _scan_for_leaks(blinded_items, "blinded")
    if len(blinded_items) != manifest_raw.get("n_items") or len({r.get("item_id") for r in blinded_items}) != len(blinded_items):
        raise ValueError("blinded item counts or identities are inconsistent")
    for item in blinded_items:
        if item.get("item_sha256") != digest({k: v for k, v in item.items() if k != "item_sha256"}):
            raise ValueError("blinded item hash is stale")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", item["item_id"]):
            raise ValueError("unsafe blinded item identity")
        if kind == "preference_review":
            ids = [candidate.get("candidate_id") for candidate in item.get("candidates", [])]
            correction = manifest_raw.get("review_mode") == "correction"
            if item.get("review_mode", "comparison") != manifest_raw.get("review_mode", "comparison"):
                raise ValueError("item review mode differs from packet")
            if ((len(ids) != 1 if correction else len(ids) < 2) or len(set(ids)) != len(ids)
                    or any(not isinstance(cid, str) or not re.fullmatch(r"C[1-9][0-9]*", cid) for cid in ids)):
                raise ValueError("invalid blinded candidate identities")
    cohorts = _assign_reviewer_cohorts(blinded_items, reviewers, overlap_count, seed, manifest_raw["min_raters"])

    template_name = "decisions_template.jsonl" if kind == "preference_review" else "ratings_template.jsonl"
    if set(reviewer_files) != {"blinded.jsonl", template_name} or len(reviewer_files) != 2:
        raise ValueError("reviewer file contract differs from packet kind")
    template_rows = read_jsonl(packet_dir / template_name)
    _scan_for_leaks(template_rows, template_name)
    template_by_id = {row["item_id"]: row for row in template_rows}
    if len(template_by_id) != len(template_rows) or set(template_by_id) != {r["item_id"] for r in blinded_items}:
        raise ValueError("review templates do not uniquely cover blinded items")
    for item in blinded_items:
        template = template_by_id[item["item_id"]]
        for key in ("item_sha256", "packet_id", *(("bt_sha256", "prompt_sha256") if kind == "preference_review" else ())):
            if template.get(key) != (manifest_raw["packet_id"] if key == "packet_id" else item[key]):
                raise ValueError("review template bindings differ from blinded item")

    output_dir.mkdir(parents=True)
    rendered_files: dict[str, Any] = {}
    for reviewer, subset in cohorts:
        suffix = f"_{reviewer}" if reviewers else ""
        html_path = output_dir / f"workbook{suffix}.html"
        md_path = output_dir / f"workbook{suffix}.md"
        html_text = (
            _render_preference_html(reviewer, manifest_raw["packet_id"], subset, template_by_id)
            if kind == "preference_review"
            else _render_explanation_html(reviewer, manifest_raw["packet_id"], subset)
        )
        md_text = _render_markdown(reviewer, kind, subset)
        if instructions is not None:
            html_text = html_text.replace('<body>', '<body>\n<section style="margin:24px;white-space:pre-wrap">'
                + html.escape(instructions) + '</section>', 1)
            md_text = instructions + '\n\n' + md_text
        html_path.write_text(html_text, encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")
        rendered_files[reviewer] = {
            "n_items": len(subset),
            "item_ids": [row["item_id"] for row in subset],
            "html": html_path.name,
            "markdown": md_path.name,
        }

    receipt = {
        "schema_version": 1,
        "kind": f"{kind}_workbooks",
        "packet_id": manifest_raw["packet_id"],
        "source_packet_kind": kind,
        "reviewer_files_only": True,
        "private_files_untouched": manifest_raw.get("private_files", []),
        "total_items": len(blinded_items),
        "overlap_count": overlap_count,
        "min_raters": manifest_raw["min_raters"],
        "seed": seed,
        **({"instructions_sha256": hashlib.sha256(instructions.encode('utf-8')).hexdigest()}
           if instructions is not None else {}),
        "reviewers": rendered_files,
        "digest": digest(rendered_files),
    }
    (output_dir / "render_receipt.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-reviewers", nargs="+", help="optional reviewer IDs for partitioned workbooks")
    parser.add_argument("--overlap-count", type=int, default=0, help="shared calibration items across split reviewers")
    parser.add_argument("--seed", type=int, default=723)
    args = parser.parse_args(argv)
    try:
        receipt = render_review_ui(
            packet_dir=args.packet,
            output_dir=args.output_dir,
            reviewers=args.split_reviewers,
            overlap_count=args.overlap_count,
            seed=args.seed,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"packet_id": receipt["packet_id"], "kind": receipt["kind"],
                      "total_items": receipt["total_items"],
                      "reviewers": {k: v["n_items"] for k, v in receipt["reviewers"].items()}}, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
