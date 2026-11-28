// Inlined into the standalone workbook; Python import remains authoritative.
function stableJson(value) {
  if (Array.isArray(value)) return '[' + value.map(stableJson).join(',') + ']';
  if (value && typeof value === 'object') return '{' + Object.keys(value).sort().map(k => JSON.stringify(k) + ':' + stableJson(value[k])).join(',') + '}';
  return JSON.stringify(value);
}
function correctionEditor(it, st) {
  const editors = ['chosen', 'rejected'].map(side => {
    const selected = st[side + '_selection'] || (side === 'chosen' ? 'correction' : it.candidates[0]?.candidate_id);
    const options = [{candidate_id:'correction'}, ...it.candidates].map(c => `<option value="${esc(c.candidate_id)}" ${selected === c.candidate_id ? 'selected' : ''}>${c.candidate_id === 'correction' ? 'Reviewer-authored response' : esc(c.candidate_id)}</option>`).join('');
    return `<div><label>${side === 'chosen' ? 'Preferred' : 'Less preferred'} response <select id="${it.item_id}_${side}_selection" onchange="setCorrectionSelection('${it.item_id}','${side}',this.value)">${options}</select></label>
      <p>${it.candidates.map(c => `<button onclick="copyCorrection('${it.item_id}','${side}','${c.candidate_id}')">Copy ${esc(c.candidate_id)} into editor</button>`).join(' ')}</p>
      <textarea id="${it.item_id}_${side}_draft" aria-label="${side} corrected JSON" placeholder="Write a complete five-field response JSON object" oninput="setCorrectionDraft('${it.item_id}','${side}',this.value)">${esc(st[side + '_draft'] || '')}</textarea></div>`;
  }).join('');
  return `<details class="correction" ${st.correction_applied || st.chosen_draft || it.review_mode === 'correction' ? 'open' : ''}><summary><strong>Reviewer correction</strong></summary>
    <p>Inspect the exact input. Correct only claims supported by those observations. Dataset references do not establish visible causal evidence. Select both sides, then apply the ordering. Unapplied drafts do not become preferences.</p>
    ${it.review_mode === 'correction' ? '<p>This packet starts with one actual response. A useful correction supplies a new comparison; no change needed and skip create no DPO pair. The existing output protocol requires a nonblank explanation within 512 JSON string bytes, one or two exact failure citations for an answer, and empty evidence for abstention.</p>' : ''}
    <div class="grid">${editors}</div><button onclick="applyCorrection('${it.item_id}')">Apply this preference ordering</button>
    <span id="${it.item_id}_correction_status">${st.correction_applied ? 'Applied. Editing the response clears this ordering until reapplied.' : 'No correction ordering applied.'}</span></details>`;
}
function invalidateCorrection(st) {
  // Any editor change clears an existing ordering, including a candidate-only
  // ordering, so an unapplied displayed draft cannot export an old decision.
  st.decision = null;
  st.chosen_candidate_id = st.rejected_candidate_id = null;
  st.chosen_response = st.rejected_response = null;
  st.correction_applied = false;
}
function correctionChanged(itemId) {
  const el = document.getElementById(itemId + '_correction_status');
  if (el) el.textContent = 'Draft changed. Apply the ordering before downloading.';
  document.querySelectorAll('input[name="dec_' + itemId + '"]').forEach(input => {input.checked = false;});
  saveLocal();
}
function setCorrectionDraft(itemId, side, text) {
  const st = state[itemId] ||= {};
  st[side + '_draft'] = text;
  invalidateCorrection(st);
  correctionChanged(itemId);
}
function setCorrectionSelection(itemId, side, value) {
  const st = state[itemId] ||= {};
  st[side + '_selection'] = value;
  invalidateCorrection(st);
  correctionChanged(itemId);
}
function copyCorrection(itemId, side, candidateId) {
  const it = ITEMS.find(it => it.item_id === itemId);
  const text = JSON.stringify(it.candidates.find(c => c.candidate_id === candidateId).response, null, 2);
  setCorrectionDraft(itemId, side, text);
  setCorrectionSelection(itemId, side, 'correction');
  document.getElementById(itemId + '_' + side + '_draft').value = text;
  document.getElementById(itemId + '_' + side + '_selection').value = 'correction';
}
function strictCorrectionJson(text) {
  // JSON.parse discards duplicate keys. Check the original token stream first
  // so a reviewer cannot accidentally submit a silently changed response.
  const parsed = JSON.parse(text);
  const tokens = text.match(/"(?:[^"\\]|\\.)*"|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null|[{}\[\]:,]/g) || [];
  let position = 0;
  function visit() {
    const token = tokens[position++];
    if (token === '{') {
      const keys = new Set();
      if (tokens[position] !== '}') {
        while (true) {
          const key = JSON.parse(tokens[position++]);
          if (keys.has(key)) throw Error('Duplicate JSON field: ' + key);
          keys.add(key);
          position++; // colon; JSON.parse already checked syntax
          visit();
          if (tokens[position] !== ',') break;
          position++;
        }
      }
      position++;
    } else if (token === '[') {
      if (tokens[position] !== ']') {
        while (true) {
          visit();
          if (tokens[position] !== ',') break;
          position++;
        }
      }
      position++;
    } else if (token && /^-?\d/.test(token) && !Number.isFinite(Number(token))) throw Error('Non-finite number.');
  }
  visit();
  return parsed;
}
function parseCorrection(text, it) {
  const value = strictCorrectionJson(text);
  const fields = ['predicted_failure_mode','predicted_subtask','explanation','evidence','status'];
  if (!value || Array.isArray(value) || stableJson(Object.keys(value).sort()) !== stableJson(fields.sort())) throw Error('Use exactly the five response fields.');
  if (typeof value.explanation !== 'string' || !value.explanation.trim()) throw Error('A nonblank explanation is required.');
  if (!Array.isArray(value.evidence) || !['ok','abstain'].includes(value.status)) throw Error('Use status ok or abstain and an evidence array.');
  const payload = JSON.parse(it.raw_payload_pretty);
  const stages = (payload.subtasks || []).filter(s => (s.failure_samples || []).length).map(s => s.subtask);
  if (value.status === 'ok') {
    if (!['position_error','orientation_error','inadequate_grip_strength','early_gripper_release','excessive_speed'].includes(value.predicted_failure_mode) || !stages.includes(value.predicted_subtask) || !value.evidence.length) throw Error('An answer requires a failure mode, an observed subtask and exact failure citations.');
  } else if (value.predicted_failure_mode !== null || value.predicted_subtask !== null) throw Error('Abstention requires null predicted labels.');
  for (const ev of value.evidence) {
    if (!ev || stableJson(Object.keys(ev).sort()) !== stableJson(['subtask','timestamp','feature','value'].sort())) throw Error('Each citation needs subtask, timestamp, feature and value only.');
    const stage = (payload.subtasks || []).find(s => s.subtask === ev.subtask);
    const row = (stage?.failure_samples || []).find(row => row.timestamp === ev.timestamp);
    if (!row || !Object.hasOwn(row, ev.feature) || stableJson(row[ev.feature]) !== stableJson(ev.value)) throw Error('Citation must match an exact retained failure observation.');
  }
  if (it.review_mode === 'correction') {
    if (new TextEncoder().encode(JSON.stringify(value.explanation).slice(1,-1)).length > 512) throw Error('Explanation exceeds the 512-byte wire limit.');
    if (value.evidence.length > 2 || (value.status === 'abstain' && value.evidence.length)) throw Error('Use one or two citations for an answer; abstention evidence must be empty.');
  }
  return value;
}
function applyCorrection(itemId) {
  const it = ITEMS.find(it => it.item_id === itemId);
  const st = state[itemId] ||= {};
  try {
    const choices = {};
    for (const side of ['chosen','rejected']) {
      const selection = document.getElementById(itemId + '_' + side + '_selection').value;
      const text = document.getElementById(itemId + '_' + side + '_draft').value;
      st[side + '_selection'] = selection;
      st[side + '_draft'] = text;
      const candidate = it.candidates.find(c => c.candidate_id === selection);
      if (selection !== 'correction' && !candidate) throw Error('Unknown candidate.');
      choices[side] = {id: candidate?.candidate_id ?? null, response: selection === 'correction' ? parseCorrection(text, it) : null, value: candidate?.response ?? null};
      choices[side].value ||= choices[side].response;
    }
    if (stableJson(choices.chosen.value) === stableJson(choices.rejected.value)) throw Error('Responses are identical. Use no strict preference or skip.');
    for (const side of ['chosen','rejected']) {
      st[side + '_candidate_id'] = choices[side].id;
      st[side + '_response'] = choices[side].response;
    }
    st.decision = 'prefer';
    st.correction_applied = true;
    st.reviewed_at = new Date().toISOString();
    saveLocal();
    render();
  } catch (error) {
    invalidateCorrection(st);
    correctionChanged(itemId);
    alert('Correction for ' + itemId + ': ' + error.message);
  }
}
