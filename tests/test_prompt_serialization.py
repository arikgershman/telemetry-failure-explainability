"""Serialization preserves authorized observations and default prompt bytes."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from telemetry_reasoning.models.prompt_serialization import (
    COLUMNAR, LEGACY, SAMPLE_COLUMNS, compact_view, deserialize_view, expand_view, serialize_view,
)
from telemetry_reasoning.models.prompts import (
    DEFAULT_TEMPLATE_DIR, SYSTEM_PROMPT, TEMPLATE_FILENAMES, build_prompt,
)
from telemetry_reasoning.schemas import PairedBehaviorTree
from test_prompts import computed, synthetic_tree, recursive_keys, STORAGE_KEYS
from telemetry_reasoning.schemas import Task

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("task", list(Task))
@pytest.mark.parametrize("variant", ["baseline_2", "baseline_3", "main"])
@pytest.mark.parametrize("prefix", [1, 3])
def test_exact_partial_views_round_trip_and_ablation_boundaries(task, variant, prefix):
    tree = computed(synthetic_tree(task, prefix))
    before = tree.model_dump_json()
    prompt = build_prompt(tree, variant, serialization=COLUMNAR)
    encoded = serialize_view(prompt.payload, COLUMNAR)
    assert deserialize_view(encoded, COLUMNAR) == prompt.payload
    assert serialize_view(deserialize_view(encoded, COLUMNAR)) == serialize_view(prompt.payload)
    forbidden = STORAGE_KEYS | ({"success_samples"} if variant == "baseline_2" else set())
    forbidden |= {"divergence_status", "deterministic_divergence"} if variant != "main" else set()
    assert not forbidden.intersection(recursive_keys(json.loads(encoded)))
    assert prompt.serialization == COLUMNAR
    assert prompt.payload == build_prompt(tree, variant).payload
    assert tree.model_dump_json() == before


def test_default_legacy_messages_and_hash_are_exactly_historical():
    tree = PairedBehaviorTree.model_validate_json((ROOT / "data/sample/pair_000_bt.json").read_bytes())
    prompt = build_prompt(tree, "baseline_2")
    raw = (DEFAULT_TEMPLATE_DIR / TEMPLATE_FILENAMES[prompt.variant]).read_bytes()
    payload = tree.to_failure_only()
    payload.pop("pair_id")
    canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    user = raw.decode().replace("{{PAYLOAD}}", canonical(payload))
    expected = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
    assert prompt.messages == expected
    assert prompt.prompt_sha256 == hashlib.sha256(canonical(expected).encode()).hexdigest()
    assert prompt.template_sha256 == hashlib.sha256(raw).hexdigest()
    assert prompt == build_prompt(tree, "baseline_2", serialization=LEGACY)


def test_float_precision_negative_zero_dimensions_and_divergence_null_are_preserved():
    payload = build_prompt(computed(synthetic_tree(Task.PICK_UP_OBJECT, 1)), "main").payload
    row = payload["subtasks"][0]["failure_samples"][0]
    row["timestamp"] = 1.0000000000000002
    row["joint_positions"] = [-0.0, 1e-300, 1.2345678901234567]
    row["ee_quat"] = [1.0, -0.0, 1e-200, 0.0]
    raw = serialize_view(payload)
    assert serialize_view(deserialize_view(serialize_view(payload, COLUMNAR), COLUMNAR)) == raw
    compact = compact_view(payload)
    compact["view"]["subtasks"][0]["failure_samples"][0][0] = 99.0
    assert payload["subtasks"][0]["failure_samples"][0]["timestamp"] == row["timestamp"]


def test_malformed_or_extended_samples_fail_instead_of_silently_losing_fields():
    payload = build_prompt(computed(synthetic_tree(Task.PICK_UP_OBJECT, 1)), "main").payload
    for mutation in ("extra", "stage", "missing", "nonfinite"):
        edited = copy.deepcopy(payload)
        row = edited["subtasks"][0]["failure_samples"][0]
        if mutation == "extra": row["future_observation"] = 1
        elif mutation == "stage": row["subtask"] = "lift"
        elif mutation == "missing": del row["obj_vel"]
        else: row["timestamp"] = float("nan")
        with pytest.raises(ValueError): serialize_view(edited, COLUMNAR)
    encoded = compact_view(payload)
    encoded["sample_columns"] = list(reversed(SAMPLE_COLUMNS))
    with pytest.raises(ValueError): expand_view(encoded)
    with pytest.raises(ValueError): deserialize_view('{"subtasks":[],"subtasks":[]}', LEGACY)
    with pytest.raises(ValueError): serialize_view(payload, "unversioned")


def test_all_compact_variants_use_one_identical_instruction_prefix():
    tree = computed(synthetic_tree(Task.PICK_UP_OBJECT, 1))
    prompts = [build_prompt(tree, variant, serialization=COLUMNAR) for variant in ("baseline_2", "baseline_3", "main")]
    assert len({prompt.user.split('{"sample_columns"')[0] for prompt in prompts}) == 1


def test_direct_backends_refuse_representation_mismatch_before_runtime(monkeypatch):
    from telemetry_reasoning.models.llm import HFBackend, LLMConfig, StubBackend
    prompt = build_prompt(computed(synthetic_tree(Task.PICK_UP_OBJECT, 1)), "baseline_2", serialization=COLUMNAR)
    backend = HFBackend(LLMConfig())
    monkeypatch.setattr(backend, "_runtime", lambda: pytest.fail("runtime imported before representation check"))
    for call in (backend.count_tokens, backend.generate, StubBackend(LLMConfig()).count_tokens):
        with pytest.raises(ValueError, match="serialization differs"):
            call(prompt)
