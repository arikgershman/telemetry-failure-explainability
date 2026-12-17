"""Prospective grammar tests; tiny random weights establish no model quality."""
import copy
import json
from pathlib import Path
import random

import pytest

from telemetry_reasoning.models.constrained_bytes import (
    MAX_EXPLANATION_BYTES, ObservedResponseByteConstraint,
    validate_completion_text,
)
from telemetry_reasoning.models.llm import parse_response
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import FailureMode, Task
from test_constrained import CharacterTokenizer
from test_prompts import computed, synthetic_tree
from test_hf_execution_profile import tiny_runtime

ROOT = Path(__file__).resolve().parents[1]


def make_prompt(task=Task.PICK_UP_OBJECT):
    return build_prompt(computed(synthetic_tree(task, 1)), "baseline_2")


def response(prompt, mode="position_error", explanation="Observed deviation.", items=1):
    node = next(node for node in prompt.payload["subtasks"] if node["failure_samples"])
    row = node["failure_samples"][0]
    evidence = [{"subtask": node["subtask"], "timestamp": row["timestamp"],
                 "feature": "joint_positions", "value": row["joint_positions"]}] * items
    return {"predicted_failure_mode": mode, "predicted_subtask": node["subtask"] if mode else None,
            "explanation": explanation, "evidence": evidence if mode else [], "status": "ok" if mode else "abstain"}


def admit(c, ids):
    for index, token in enumerate(ids):
        assert token in c.allowed_tokens(ids[:index]), (index, token)
    assert c.eos_ids[0] in c.allowed_tokens(ids)
    return c.completion_metadata([*ids, c.eos_ids[0]])


@pytest.mark.parametrize("task", list(Task))
@pytest.mark.parametrize("mode", [None, *(mode.value for mode in FailureMode)])
def test_natural_whole_json_spaces_escapes_exponents_vectors_and_abstention(task, mode):
    tokenizer, prompt = CharacterTokenizer(), make_prompt(task)
    c = ObservedResponseByteConstraint(prompt, tokenizer, [0, 135], 4096)
    raw = json.dumps(response(prompt, mode, 'Observed "quoted" value \\ / café\n\t\U0001f600.', 2))
    metadata = admit(c, tokenizer.encode(raw))
    assert metadata["complete"] and metadata["explanation_termination"] == "natural_model_choice"
    assert len(tokenizer.encode(raw)) + 1 <= c.worst_case_tokens
    parse_response(raw, prompt, "test", "hf")
    assert c.allowed_tokens([])


def test_single_token_spanning_explanation_quote_comma_and_next_key():
    class Spanning(CharacterTokenizer):
        chunks = {**CharacterTokenizer.chunks, 137: '.","', 138: '{"predicted_failure_mode":null,"predicted_subtask":null,"explanation":"'}
        def __len__(self): return 139
    tokenizer, prompt = Spanning(), make_prompt()
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    ids = [138, *tokenizer.encode("Uncertain"), 137,
           *tokenizer.encode('evidence":[],"status":"abstain"}')]
    metadata = admit(c, ids)
    assert metadata["explanation_termination"] == "natural_model_choice"
    parse_response(tokenizer.decode(ids), prompt, "test", "hf")


@pytest.mark.parametrize("mutation", ["mode", "stage", "feature", "timestamp", "value", "extra", "prose", "eos"])
def test_unobserved_or_extra_bytes_and_premature_eos_refused(mutation):
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    payload = response(prompt)
    if mutation == "mode": payload["predicted_failure_mode"] = "unknown_mode"
    elif mutation == "stage": payload["predicted_subtask"] = "lift"
    elif mutation == "feature": payload["evidence"][0]["feature"] = "unknown_feature"
    elif mutation == "timestamp": payload["evidence"][0]["timestamp"] += 0.0001
    elif mutation == "value": payload["evidence"][0]["value"][0] += 0.001
    elif mutation == "extra": payload["extra"] = "no"
    raw = json.dumps(payload) + (" extra prose" if mutation == "prose" else "")
    ids = tokenizer.encode(raw)
    if mutation == "eos": ids = ids[:20] + [0]
    with pytest.raises(ValueError): c.allowed_tokens(ids)


@pytest.mark.parametrize("invalid", ['\\uD800x', '\\uDC00', '\\q', '\\u12xz', 'raw\ncontrol'])
def test_invalid_string_escapes_and_surrogates_are_refused(invalid):
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    raw = json.dumps(response(prompt, None, "PLACEHOLDER")).replace("PLACEHOLDER", invalid)
    with pytest.raises(ValueError): c.allowed_tokens(tokenizer.encode(raw))


def test_character_budget_closure_and_incomplete_escape_near_limit():
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    raw = json.dumps(response(prompt, None, "x" * MAX_EXPLANATION_BYTES))
    assert admit(c, tokenizer.encode(raw))["explanation_termination"] == "forced_budget_closure"
    prefix = '{"predicted_failure_mode":null,"predicted_subtask":null,"explanation":"'
    # No prefix may enter an escape whose only possible completions exceed cap.
    with pytest.raises(ValueError): c.allowed_tokens(tokenizer.encode(prefix + "x" * 509 + '\\uD'))
    with pytest.raises(ValueError): c.allowed_tokens(tokenizer.encode(prefix + " " * MAX_EXPLANATION_BYTES))
    with pytest.raises(ValueError): c.allowed_tokens(tokenizer.encode(prefix + "x" * (MAX_EXPLANATION_BYTES + 1)))
    with pytest.raises(ValueError): c.allowed_tokens(tokenizer.encode(" " * 5))
    with pytest.raises(ValueError, match="needs at least"):
        ObservedResponseByteConstraint(prompt, tokenizer, 0, c.worst_case_tokens - 1)


@pytest.mark.parametrize("strategy", ["smallest", "largest", "random"])
def test_adversarial_allowed_selection_always_completes_within_proved_byte_bound(strategy):
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    rng, ids = random.Random(723), []
    for _ in range(c.worst_case_tokens):
        allowed = c.allowed_tokens(ids)
        token = min(allowed) if strategy == "smallest" else max(allowed) if strategy == "largest" else rng.choice(allowed)
        ids.append(token)
        if token in c.eos_ids: break
    else: pytest.fail("grammar exhausted its complete-output bound")
    metadata = c.completion_metadata(ids)
    assert metadata["complete"] and len(c._allowed_cache) <= 16
    parse_response(tokenizer.decode(ids, skip_special_tokens=True), prompt, "test", "hf")


def test_real_pinned_tokenizer_natural_boundary_token_and_utf8_fragments():
    from telemetry_reasoning.experiments import load_cpu_tokenizer
    directory = ROOT / "data/raw/tokenizers/llama31-8b-0e9e39f"
    if not directory.exists():
        pytest.skip("local pinned Llama tokenizer unavailable")
    tokenizer, _ = load_cpu_tokenizer(directory)
    for task in Task:
        prompt = make_prompt(task)
        c = ObservedResponseByteConstraint(prompt, tokenizer, tokenizer.eos_token_id, 4096)
        assert c._vocab.text[48991] == b'.","'
        for mode in [None, *(mode.value for mode in FailureMode)]:
            raw = json.dumps(response(prompt, mode, 'Observed café € \U0001f600 "quote".'))
            ids = tokenizer.encode(raw, add_special_tokens=False)
            assert admit(c, ids)["explanation_termination"] == "natural_model_choice"
            parse_response(raw, prompt, "test", "hf")
        # ensure_ascii=False exercises real byte fragments inside Unicode,
        # rather than only the ASCII \u alternative above.
        raw = json.dumps(response(prompt, None, "Observed café € 😀."), ensure_ascii=False)
        admit(c, tokenizer.encode(raw, add_special_tokens=False))
        prefix = '{"predicted_failure_mode":null,"predicted_subtask":null,"explanation":"Observed'
        ids = tokenizer.encode(prefix, add_special_tokens=False)
        assert 48991 in c.allowed_tokens(ids)


def test_real_tiny_cpu_generation_callback_parser_and_bound():
    torch = pytest.importorskip("torch")
    from transformers import LlamaConfig, LlamaForCausalLM
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, max_position_embeddings=4096,
        eos_token_id=0, pad_token_id=0)).eval()
    source = torch.tensor([[121]])
    with torch.inference_mode():
        result = model.generate(source, attention_mask=torch.ones_like(source), do_sample=False,
            prefix_allowed_tokens_fn=lambda batch, row: c.allowed_tokens(row[1:].tolist()),
            max_new_tokens=c.worst_case_tokens, eos_token_id=0, pad_token_id=0)
    ids = result[0, 1:].tolist()
    assert ids[-1] == 0 and c.completion_metadata(ids)["complete"]
    parse_response(tokenizer.decode(ids, skip_special_tokens=True), prompt, "tiny", "hf")


def test_hf_backend_v2_dispatch_completed_metadata_and_preweight_bound(tiny_runtime):
    from telemetry_reasoning.models.llm import HFBackend, LLMConfig
    _, _, _, calls = tiny_runtime
    prompt = make_prompt()
    base = dict(device="cpu", dtype="float32", context_window_tokens=8192, batch_size=1,
                decoding_constraint="observed_json_v2", prefill_chunk_size=8, attention_implementation="sdpa")
    with pytest.raises(ValueError, match="needs at least"):
        HFBackend(LLMConfig(**base, max_new_tokens=512)).generate(prompt)
    assert not calls["model_load"]
    backend = HFBackend(LLMConfig(**base, max_new_tokens=4096))
    result = backend.generate(prompt)
    parse_response(result.text, prompt, "tiny", "hf")
    provenance = backend.provenance()
    assert provenance["implementation"] == "transformers_batched_greedy_v4"
    completion = provenance["constraints"][0]["completion"]
    assert completion["policy"] == "observed_json_v2" and completion["complete"]
    assert completion["explanation_termination"] == "forced_budget_closure"
    assert result.finish_reason == "eos"


def test_exponents_and_alternative_token_segmentations_preserve_exact_citations():
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    node = prompt.payload["subtasks"][0]
    node["failure_samples"][0]["joint_positions"] = [-0.0, 1e-200, 1.2345678901234567]
    node["failure_samples"][0]["timestamp"] = 1e-100
    c = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    raw = json.dumps(response(prompt, "excessive_speed", "Observed deviation."))
    assert "1e-200" in raw and "1e-100" in raw
    admit(c, tokenizer.encode(raw))
    parse_response(raw, prompt, "test", "hf")


def test_saved_text_verification_needs_no_tokenizer_and_matches_actual_metadata(monkeypatch):
    from telemetry_reasoning.models import constrained_bytes
    tokenizer, prompt = CharacterTokenizer(), make_prompt()
    grammar = ObservedResponseByteConstraint(prompt, tokenizer, 0, 4096)
    for explanation in ("Observed natural ending.", "x" * MAX_EXPLANATION_BYTES):
        text = json.dumps(response(prompt, None, explanation))
        expected = admit(grammar, tokenizer.encode(text))
        monkeypatch.setattr(constrained_bytes, "_vocabulary", lambda *args: pytest.fail("saved-text verifier opened tokenizer"))
        assert validate_completion_text(prompt, text, max_new_tokens=4096) == expected
    with pytest.raises(ValueError): validate_completion_text(prompt, text + " extra", max_new_tokens=4096)
    with pytest.raises(ValueError): validate_completion_text(prompt, text[:-1], max_new_tokens=4096)
    with pytest.raises(ValueError, match="needs at least"):
        validate_completion_text(prompt, text, max_new_tokens=512)
