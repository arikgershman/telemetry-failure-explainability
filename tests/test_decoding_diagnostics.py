"""Observational diagnostics against real, random tiny CPU HF forwards."""
import json
from pathlib import Path

import pytest

from telemetry_reasoning.models.decoding_diagnostics import (
    DecodingObserver, DiagnosticLimits, observe_processor_order, score_candidate_continuations,
)
from telemetry_reasoning.models.constrained import ObservedResponseConstraint
from telemetry_reasoning.models.llm import HFBackend, LLMConfig, parse_response
from telemetry_reasoning.models.prompts import build_prompt
from telemetry_reasoning.schemas import PairedBehaviorTree
from test_constrained import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[1]


def tiny():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(723)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=137, hidden_size=8, intermediate_size=16,
                                       num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1,
                                       max_position_embeddings=4096, bos_token_id=1, eos_token_id=0, pad_token_id=0))
    model.eval()
    return torch, model


def test_actual_processor_order_observation_preserves_ids_rng_and_parser():
    torch, model = tiny()
    tokenizer = CharacterTokenizer()
    tree = PairedBehaviorTree.model_validate_json((ROOT / "data/sample/pair_000_bt.json").read_bytes())
    prompt = build_prompt(tree, "baseline_2")
    c = ObservedResponseConstraint(prompt, tokenizer, [0, 135], 4096)
    source = torch.tensor([[121]])
    def allowed(batch, row): return c.allowed_tokens(row[1:].tolist())
    kwargs = dict(attention_mask=torch.ones_like(source), do_sample=False, max_new_tokens=c.worst_case_tokens,
                  prefix_allowed_tokens_fn=allowed, eos_token_id=[0, 135], pad_token_id=0)
    before = torch.random.get_rng_state().clone()
    with torch.inference_mode(): control = model.generate(source, **kwargs)
    observer = DecodingObserver(tokenizer, c, 1, DiagnosticLimits(events_per_phase=2, max_events=20))
    with torch.inference_mode(), observe_processor_order(model, observer):
        measured = model.generate(source, **kwargs)
    assert torch.equal(control, measured)
    assert torch.equal(before, torch.random.get_rng_state())
    assert "_get_logits_processor" not in model.__dict__
    report = observer.report()
    assert report["processor_order"].count("PrefixConstrainedLogitsProcessor") == 1
    assert len(report["events"]) <= 20 and report["omitted_events"] > 0
    assert report["calls"] == len(measured[0]) - 1
    assert report["explanation_termination"] in {"natural_model_choice", "forced_budget_closure"}
    assert any(event["allowed_count"] > len(event["allowed_tokens"]) for event in report["events"])
    # Persistable data contain no tensor, infinity, or NaN.
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    ids = measured[0, 1:].tolist()
    assert report["generated_token_ids"] == ids
    parse_response(tokenizer.decode(ids, skip_special_tokens=True), prompt, "tiny", "hf")


def test_raw_is_before_every_processor_and_chosen_rank_is_unmasked():
    torch, _ = tiny()
    from transformers.generation.logits_process import LogitsProcessorList, PrefixConstrainedLogitsProcessor
    class Constraint:
        def allowed_tokens(self, ids): return [2, 3]
        def diagnostic_state(self, ids):
            return {"phase": "mode", "explanation_quote_id": 4, "forced_explanation_closure": False}
    class Modify:
        def __call__(self, ids, scores):
            scores[:, 2] = -100  # Deliberate in-place processing.
            return scores
    observer = DecodingObserver(CharacterTokenizer(), Constraint(), 1, DiagnosticLimits())
    processors = LogitsProcessorList([Modify(), PrefixConstrainedLogitsProcessor(lambda batch, ids: [2, 3], 1)])
    source = torch.tensor([[1]])
    raw = torch.tensor([[10., 9., 8., 7., 6.]])
    result = observer.wrap(processors)(source, raw)
    event = observer.report()["events"][0]
    assert result[0].argmax().item() == event["chosen"]["id"] == 3
    assert event["raw_top_k"][0]["score"] == 10.0
    assert event["chosen"]["raw_score"] == 7.0 and event["chosen"]["raw_rank"] == 4
    expected = torch.softmax(torch.tensor([10., 9., 8., 7., 6.]), 0)[[2, 3]].sum().item()
    assert event["retained_probability_mass"] == pytest.approx(expected)


@pytest.mark.parametrize("chunks", [1, 3, 128])
def test_serial_reprefill_likelihood_matches_independent_complete_forwards(chunks):
    torch, model = tiny()
    context = torch.tensor([[1, 7, 8, 2, 4]])
    candidates = {"mode_a": [5, 6, 7], "null": [8], "mode_b": [4, 9]}
    before = torch.random.get_rng_state().clone()
    report = score_candidate_continuations(model, context, candidates, prefill_chunk_size=chunks)
    for branch in report["branches"]:
        ids = candidates[branch["candidate"]]
        full = torch.tensor([context[0].tolist() + ids])
        with torch.inference_mode(): logits = model(full, use_cache=False).logits
        expected = [torch.log_softmax(logits[0, context.shape[1] + index - 1].float(), -1)[token].item()
                    for index, token in enumerate(ids)]
        assert branch["token_log_probabilities"] == pytest.approx(expected, abs=1e-6)
        assert branch["sum_log_probability"] == pytest.approx(sum(expected), abs=1e-6)
        assert branch["mean_log_probability"] == pytest.approx(sum(expected) / len(expected), abs=1e-6)
    assert torch.equal(before, torch.random.get_rng_state())
    json.dumps(report, allow_nan=False)


def test_bounds_and_exception_cleanup():
    torch, model = tiny()
    with pytest.raises(ValueError): DiagnosticLimits(top_k=100)
    with pytest.raises(ValueError): score_candidate_continuations(model, torch.tensor([[1, 2]]), {"a": [3]}, max_context_tokens=1)
    with pytest.raises(ValueError): score_candidate_continuations(model, torch.tensor([[1]]), {"a": [137]})
    with pytest.raises(ValueError): HFBackend(LLMConfig(), diagnostics=DiagnosticLimits())
    observer = DecodingObserver(CharacterTokenizer(), None, 1, DiagnosticLimits())
    with pytest.raises(RuntimeError):
        with observe_processor_order(model, observer): raise RuntimeError("fail")
    assert "_get_logits_processor" not in model.__dict__
