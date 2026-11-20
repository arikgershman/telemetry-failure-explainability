"""Bounded observational diagnostics; never a diagnosis selection rule.

The installed Transformers processor list is wrapped as a whole. Its input is
measured before *every* processor, and its returned scores after every processor.
Only scalar summaries/short CPU lists survive a call. Candidate scoring rebuilds
one cache at a time; it never clones a long-context KV cache.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
import platform
from typing import Any, Sequence


@dataclass(frozen=True)
class DiagnosticLimits:
    top_k: int = 5
    allowed_token_limit: int = 24
    token_text_characters: int = 80
    events_per_phase: int = 4
    max_events: int = 64
    max_requests: int = 6
    max_steps: int = 4096

    def __post_init__(self):
        ceilings = {"top_k": 20, "allowed_token_limit": 64, "token_text_characters": 256,
                    "events_per_phase": 8, "max_events": 128, "max_requests": 24, "max_steps": 4096}
        for field, ceiling in ceilings.items():
            value = getattr(self, field)
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f"{field} must be an integer in [1, {ceiling}]")


def _finite(value):
    result = float(value)
    return result if math.isfinite(result) else None


def memory_snapshot(torch_module=None, device: str = "cpu") -> dict[str, Any]:
    """CPU scalars only; never initialize CUDA solely to obtain a measurement."""
    result = {"host_rss_bytes": None, "host_peak_rss_bytes": None}
    try:
        import psutil
        memory = psutil.Process().memory_info()
        result["host_rss_bytes"] = int(memory.rss)
        peak = getattr(memory, "peak_wset", None)
        if peak is not None:
            result["host_peak_rss_bytes"] = int(peak)
        result["host_available_bytes"] = int(psutil.virtual_memory().available)
    except (ImportError, OSError, AttributeError):
        pass
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["host_peak_rss_bytes"] = int(peak * (1 if platform.system() == "Darwin" else 1024))
    except (ImportError, OSError, AttributeError):
        pass
    if (device.startswith("cuda") and torch_module is not None
            and getattr(torch_module.cuda, "is_initialized", lambda: False)()):
        try:
            free, total = torch_module.cuda.mem_get_info()
            stats = torch_module.cuda.memory_stats()
            result["cuda"] = {"driver_free_bytes": int(free), "driver_total_bytes": int(total),
                "allocated_bytes": int(torch_module.cuda.memory_allocated()),
                "reserved_bytes": int(torch_module.cuda.memory_reserved()),
                "peak_allocated_bytes": int(torch_module.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch_module.cuda.max_memory_reserved()),
                "allocator_retries": int(stats.get("num_alloc_retries", 0)),
                "allocator_ooms": int(stats.get("num_ooms", 0))}
        except Exception as exc:
            result["cuda_measurement_error"] = type(exc).__name__
    else:
        result["cuda"] = "not_initialized_or_not_cuda"
    return result


class DecodingObserver:
    """A greedy, single-request observer with fixed-size per-phase histories."""

    def __init__(self, tokenizer, constraint, prompt_width: int, limits: DiagnosticLimits):
        self.tokenizer, self.constraint, self.width, self.limits = tokenizer, constraint, prompt_width, limits
        self.events: list[dict[str, Any]] = []
        self.processor_order: list[str] = []
        self.calls = 0
        self.omitted_events = 0
        self.explanation_termination: str | None = None
        self.generated_ids: list[int] = []

    def _token(self, token):
        return {"id": int(token), "text": self.tokenizer.decode(
            [int(token)], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )[:self.limits.token_text_characters]}

    def _top(self, scores):
        import torch
        values, ids = torch.topk(scores, min(self.limits.top_k, scores.numel()))
        return [{**self._token(token), "score": _finite(score)}
                for token, score in zip(ids.tolist(), values.tolist()) if math.isfinite(float(score))]

    def wrap(self, processors):
        self.processor_order = [type(processor).__name__ for processor in processors]
        if self.processor_order.count("PrefixConstrainedLogitsProcessor") != 1:
            raise RuntimeError("diagnostics require exactly one actual HF prefix constraint processor")
        if len(self.processor_order) > 32:
            raise RuntimeError("processor list exceeds bounded diagnostic protocol")
        observer = self

        class ObserveProcessorList:
            def __call__(self, input_ids, scores):
                if scores.ndim != 2 or scores.shape[0] != 1:
                    raise ValueError("diagnostics support one greedy sequence only")
                if observer.calls >= observer.limits.max_steps:
                    raise ValueError("bounded diagnostic step budget exhausted")
                prefix = input_ids[0, observer.width:].tolist()
                state = observer.constraint.diagnostic_state(prefix)
                allowed = observer.constraint.allowed_tokens(prefix)
                # A transient vocabulary copy protects raw measurements from
                # in-place built-in processors. It is never retained or saved.
                raw = scores[0].detach().clone()
                processed = processors(input_ids, scores)
                chosen = int(processed[0].argmax().item())
                observer.record(prefix, state, allowed, raw, processed[0], chosen)
                del raw
                return processed

        return type(processors)([ObserveProcessorList()])

    def record(self, prefix, state, allowed, raw, masked, chosen):
        import torch
        self.calls += 1
        self.generated_ids.append(chosen)
        chosen_raw = raw[chosen]
        allowed_ids = torch.tensor(allowed, device=raw.device, dtype=torch.long)
        retained = torch.exp(torch.logsumexp(raw[allowed_ids].float(), 0) - torch.logsumexp(raw.float(), 0))
        event = {"step": len(prefix), "state": state,
                 "allowed_count": len(allowed),
                 "allowed_ids_sha256": hashlib.sha256(json.dumps(allowed, separators=(",", ":")).encode()).hexdigest(),
                 "allowed_tokens": [self._token(token) for token in allowed[:self.limits.allowed_token_limit]],
                 "allowed_tokens_truncated": len(allowed) > self.limits.allowed_token_limit,
                 "raw_top_k": self._top(raw), "masked_top_k": self._top(masked),
                 "chosen": {**self._token(chosen), "raw_score": _finite(chosen_raw.item()),
                            "raw_rank": int((raw > chosen_raw).sum().item()) + 1,
                            "masked_score": _finite(masked[chosen].item())},
                 "retained_probability_mass": _finite(retained.item())}
        if state["phase"] == "prose" and chosen == state["explanation_quote_id"]:
            self.explanation_termination = ("forced_budget_closure" if state["forced_explanation_closure"]
                                            else "natural_model_choice")
        # Keep the first event plus a rolling tail for each phase. This retains
        # mode entry as well as the actual explanation ending in bounded space.
        same = [i for i, item in enumerate(self.events) if item["state"]["phase"] == state["phase"]]
        if len(same) >= self.limits.events_per_phase:
            del self.events[same[1] if len(same) > 1 else same[0]]
            self.omitted_events += 1
        if len(self.events) >= self.limits.max_events:
            self.events.pop(0)
            self.omitted_events += 1
        self.events.append(event)

    def report(self):
        return {"schema_version": 1, "kind": "observational_greedy_logits",
                "raw_score_location": "before_all_transformers_logits_processors",
                "masked_score_location": "after_all_transformers_logits_processors",
                "processor_order": self.processor_order, "calls": self.calls,
                "limits": vars(self.limits), "omitted_events": self.omitted_events,
                "events": sorted(self.events, key=lambda item: item["step"]),
                "generated_token_ids": self.generated_ids,
                "generated_token_ids_sha256": hashlib.sha256(json.dumps(self.generated_ids, separators=(",", ":")).encode()).hexdigest(),
                "explanation_termination": self.explanation_termination,
                "decision_rule_changed": False}


@contextmanager
def observe_processor_order(model, observer: DecodingObserver):
    """Install then restore an instance-local wrapper, including on exceptions."""
    original = model._get_logits_processor
    previous = model.__dict__.get("_get_logits_processor")
    had_override = "_get_logits_processor" in model.__dict__
    def wrapped(*args, **kwargs):
        return observer.wrap(original(*args, **kwargs))
    model._get_logits_processor = wrapped
    try:
        yield
    finally:
        if had_override:
            model._get_logits_processor = previous
        else:
            del model._get_logits_processor


def score_candidate_continuations(model, context_ids, candidates: dict[str, Sequence[int]], *,
                                  max_context_tokens: int = 8192, max_candidate_tokens: int = 64,
                                  prefill_chunk_size: int = 128) -> dict[str, Any]:
    """Full conditional log likelihood with one serial reconstructed cache/branch.

    Context IDs include the identical prompt and forced JSON prefix. Scores are
    raw, unmasked diagnostics. Both sum and per-token mean are reported; neither
    is used to choose outputs. ``logits_to_keep=1`` avoids prompt-by-vocabulary
    logits. Older forwards without that option are limited to 128 context tokens.
    """
    import torch
    if model.training:
        raise ValueError("candidate diagnostics require model.eval()")
    if (context_ids.ndim != 2 or context_ids.shape[0] != 1 or context_ids.shape[1] < 1
            or not 1 <= max_context_tokens <= 131072
            or context_ids.shape[1] > max_context_tokens):
        raise ValueError("candidate context exceeds explicit bounded single-request budget")
    if not 1 <= prefill_chunk_size <= 2048 or not 1 <= max_candidate_tokens <= 128:
        raise ValueError("candidate chunk/token budget out of bounds")
    if not 1 <= len(candidates) <= 6:
        raise ValueError("candidate scoring accepts one through six serial branches")
    for ids in candidates.values():
        if (not ids or len(ids) > max_candidate_tokens or
                any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in ids)):
            raise ValueError("candidate must contain bounded valid token IDs")
    parameters = inspect.signature(model.forward).parameters
    logits_option = ("logits_to_keep" if "logits_to_keep" in parameters else
                     "num_logits_to_keep" if "num_logits_to_keep" in parameters else None)
    if logits_option is None and context_ids.shape[1] > 128:
        raise ValueError("this model forward cannot safely restrict long-context diagnostic logits")
    extra = {logits_option: 1} if logits_option else {}
    branches = []
    with torch.inference_mode():
        for name, ids in candidates.items():
            cache = output = logits = None
            if context_ids.device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            memory_before = memory_snapshot(torch, str(context_ids.device))
            try:
                for start in range(0, context_ids.shape[1], prefill_chunk_size):
                    stop = min(context_ids.shape[1], start + prefill_chunk_size)
                    output = model(input_ids=context_ids[:, start:stop],
                                   attention_mask=torch.ones((1, stop), dtype=torch.long, device=context_ids.device),
                                   past_key_values=cache, use_cache=True, **extra)
                    cache, logits = output.past_key_values, output.logits[:, -1, :]
                    del output
                    output = None
                token_scores = []
                for index, token in enumerate(ids):
                    token_scores.append(float(torch.log_softmax(logits[0].float(), -1)[token].item()))
                    if index + 1 < len(ids):
                        output = model(input_ids=torch.tensor([[token]], device=context_ids.device),
                                       attention_mask=torch.ones((1, context_ids.shape[1] + index + 1),
                                                                 dtype=torch.long, device=context_ids.device),
                                       past_key_values=cache, use_cache=True, **extra)
                        cache, logits = output.past_key_values, output.logits[:, -1, :]
                        del output
                        output = None
                total = math.fsum(token_scores)
                if not math.isfinite(total):
                    raise ValueError("nonfinite candidate likelihood")
                branches.append({"candidate": name, "token_ids": list(ids), "token_count": len(ids),
                                 "token_log_probabilities": token_scores,
                                 "sum_log_probability": total, "mean_log_probability": total / len(ids),
                                 "memory_before": memory_before,
                                 "memory_after": memory_snapshot(torch, str(context_ids.device))})
            finally:
                del cache, output, logits
    return {"schema_version": 1, "scoring": "raw_conditional_log_likelihood",
            "cache_policy": "serial_reprefill_one_branch_no_cache_clones", "decision_rule_changed": False,
            "context_tokens": int(context_ids.shape[1]), "prefill_chunk_size": prefill_chunk_size,
            "last_logits_option": logits_option, "branches": branches}
