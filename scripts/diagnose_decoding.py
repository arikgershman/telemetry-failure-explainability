#!/usr/bin/env python
"""Measure a bounded observed_json_v1 control without changing its decisions.

Run from an immutable new source snapshot. This command never rewrites an old
bundle manifest. --plan-only uses the byte-locked CPU tokenizer and no weights.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from telemetry_reasoning.experiments import load_cpu_tokenizer, prompt_token_count
from telemetry_reasoning.models.constrained import ObservedResponseConstraint
from telemetry_reasoning.models.decoding_diagnostics import DiagnosticLimits, memory_snapshot, score_candidate_continuations
from telemetry_reasoning.models.llm import HFBackend, load_llm_config, parse_response
from telemetry_reasoning.models.prompts import DEFAULT_TEMPLATE_DIR, TEMPLATE_FILENAMES, build_prompt
from telemetry_reasoning.schemas import FailureMode, PairedBehaviorTree

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("scripts/diagnose_decoding.py", "src/telemetry_reasoning/models/decoding_diagnostics.py",
           "src/telemetry_reasoning/models/prompt_serialization.py", "src/telemetry_reasoning/models/llm.py",
           "src/telemetry_reasoning/models/prompts.py", "src/telemetry_reasoning/models/constrained.py",
           "src/telemetry_reasoning/schemas.py", "src/telemetry_reasoning/eval/contracts.py",
           "src/telemetry_reasoning/experiments.py", "configs/tokenizer-llama31.json")


def fingerprint(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected regular, non-symlink input: {path}")
    raw = path.read_bytes()
    return {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--bt", type=Path, action="append", required=True, help="explicit train/dev or fresh BT, at most eight")
    parser.add_argument("--variant", choices=("baseline_2", "baseline_3", "main"), action="append")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--tokenizer-dir", type=Path, required=True, help="byte-locked local tokenizer; no downloads")
    parser.add_argument("--max-context-tokens", type=int, default=8192, help="explicit bound for serial candidate re-prefill")
    parser.add_argument("--candidate-prefill-chunk-size", type=int, default=128)
    args = parser.parse_args(argv)
    try:
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise ValueError("output destination must be absent")
        if not 1 <= len(args.bt) <= 8 or len(set(args.bt)) != len(args.bt):
            raise ValueError("provide one through eight distinct explicit BT inputs")
        if not 1 <= args.max_context_tokens <= 131072 or not 1 <= args.candidate_prefill_chunk_size <= 2048:
            raise ValueError("invalid candidate context/chunk bound")
        variants = args.variant or ["baseline_2"]
        if len(set(variants)) != len(variants):
            raise ValueError("duplicate diagnostic variant")
        if len(args.bt) * len(variants) > 8:
            raise ValueError("bounded diagnostics permit at most eight intended requests")
        config = load_llm_config(args.config)
        if config.batch_size != 1 or config.decoding_constraint != "observed_json_v1":
            raise ValueError("diagnose only the unchanged, single-request observed_json_v1 control")
        templates = config.prompt_dir or DEFAULT_TEMPLATE_DIR
        inputs = [fingerprint(path) for path in [args.config, *args.bt,
                  *(templates / name for name in TEMPLATE_FILENAMES.values())]]
        sources = [fingerprint(ROOT / name) for name in SOURCES]
        tokenizer, tokenizer_lock = load_cpu_tokenizer(args.tokenizer_dir)
        if (tokenizer_lock["model_id"], tokenizer_lock["revision"]) != (config.model_id, config.revision):
            raise ValueError("tokenizer differs from configured model")
        requests = []
        for path in args.bt:
            tree = PairedBehaviorTree.model_validate_json(path.read_bytes())
            for variant in variants:
                prompt = build_prompt(tree, variant, template_dir=templates, serialization=config.prompt_serialization)
                constraint = ObservedResponseConstraint(prompt, tokenizer, tokenizer.eos_token_id, config.max_new_tokens)
                count = prompt_token_count(tokenizer, prompt)
                requests.append((tree, prompt, constraint, {"task": tree.metadata.task.value,
                    "pair_id": tree.metadata.pair_id, "model_variant": variant,
                    "prompt_sha256": prompt.prompt_sha256, "input_tokens": count,
                    "fits": count + config.max_new_tokens <= config.context_window_tokens}))
        report = {"schema_version": 1, "status": "planned" if args.plan_only else "measured",
                  "purpose": "observe_legacy_protocol_before_any_decoder_selection",
                  "causal_conclusion": "unresolved; tokenization properties alone do not establish a cause",
                  "model_quality_acceptance": False, "source_files": sources, "inputs": inputs,
                  "tokenizer_lock": tokenizer_lock, "configuration": config.model_dump(mode="json"),
                  "candidate_context_bound": args.max_context_tokens,
                  "request_count": len(requests), "requests": []}
        limits = DiagnosticLimits(max_requests=len(requests))
        backend = None if args.plan_only else HFBackend(config, diagnostics=limits)
        for tree, prompt, constraint, row in requests:
            modes = {mode.value: json.dumps(mode.value, separators=(",", ":")) for mode in FailureMode}
            modes["null"] = "null"
            candidates = {mode: list(constraint._encode(text)) for mode, text in modes.items()}
            prefix = list(constraint._encode('{"predicted_failure_mode":'))
            row["tokenization"] = {"forced_prefix_ids": prefix, "mode_fragment_ids": candidates,
                "natural_whole_prefix_ids": {mode: tokenizer.encode('{"predicted_failure_mode":' + text,
                                                                       add_special_tokens=False)
                                             for mode, text in modes.items()}}
            row["candidate_scoring_context"] = "identical_prompt_plus_legacy_forced_json_prefix"
            if args.plan_only:
                row["status"] = "planned" if row["fits"] else "context_refusal"
            elif not row["fits"]:
                row["status"] = "context_refusal"
            else:
                row["memory_before"] = memory_snapshot(backend._torch, config.device)
                try:
                    generation = backend.generate(prompt)
                    row["completion"] = vars(generation)
                    row["prediction"] = parse_response(generation.text, prompt, tree.metadata.pair_id, "hf")
                    row["status"] = "completed"
                    row["diagnostics"] = backend._decoding_diagnostics[-1]
                    # Rebuild each branch independently. Normal generation has
                    # released its KV cache; this never clones a 56K-token cache.
                    encoded, _ = backend._encode([prompt])
                    context = backend._torch.cat((encoded["input_ids"], backend._torch.tensor([prefix])), dim=1)
                    if context.shape[1] > min(args.max_context_tokens, config.context_window_tokens - 64):
                        row["candidate_likelihood_status"] = "explicit_context_refusal"
                    else:
                        attention_context = nullcontext()
                        if config.fused_attention_only:
                            attention = importlib.import_module("torch.nn.attention")
                            attention_context = attention.sdpa_kernel([attention.SDPBackend.FLASH_ATTENTION,
                                attention.SDPBackend.EFFICIENT_ATTENTION, attention.SDPBackend.CUDNN_ATTENTION])
                        with attention_context:
                            row["candidate_likelihoods"] = score_candidate_continuations(
                                backend._model, context.to(config.device), candidates,
                                max_context_tokens=args.max_context_tokens,
                                prefill_chunk_size=args.candidate_prefill_chunk_size)
                        row["candidate_likelihood_status"] = "measured"
                except Exception as exc:
                    row["status"] = "error"
                    row["error"] = {"type": type(exc).__name__, "message": str(exc)[:2000]}
                finally:
                    row["memory_after"] = memory_snapshot(backend._torch, config.device)
            report["requests"].append(row)
        # Receipts are source-bound. Concurrent edits invalidate publication.
        for expected in [*sources, *inputs]:
            if fingerprint(expected["path"]) != expected:
                raise ValueError("source or input changed during diagnostics; no successful receipt published")
        if backend is not None:
            report["backend"] = backend.provenance()
        args.output_dir.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{args.output_dir.name}-", dir=args.output_dir.parent))
        try:
            _write(stage / "decoding_diagnostics.json", report)
            if args.output_dir.exists(): raise ValueError("output destination appeared during diagnostics")
            stage.rename(args.output_dir)
        finally:
            if stage.exists(): shutil.rmtree(stage)
        print(json.dumps({"output_dir": str(args.output_dir.resolve()), "status": report["status"],
                          "requests": len(report["requests"])}))
        return 1 if any(row["status"] == "error" for row in report["requests"]) else 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"diagnostic error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
