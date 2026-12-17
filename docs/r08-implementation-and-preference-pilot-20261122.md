# R08 implementation and first correction pilot — November 22, 2026

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

Historical preparation record. The November 23 [R08 findings and DPO readiness](r08-findings-and-dpo-readiness-20261123.md) supersede the pending-return status and the unreviewed 57,344-budget draft below.

The implementation supports two parallel activities: a user-executed synthetic allocator retry and a draft eight-train/four-dev correction packet. Neither creates human preferences, admits project training, changes original grouped splits, or opens held-out model results. Existing R06/R07 packets, user diagnostic annotations and returned evidence remain untouched.

## Capacity retry

Use [the R08 runbook](ALIENWARE_RUNBOOK_06_ALLOCATOR_RETRY.md). R07 is the measured baseline: complete 24,576/32,768 operations and OOM during 49,152 forward/backward. R08 explicitly binds allocator settings, records the live backend and saves failure-time memory diagnostics without changing the synthetic workload. Requirements/configuration remain compatible with the actual reused R06/R07 Alienware environment. The return verifier still accepts historical non-allocator plans against their own frozen sources.

Qualification and actual QLoRA training also record allocator environment/backend. A change between reviewed-data qualification and launch requires fresh qualification. R08 synthetic receipts remain ineligible regardless of success.

## Correction review workflow

`prepare_review_candidates.py --review-mode correction` audits actual raw HF completions, parsed predictions, exact model messages and the frozen cohort, then retains only the actual response. It creates no conservative alternative. `prepare_preference_review.py export --review-mode correction` requires one actual model-output candidate per item, columnar prompts and the observed JSON output contract. Comparison mode remains the default and retains its two-candidate behavior.

The standalone HTML workbook supports preferred/less-preferred candidate selectors, copying a candidate into either JSON editor, genuine corrected responses on either side, explicit apply, rationale, tie/no change, skip and disputed decisions. Draft edits clear an earlier ordering until it is reapplied. Partial download includes only completed actual decisions. Switching to a nonordered decision clears old response choices. The browser rejects malformed/duplicate JSON keys, identical choices, unsupported citations and correction-mode wire-limit violations; the Python importer independently validates provenance, labels, exact observed citations and the full output protocol. Import and formatting remain authoritative. A fresh exact token/prefix/EOS audit is required after human edits.

Reviewer-only dataset mode/subtask references remain outside system/user messages and training prompts. The workbook exposes both the expanded telemetry payload and the exact original system/user messages. A reference label is not evidence that a cause is identifiable from those observations. Unchanged, tied and skipped responses create no DPO ordering. If too few usable preferences result, explicitly prepare more items; never manufacture decisions or repurpose dev identities as training.

## Staged pilot and remaining human input

`runs/preference-pilot-20261122-r08/` contains a draft with eight train items and four dev items, split evenly between pickup and transport. Within each task/split, deterministic selection prioritizes previously unselected modes, answer/abstention statuses and groups, then shorter prompts. It uses the already approved R05 train/dev source cohort and reports every partially represented condition group. It does not select by diagnosis correctness or read held-out BTs/predictions.

The pilot has an explicit 57,344-token context budget and the existing 2,048-token output reserve. Its actual source responses are freshly checked with the locked tokenizer, complete prompt prefix and rendered EOS. This is prospective source-response evidence; no reviewed candidate pair exists yet. R07's 32,768-token result cannot establish capacity for this balanced pilot. Target-GPU qualification must cover the eventual corrected sequences, even if R08 succeeds.

The packet and workbook are **drafts pending the current eight-case R07 diagnostic feedback**. Continue reviewing the R07 diagnostic ZIPs already distributed. Do not begin this draft preference packet until its rubric/protocol has been reconciled with that feedback; changed prompt/response bytes require a new packet and genuine review. New workbooks do not overwrite existing reviewer local storage or packets.

Reproduce the staged preparation into an absent directory:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_correction_pilot.py \
  --cohort runs/continuation-20261120-r02/prospective-preference-cohort.json \
  --source-index runs/study-expansion-20261120-r05/postrun-analysis/review-candidate-source-index.json \
  --manifest runs/dataset-v2-certification-20261120/handoff/dataset_manifest.json \
  --bt-dir data/processed/production-v2-20261120 \
  --tokenizer-dir data/raw/tokenizers/llama31-8b-0e9e39f \
  --output-dir runs/preference-pilot-20261122-r08
```

When actual preferences have been supplied for the finalized packet, import them into a fresh directory with `prepare_preference_review.py import`. Missing decisions and unresolved disputes block training; ties/skips stay visible and are excluded from ordered pairs. A completed declared packet must have usable train and dev preferences. Format it with the existing `prepare_dpo_data.py`, using `--config configs/training-data-v2.yaml --prompt-serialization telemetry_columnar_v1 --response-serialization observed_json_v2` and the same prompt templates. Then run CPU checking/exact tokenizer audit, transfer the verified export and pinned source, and perform genuine `qualify_training.py --run` with `configs/training-qualification-qlora-v1.yaml` on the Alienware. The QLoRA launcher requires that exact qualification before `train_adapter.py --run`.

Use fresh adapters from the original pinned base and all accumulated reviewed **train** preferences at later checkpoints; retain a fixed separate dev evaluation. The current one-epoch/accumulation-eight configuration gives eight train items only one optimizer step. The first run establishes execution, not a reliable quality effect. Do not turn a changed data/config/runtime/source export into an automatically resumed run or reuse its old qualification.

## Verification evidence

Executable test counts, exact-source checks, draft packet bindings, browser-JavaScript checks, historical R07 re-verification and transfer extraction results are recorded under `runs/r08-implementation-verification-20261122/`. Native and tiny CPU results do not establish NF4/CUDA memory acceptance. The app's browser URL policy blocked a local-file visual preview; generated JavaScript execution is tested, and no live-browser visual verification is claimed. Actual Alienware R08 and genuine human decisions remain pending.
