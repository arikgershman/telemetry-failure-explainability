# R04 real GPU protocol results — November 20, 2026

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

The constrained byte protocol completed real HF inference on both input representations. All **75 actual GPU requests** were returned: 72 cohort requests plus three longest-request qualifications. Every completion, prediction, failure and abstention remains in the evidence. These are eight context-selected physical pairs with three correlated prompt variants per arm, not 24 independent study cases.

## Integrity and execution

Return archive SHA-256: `d43ffdd8036bab5e1d8fbf56dbc2a9e55c4e43d5c562ae35fd6abc6a70fd936e` (2,377,103 bytes). All **96 extracted files** exactly match the archive; there are no missing or extra files. The runner exited 0. Frozen-source qualification verification passed for all three arms; the raw arm's qualification covers execution only and explicitly records `response_acceptance=false`. Its invalid response is not promoted to accepted output.

The two constrained evaluation receipts pass real-model acceptance. The raw receipt fails response acceptance, while generating full-denominator metrics for all 24 requests. Its 22 validation failures independently reproduce from the retained completion text. The saved raw-versus-constrained comparison was independently reconstructed and matches exactly. Machine audit: `runs/gpu-recovery-20261120-r04/postrun-analysis/r04-audit.json`. Original R03/R04 source trees, bundles, returned bytes and evaluation receipts were not edited.

## Diagnostic outcomes

“Valid” below includes abstentions. “Answered” is coverage. “Joint correct” requires both the failure mode and failed subtask, with all 24 requests in the denominator.

| Arm | Valid | Answered | Abstained | Response errors | Joint correct | At-cap explanation closures |
|---|---:|---:|---:|---:|---:|---:|
| Legacy + v4 | 24/24 | 20/24 | 4 | 0 | 3/24 | 0 |
| Columnar + v4 | 24/24 | 13/24 | 11 | 0 | 4/24 | 1 |
| Columnar raw control | 2/24 | 0/24 | 2 | 22 | 0/24 | 0 |

For the identical columnar prompts, v4 raises valid response rate from 2/24 to 24/24, answer coverage from 0/24 to 13/24, and joint accuracy from 0/24 to 4/24. Raw failures comprise 14 JSON parsing failures (12 markdown-fenced outputs, two malformed/truncated JSON objects), six evidence shape/schema failures, and two citations that do not match an observed failure sample. Three raw responses hit the output-token limit. The raw control remains strict: no historical outputs were repaired or reclassified.

Columnar v4's main variant answers 5/8 and gets the joint label right on **1/8**; baseline_2 gets 1/8 and baseline_3 2/8. Legacy v4 main also gets 1/8. The aggregate 4/24 is not a main-model accuracy claim. Conditional joint accuracy is 4/13 for columnar and 3/20 for legacy. There is no reliable ranking of representations from this small selected cohort. Exact observed citations and valid JSON establish mechanical acceptance, not causal correctness.

The new protocol is no longer all-abstention on this smoke. That observation does not establish that the old tokenizer boundary restriction caused every historical abstention. Columnar v4 contains 23 natural explanation closures and one conservative at-cap closure (an abstention); legacy contains 24 natural closures. These labels preserve the bounded decoder's semantics and do not prove the model wanted additional prose.

## Memory warning

The legacy qualification's allocator logged a failed 416 MiB allocation, then recovered in the same request. Recorded counters show **one allocator retry, zero final allocator OOMs**, a completed request, and an accepted EOS response. No request was rerun with different decoding or smaller inputs. Its peak allocated/reserved memory was 23.10/29.90 GiB; columnar qualification peaked at 22.35/29.48 GiB. These are request measurements, not qualification of every possible 65,536-token input or of training.

R04 initially measured about 30.28 GiB driver-free with zero PyTorch allocations before weights. The live process list identified only the qualification's own CUDA process. R03's earlier missing memory is still unattributed. The Flash Attention warnings arose on explicitly masked kernel checks that successfully used efficient fused SDPA; the kernel receipts show no math fallback. Deprecation/generation-flag/tokenizer notices did not prevent these accepted runs.

## Human review and next stage

Blinded columnar explanation packets contain all 24 outputs, including all eleven abstentions and the at-cap explanation. Four pseudonymous reviewer workbooks per task are prepared under `postrun-analysis/explanation-workbooks-{pick_up_object,transport_object}/`. Reviewers should receive only their workbook, never the private packet key. Both packets require one actual rating per item; one shared item per task appears in every workbook for a timing/calibration pilot. No ratings, reviewer timing or genuine preference decisions have been supplied.

The preference exporter now supports an explicit hash-bound fitting cohort while retaining its default complete-group policy. The user-approved cohort preserves the original 80-train/19-dev split, original condition identities and exact audited main prompts; packet metadata records every missing group member. Actual decisions must still be imported and validated before training.

The next [GPU runbook](ALIENWARE_RUNBOOK_03_V2_DEV.md) measures the certified v2 development cohort and collects the 80 declared train candidates. It retains 33 known context refusals among 300 intended dev requests. Training qualification, reviewed-data optimization, matched NF4 adapter evaluation, genuine explanation/preference reviews, final method freeze, held-out test inference and actual peer review remain open.
