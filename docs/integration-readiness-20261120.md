# Integration readiness after cross-agent reconciliation — November 20, 2026

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

Updated November 21: R05 independently verifies **349 real HF generations** (267 dev, 80 train candidates, two qualifications), with every one of 33 expected context refusals retained. Dev generation acceptance passes; full-cohort model acceptance remains false because eleven pairs per LLM variant cannot fit. There are no response-validation errors, unexplained generation failures or missing predictions. See [the current R05 results and three-day progress report](progress-and-r05-results-20261121.md).

Main answers 60/100 dev pairs and gets the joint mode/subtask label correct on 15/100. Its +4-point lead over failure-only Baseline 2 has a grouped paired 95% interval of −3 to +10 points; a reliable advantage is not established. Genuine review, target-GPU training qualification, reviewed optimization, matched adapter evaluation, the sealed held-out study and final peer review remain open.

The next work is suitable alternative candidates and actual review for the verified 80-train/19-dev source cohort, plus a bounded training-runtime/capacity pilot. R05 needs no rerun. Historical preparation evidence below is retained with its original scope; it is not the current completion claim.

## Earlier CPU freeze and preservation

Code/configuration revision: `3a93576a173fba3fa3ef06f08426b914b6ca5644`. The exact 253-file Git archive and SHA-256 inventory are at `runs/continuation-20261120-r02/validated-source.{tar,json}`. Execute return verification with that frozen source, as the runbook specifies.

The other agent's incoming work was preserved at `00fb97a` plus the 247-file incoming snapshot. Integration commits preserve its implementation and add tested boundary corrections. Original dataset-v1 bytes, historical GPU artifacts, model caches and original plan/checklist identities were retained. Nothing was pushed or sent to other people.

Corrections include decoder/config/runtime matching in protocol comparison; consistent QLoRA qualification hashes; recorded frozen-reference caches; complete prompt/EOS audits; versioned decoder-compatible training response serialization; safe NF4 adapter validation; multi-candidate review workbooks with sufficient rater allocation; separate parser-error/model-error accounting; an explicit common physical cohort; and producer-bound initial-condition groups for fresh uncertainty scoring. See the [reconciliation](continuation-reconciliation-20261120.md) for scope and rationale.

## Completed verification

| Check | Verified result | Evidence under `runs/continuation-20261120-r02/` |
|---|---|---|
| Full frozen suite, `HF_TINY_NATIVE=1 TRACK2_REAL_SIM=1` | **1,652 passed; 2 optional training tests skipped in the main environment** | `validated-full-native.log` |
| Separate pinned training environment, `TRAINING_TINY_NATIVE=1` | **33 passed**, including the two main-environment skips | `release-training-tests.log`; model/training files are identical in the final frozen source |
| Real tiny CPU QLoRA loss engine | Two optimizer updates; frozen base/reference checks and adapter/optimizer save/reload pass | `release-tiny-qlora-engine/training_qualification.json`; explicitly synthetic, unquantized, GPU-unqualified |
| Native MuJoCo integration | 18 accepted pairs across both tasks/four modes; 76 repeated executions; 72 predictions and 31 plots | `release-native-integration/integration_manifest.json` |
| Native integration context negatives | 44 stub completions and 10 explicit refusals across 54 requests | Same receipt; `model_complete=false`; 13 observed matching prehistories, five unavailable |
| Clean source checkout | 99 core tests and mock CLI integration pass without ignored assets/data; existing Mac dependencies used | `validated-clean-checkout.json`, `validated-clean-tests.log`, `validated-clean-mock/` |
| Transfer inference-to-scoring rehearsal | All 24 synthetic requests accounted for; all four variants score; four recorded groups/task, 1,000 bootstrap repeats | `validated-columnar-evaluation/evaluation_receipt.json` |
| Extracted transfer | All **342 file hashes** match; no extra/missing files; all three bundles verify without original dataset/assets | `transfer-extraction-verification-r03.json` |
| Environment consistency | Both Mac and isolated training `pip check` pass | `*-pip-freeze.txt`, `*-pip-check.txt` |

The main frozen-suite command was run from `validated-source` using the existing Mac `.venv`, with `PYTHONPATH=src HF_HUB_OFFLINE=1 HF_TINY_NATIVE=1 TRACK2_REAL_SIM=1`. Training checks used the separate `/private/tmp/telemetry-training-qualification-20261120` environment. These checks load random tiny models where declared; they do not establish target-GPU NF4 compatibility or project-model training.

The earlier R02 transfer is retained and marked **superseded, do not execute**. Its actual scoring rehearsal exposed missing fresh group IDs. R03 copies the verified producer conditions, and its complete scoring rehearsal passes. Development-time failed setup/test receipts are retained; they are not counted as accepted verification.

Representative native telemetry and synthetic comparison plots were visually inspected. Historical explanation workbooks render from verified reviewer-visible files; their generated JavaScript passes syntax checking. No human scores or preferences have been supplied by the agent.

## Certified study source and explicit coverage

Dataset-v2 passes all five certification gates, with **2,000 matched run records, zero mismatches**, and 1,190 fresh replay executions after representative replay. Handoff manifest SHA-256:

`fa133810dcd7d20aba65ef9a8fee03151ef0bae2c522451ff6455ca92414d528`

The 1,000 enriched BTs and dev-only parser selection are documented in [dataset-v2 certification](dataset-v2-certification-20261120.md). Grouped splits remain 700/100/200. Mechanical certification and parsing cover all splits; test predictions, human decisions and method-selection results have not been opened. V2 does not certify historical v1 or supply its missing original records.

At context 65,536 with 2,048 output tokens reserved, **267/300** dev variant requests fit. All **33 refusals** remain in the full evaluation cohort. Main prompts fit for 617/700 train pairs and 89/100 dev pairs. Lossless serialization does not guarantee complete cohort coverage or practical training memory.

The user-approved prospective preference cohort contains **80 train + 19 dev pairs** across ten existing groups. Nine groups are complete; the transport dev group contains 9/10 pairs. `prospective-preference-cohort.json` records exclusions and exact audited prompt hashes. It is not reviewed data or a GPU-qualified training cohort; genuine reviewer timing and measured memory can require a smaller declared packet.

Those earlier prepared bundles were superseded by the separately frozen R05 bundles. R05 has now returned and verified; see the current report for its exact source and return hashes.

## Baseline 1 dev audit

The unchanged rule configuration was scored on all 100 certified v2 dev pairs, using only its permitted failure observations. This is a dev diagnostic, not a test result or a threshold-tuning claim.

| Task | Intended pairs | Answered / coverage | Correct mode and subtask / full cohort | Conditional joint accuracy |
|---|---:|---:|---:|---:|
| Pickup | 50 | 7 / 14% | 1 / 2% | 1/7 |
| Transport | 50 | 0 / 0% | 0 / 0% | Undefined |

There are no errors, invalid records or missing outputs. Supported citations do not establish causal correctness. Actuator effort, contact force and gripper closure must retain their measured meanings; absent desired-pose/target information cannot be filled from labels. The [observable audit](baseline-1-observable-audit-20261119.md) remains applicable. Per-task metrics, grouped uncertainty and plots are in `baseline1-v2-dev-<task>/`.

## Historical R03 transfer (completed attempt; preserve only)

Transfer: `runs/continuation-20261120-r02/transfer/milestone-v4-20261120-r03.tar.gz` (**10,552,007 bytes**).

SHA-256: `d6c7abb02e7f01ba2acfb251314ee267ae59bce34ff6f42a061d41783a5ed32c`.

It contains the frozen source and three matching eight-pair / three-view bundles: legacy-input v4, columnar-input v4 and the strict unconstrained columnar control. Input bytes match between the columnar arms. Longest input counts are 56,474 for legacy and 50,649 for columnar. The user-executed script performs the kernel probe, each arm's longest-request qualification, then 24 requests/arm: **75 HF requests total** including qualifications. It preserves raw completions, abstentions, model errors, parser errors and failed stages, and packages results on failure.

Follow [the runbook](ALIENWARE_RUNBOOK_01_V4_PROTOCOL.md) for exact Mac upload, Alienware execution and Mac return/scoring commands. No direct agent SSH execution is needed. The isolated QLoRA profile remains a candidate until genuine CUDA operations qualify it; its synthetic probes cannot substitute for reviewed-data optimizer evidence.

The [88-row disposition ledger](todo-disposition-20261120.json) retains all original checkbox identities: 80 checked scopes and eight open requirements. It explicitly preserves historical v1 gaps and all applicable external acceptance gates. Actual peer integration review remains required; this document and agent testing do not supply it.
