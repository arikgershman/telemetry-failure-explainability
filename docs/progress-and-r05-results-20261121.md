# Progress and verified R05 results — November 21, 2026

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

Subsequent preparation is ready: [R06 review packets and the bounded NF4 capacity pilot](r06-preparation-and-capacity-20261121.md). R05 results below remain unchanged; genuine reviewer decisions and target-GPU training acceptance remain pending.

R05 completed the declared development inference and train-candidate collection. Every fitting request generated an accepted response; the 33 known context refusals were preserved. The project now has certified study data, independently verified real-model development results and actual sources for the prospective preference cohort. It does not yet have reviewed training data, a GPU-qualified training configuration, a trained project adapter, a held-out study or final peer approval.

## 1. Independent R05 return verification

Frozen executable source: `6140d6c1b6d9aa9c8fa51f9525fc96f10f37776d`. Return archive SHA-256:

`bdb10b7e4a1b9a451118b810ad068a9e9fdfde0914fda464d3f4b07c492d0018`

The 10,275,577-byte archive contains **63 files**. All extracted bytes match it exactly; no files are missing or extra. Both longest-request qualifications independently verify against the frozen bundles. Their copied receipts match, and the qualification completion text equals the repeated cohort completion for the same request in both arms. The runner exited 0. Stored outputs, evaluation receipts, bundles and historical source archives were not edited.

| Scope | Intended cohort requests | Actual cohort completions | Context refusals | Response-validation errors | Result |
|---|---:|---:|---:|---:|---|
| Dev, three LLM variants | 300 | 267 | 33 | 0 | Passed with declared context refusals |
| Train main candidates | 80 | 80 | 0 | 0 | Passed |
| Longest-request qualification | 2 | 2 | 0 | 0 | Both passed |

That is **349 real HF generations**, 33 refusal predictions and complete accounting of all 380 intended cohort requests. All 347 cohort completions ended with EOS. Recorded cohort inference time was about **106.8 minutes**, excluding qualification and transfer overhead. Rule-baseline outputs were computed separately on the Mac and are not counted as GPU generations.

The dev receipt's `real_generation_acceptance=true` establishes acceptance of its real fitting generations. Its `real_model_acceptance=false` conservatively requires complete intended-request coverage; 33 requests could not fit. It does not indicate a crashed job, invalid generated JSON or an unexplained GPU failure. Each LLM variant retains all 100 dev pairs in scoring: 89 generated responses and eleven explicit context refusals. Four pickup and seven transport pairs exceed budget in every LLM view. No telemetry was truncated.

Machine evidence: `runs/study-expansion-20261120-r05/postrun-analysis/r05-audit.json`. The original per-task evaluation receipts and metrics remain in `evaluation-{v2-dev-columnar,v2-preference-train-main}/`.

## 2. Development quality

Every row below covers the same **100 intended dev pairs**. “Joint correct” requires both failure mode and failed subtask. Context refusals count as errors in the generic metric files; they are separated here because every one was predicted by CPU preflight. There are no other errors, invalid records or missing predictions.

| Variant | Answered | Abstained | Context refused | Joint correct / full cohort | Joint correct / answered | 95% grouped interval for full-cohort joint accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline 1: rules | 7 | 93 | 0 | 1% | 14.3% | 0%–3% |
| Baseline 2: failure only | 22 | 67 | 11 | 11% | 50.0% | 4%–18% |
| Baseline 3: paired observations | 53 | 36 | 11 | 4% | 7.5% | 0%–9% |
| Main: paired observations + divergence | 60 | 29 | 11 | 15% | 25.0% | 8%–22% |

Main has the highest observed full-cohort joint accuracy, **15/100**, with 60% answer coverage. Of the 60 answers, 15 have the correct joint label and 45 do not. Its per-task joint accuracy is **4/50 pickup (8%)** and **11/50 transport (22%)**. Across tasks, mode accuracy is 18% and subtask accuracy is 23%. Valid JSON and exact observed citations therefore still do not establish a dependable causal diagnosis.

Baseline 2 is more selective: eleven correct joint labels among 22 answers (50% conditional accuracy), compared with main's fifteen among sixty (25%). Main's four-point full-cohort advantage over Baseline 2 has a paired grouped 95% interval of **−3 to +10 percentage points**. These data do not establish a reliable improvement over that baseline. Exploratory main-minus-Baseline-3 and main-minus-rules intervals are +3 to +19 and +6 to +21 points, respectively. These are development comparisons, not held-out claims.

Intervals use the existing frozen evaluation functions: 1,000 paired/unpaired resamples of whole `(task, initial_condition_id)` groups, seed 723, ten groups. Each initial condition contributes its complete dev group; task-local pair IDs are prefixed before pooling to avoid collisions. The full cohort includes every refusal and abstention. No thresholds, labels or predictions were changed to improve scores.

A summary figure is at `runs/study-expansion-20261120-r05/postrun-analysis/r05-dev-summary.{png,svg}`. Existing task-level plots, confusion matrices, citation checks and metrics remain in the original evaluation directories.

## 3. Memory and completion behavior

The qualification allocation warning recovered inside the original request. Both qualifications and every fitting cohort request completed. CUDA allocator snapshots record retries, including a maximum cumulative count of 14 within the dev pickup process, with **zero final allocator OOMs**. No request was silently shortened or repeated with changed settings. Peak allocated memory across qualification and cohort requests was about 22.53 GiB, with roughly 29.89 GiB peak reserved. This qualifies the measured inference requests, not training or every hypothetical full-window input.

Dev explanations contain 266 natural closing choices and one conservative at-cap closure. The 80 train candidates contain 74 natural closures and six at-cap closures. They remain reviewable outputs; these termination labels do not certify factual correctness or semantic completeness. Genuine explanation ratings are still absent.

## 4. Progress over November 19–21

| Date | Established progress | What the evidence does not establish |
|---|---|---|
| Nov. 19 | Preserved the substantial baseline and historical GPU outputs; independently recovered the 24-request v3 smoke; recorded the 88-item plan and source snapshots; baseline native suite had 1,358 passing tests. | Every v3 LLM output abstained. Historical dataset-v1 and the old training profile were not certified/qualified. |
| Nov. 20 | Reconciled cross-agent changes; repaired calibration; introduced versioned physical acceptance and recorded producer inputs; generated 1,000 v2 pairs; completed representative/full replay and certified v2; published enriched BTs and grouped 700/100/200 splits. Implemented and tested the byte-aware JSON protocol, lossless shared serialization, strict review/data/adapter tooling and QLoRA loss engine. R04 returned 75 real generations, with both constrained arms accepted and raw errors retained. | R04 was an eight-pair bounded smoke. CPU tiny-model/optimizer tests and adapter plumbing did not qualify target-model GPU training. |
| Nov. 21 | R05 returned 349 real generations and all declared refusals; the entire dev cohort is scored across four variants; 80 real train candidates are available; all 99 planned review-source prompts/completions independently match their frozen identities. | Candidates are not human preferences. No project optimizer run, trained adapter, final test inference or actual peer review has occurred. |

Dataset-v2 has **500 pairs/task**, independently measured terminal outcomes and recorded producer/timing inputs. Its five certification gates pass, with 2,000 matching stored run records, zero mismatches, and 1,190 fresh replay executions over 595 unique episode inputs after representative replay. The approved v2 study does not retroactively certify historical v1. Original v1's unsaved runtime/origin/terminal records remain historical limitations.

The latest source freeze's full native suite has **1,670 passing tests and two separate-training-environment opt-in skips**. Earlier isolated pinned training checks passed 33 tests, including those optional tiny-model operations. They remain CPU/synthetic engineering evidence. No new executable code was changed during this R05 audit; this report does not claim a new training qualification or a new full-suite run.

## 5. What remains, in dependency order

1. **Construct and complete genuine review packets.** The declared 99-case cohort has verified real model sources: 80 train and 19 dev, with 57 answers and 42 abstentions. It preserves ten original groups; nine are complete and transport dev condition 0 is 9/10 (excluded pair `000310`). Each preference item still needs suitable alternative candidates or a reviewer-authored response, followed by actual named/pseudonymous reviewer decisions. Import and validate those decisions; a source index is not an exported preference packet or reviewed data. Measure actual reviewer time before setting the final annotation budget. R04's 24-item blinded explanation workbooks are already prepared; genuine explanation ratings remain pending as well.
2. **Qualify practical target-GPU training while review proceeds.** Pin a compatible NF4/BF16 training runtime, audit the complete chosen/rejected sequences and measured context coverage, and run actual forward, adapter-disabled reference, backward, optimizer, save and reload operations. A synthetic length probe can inform capacity but cannot substitute for reviewed-data qualification. The current candidate profile has not passed these operations on the Alienware; inference success does not qualify it.
3. **Train and evaluate the adapter.** Start with a small genuine reviewed-data optimizer smoke, then run the declared experiment. Verify changed adapter parameters, frozen base/reference behavior, exact provenance and save/reload. Compare adapter-enabled and adapter-disabled runs with matching NF4 quantization, BF16 compute, runtime, inputs and decoding. Keep that comparison distinct from these unquantized BF16 four-variant baselines. Complete automated dev scoring and actual human explanation review.
4. **Freeze and run the held-out study.** Finalize representation, decoding, abstention/selection rules, training settings and evaluation protocol before opening test model results. Test has 200 grouped pairs; its model predictions remain sealed. Preserve every refusal, abstention, invalid response and error in the intended denominators.
5. **Finish integration evidence and actual peer review.** Repeat clean-checkout reproduction for the final executable state, assemble exact commands/counts/hashes/plots and reviewed results, reconcile each original checkbox against evidence or the approved v2 scope, and obtain another member's real integration review. The current 80/88 checkbox count is not a meaningful percentage of experimental completion; the remaining items contain substantial human and GPU work.

The immediate workflow is review-packet construction and a bounded training-capacity/runtime pilot. **R05 does not need a rerun.** Current context exclusions are a reported study limitation under the approved lossless policy, not permission to truncate inputs or drop cases. No new GPU transfer or training run was launched as part of this status audit.
