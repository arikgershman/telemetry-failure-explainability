# R14 held-out study | December 16, 2026

**The frozen R09 model identified both the failure mode and the failed subtask in 33 of 200 pairs (16.5%).** It gained two correct diagnoses over the same prompt without the adapter and tied the failure-only LLM. The strongest result was subtask identification on inputs that fit. Diagnosing the cause remained difficult even when the model located the failure correctly.

All 200 pairs are present in all five conditions. A local CPU rescore reproduced both summary files exactly and all four metrics reports after normalizing the absolute results-directory prefix. The public CPU bundle reproduces the summary using the saved metrics, predictions, and token counts. [Reproduce the published summary](../../README.md#reproduce-the-held-out-summary)

## Full test set

Each condition used 100 pickup and 100 transport pairs. Abstentions and errors count as incorrect. A joint success requires both labels to be correct. Every correct mode prediction also identified the right subtask, so mode accuracy and joint accuracy coincide here.

| Condition | Correct mode and subtask | Correct subtask | Answered | Abstained | Over budget |
|---|---:|---:|---:|---:|---:|
| B1 rules | 0/200 (0%) | 10 (5%) | 10 | 190 | — |
| B2 failure only | 33/200 (16.5%) | 97 (48.5%) | 156 | 20 | 24 |
| B3 paired without divergence | 23/200 (11.5%) | 85 (42.5%) | 87 | 14 | 99 |
| Main paired with divergence | 31/200 (15.5%) | 90 (45%) | 90 | 9 | 101 |
| Main with R09 adapter | 33/200 (16.5%) | 95 (47.5%) | 95 | 4 | 101 |

B2 gave 61 more answers than R09 and obtained the same total correct. R09 got two pairs right that B2 missed and missed two that B2 got right. B1 answered only ten pickup cases, all with the wrong mode, and abstained on every transport case.

## Separating prompt length from diagnosis

The context window was 49,152 tokens, including a 2,048-token output reserve. The maximum input was 47,104 tokens. No prompt was truncated. The original fitting-only results use different denominators across methods. To compare the same examples, the last two columns below use the intersection of all four LLM fit sets. This is a supplementary analysis.

| Condition | Joint accuracy on its own fitting inputs | Joint on the same 99 pairs | Subtask on the same 99 pairs |
|---|---:|---:|---:|
| B2 | 33/176 (18.8%) | 33/99 (33.3%) | 77/99 (77.8%) |
| B3 | 23/101 (22.8%) | 23/99 (23.2%) | 85/99 (85.9%) |
| Main | 31/99 (31.3%) | 31/99 (31.3%) | 90/99 (90.9%) |
| R09 | 33/99 (33.3%) | 33/99 (33.3%) | 95/99 (96.0%) |

The apparent 33.3% versus 18.8% advantage over B2 disappears on the same pairs. B2 got zero additional joint successes from the 77 other inputs it could process. R09 correctly identified 18 more subtasks than B2 on shared inputs. Generalization beyond those inputs is uncertain because fit strongly depended on failure type and task.

## Where R09 succeeded and failed

| Task | Fits | Answers | Subtask correct | Joint correct | Full-set joint 95% interval | Full-set mode macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Pickup | 21/100 | 17 | 17 | 11 | 6–17% | 15.3% |
| Transport | 78/100 | 78 | 78 | 22 | 20–25% | 13.4% |

The intervals are the packaged evaluator's 1,000-resample grouped bootstrap estimates with 10 initial-condition groups per task. Each macro-F1 averages over four supported failure modes.

**Pickup.** All 21 fitting inputs were approach failures. All 29 alignment and 50 lift failures exceeded the budget. R09 answered 17 times, always selecting approach. It got 9 of the 11 fitting position cases and 2 of the 10 fitting orientation cases right. Four orientation cases drew abstentions. The 52.4% fitting joint accuracy does not describe alignment or lift performance.

**Transport.** R09 identified the correct subtask for all 78 fitting cases, across three subtasks. It got every fitting position case right. It diagnosed none of the 28 inadequate-grip or 28 early-release cases correctly. All 22 transport orientation cases exceeded the budget. The same 22 transport cases were jointly correct for all four LLM conditions.

| True mode, pooled | R09 fit / total | R09 correct / fit | R09 answers assigned this mode |
|---|---:|---:|---:|
| Position error | 33/47 | 31/33 | 73 |
| Orientation error | 10/47 | 2/10 | 22 |
| Inadequate grip strength | 28/53 | 0/28 | 0 |
| Early gripper release | 28/53 | 0/28 | 0 |

All four LLM conditions issued only position or orientation diagnoses. For R09, an always-position prediction on the 99 fitting inputs would also yield 33 correct **mode** labels. That diagnostic comparison says nothing about subtask accuracy. The 56 fitting grip and release failures show why context length alone cannot explain the low score.

## Paired comparisons

The base and R09 prompts and token counts matched on all 200 pairs. R09 turned five pickup abstentions into answers. One new answer was jointly correct (000081), and one earlier wrong answer became correct (000340). No correct diagnosis became wrong. Coverage rose by 2.5 percentage points while joint accuracy rose by 1 point.

| Full-set contrast | Joint gains | Joint losses | Difference in percentage points | Exploratory 95% interval |
|---|---:|---:|---:|---:|
| R09 minus Main | 2 | 0 | +1.0 | 0 to +2.5 |
| R09 minus B2 | 2 | 2 | 0.0 | −1.5 to +1.5 |
| Main minus B3 | 9 | 1 | +4.0 | +1.0 to +7.5 |

These supplemental percentile intervals resample paired initial-condition groups within each task, 10 groups per task, 10,000 draws and seed 723. They are descriptive, with few groups and no multiple-comparison adjustment. The gain associated with including divergence was larger than the gain from the adapter and came entirely from pickup. The small adapter change provides limited evidence for a general improvement.

## Evidence and execution

All 187 R09 evidence citations matched recorded telemetry under the automated checks. Human explanation quality and causal correctness require separate assessment.

The frozen configuration rejected 325 of 800 LLM requests for exceeding the context budget. All 475 requests within budget produced validated completions, including 47 abstentions. The local rescore reproduced the published summaries. See the [original summary](summary.md), [pair-level outcomes](pairs.csv), and [paired comparisons](comparisons.csv).
