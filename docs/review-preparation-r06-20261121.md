# R06 genuine preference-review preparation

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

**November 22: hold bulk preference annotation.** No reviews have been completed. The [current approach](r06-findings-and-review-approach-20261122.md) starts with a small diagnostic pass over actual outputs, then improves candidate contrasts before committing the full review budget. Reviews are required before genuine reviewed-data optimization; the synthetic capacity retry can proceed independently. The packet and instructions below remain historical preparation evidence.

The declared cohort contains **99 items: 80 train and 19 dev**. It preserves the original task/initial-condition grouping. Nine selected groups are complete; transport dev condition 0 contains 9/10 pairs, excluding `000310` under the approved fitting-pair policy. No test item is included.

Every item now has its actual R05 main response and one explicitly proposed conservative alternative. The alternative copies previously uncited exact observations into its explanation and abstains from assigning an initiating cause. The existing output protocol requires an abstention's structured `evidence` array to be empty; the private preparation audit retains the exact rows grounding those literal prose references. There are **57 diagnosis-versus-uncertainty comparisons and 42 abstention evidence-summary comparisons**. The latter compare explanation specificity and support, not competing causal labels. Proposed alternatives may abstain unnecessarily; they are not presumed correct, preferred or rejected. Fixed writing style may reveal provenance despite randomized candidate order, so this is source blinding with stylistic limitations.

The preparation verifies the original raw completion, parsed prediction, run manifest, BT, prompt, cohort, grouped split and source hashes. It never turns a diagnostic ground-truth label into a proposed preference. No human decisions, training export or training eligibility have been created.

## Reviewers: begin with a timing pilot

Four independent reviewer workbooks are at:

```text
runs/training-capacity-20261121-r06/preference-workbooks/workbook_reviewer_1.html
runs/training-capacity-20261121-r06/preference-workbooks/workbook_reviewer_2.html
runs/training-capacity-20261121-r06/preference-workbooks/workbook_reviewer_3.html
runs/training-capacity-20261121-r06/preference-workbooks/workbook_reviewer_4.html
```

Each HTML is standalone and can be opened locally. Give each person only their HTML and these neutral instructions. Keep `candidate-preparation/`, `preference-packet/private_key.jsonl`, source indices, candidate source mappings and capacity audit private. The HTML contains source-blinded observations and candidates, with the full prompt payload available for inspection. Reviewer IDs can be replaced with stable pseudonyms; do not impersonate another reviewer.

The ready-to-share ZIPs are `runs/training-capacity-20261121-r06/reviewer-packets/reviewer_{1,2,3,4}.zip`. Each contains only that person's HTML and a neutral `READ_ME.txt`. Do not send this coordinator guide or the private provenance directories as part of source blinding. The shared timing items are **P0023, P0027, P0035 and P0070**. They are a seeded timing sample, not a representative accuracy or reliability study.

First review the **four shared items** listed in `review-handoff.json` in the run directory. Find their item IDs in the workbook. Time the task from starting the first item until completing the fourth, including telemetry inspection and writing rationales. Save the actual seconds and reviewer ID separately. Use **Download completed items** to return those four decisions without filling other items. Do not mark untouched items as skipped to satisfy a form. Local browser storage is convenient, but the downloaded JSONL is the durable record.

Judge whether the response is supported by the visible observations, whether its citations are relevant and exact, whether its causal claim is justified, and whether abstaining is appropriate. A cautious response is not automatically better. Select a strict preference only when defensible; ties and skips are valid outcomes. Give a brief grounded rationale for every decision. Candidate IDs are randomized and have no meaning across items. Do not use hidden dataset labels or confer on shared items before submitting independent decisions.

Measure actual timing before committing to all 99 items. The existing 30-minute/person budget permits approximately `floor(1800 / measured_seconds_per_item)` decisions per person; subtract the timing pilot already spent, and account for shared duplicate ratings. If four people complete the declared allocation, there are **111 assignments**: four shared items rated by all four, plus 95 unique items. The workbooks contain 27 or 28 items each. The packet requires one reviewer per ordinary item; agreement estimates therefore concern only the shared items, not all 99 items. A smaller follow-up cohort must be declared and source-bound explicitly, preserving original split/group identities and reporting incomplete coverage.

The full-download button checks that every assigned item has an actual decision and rationale. It can be used after continuing from the pilot. Import the final full files once; do not import a pilot file and a superseding full file from the same reviewer together, since duplicate reviewer/item annotations are rejected.

## Genuine corrections and import

The workbook supports preference, tie and skip. The importer also supports genuine reviewer-authored corrections through the packet's JSONL decision schema: use `decision=prefer` and supply each side as either its candidate ID or a corrected structured response (`chosen_response` / `rejected_response`), never both. Retain the real reviewer/timestamp/rationale and unchanged item/BT/prompt hashes. See `PreferenceDecision` in `models/preference_review.py`. Do not relabel a proposed candidate as a reviewer correction. Corrected responses receive exact citation/protocol and complete-sequence audits before training.

After actual decisions are returned, place their files under the run's `human-decisions/` directory. The following example imports four completed files; use their real filenames, and do not execute it with blank templates:

```bash
ROOT=/Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability
RUN="$ROOT/runs/training-capacity-20261121-r06"
export PYTHONPATH="$RUN/source/src"
"$ROOT/.venv/bin/python" "$RUN/source/scripts/prepare_preference_review.py" import \
  --packet "$RUN/preference-packet" \
  --decisions "$RUN/human-decisions/decisions_reviewer_1.jsonl" \
    "$RUN/human-decisions/decisions_reviewer_2.jsonl" \
    "$RUN/human-decisions/decisions_reviewer_3.jsonl" \
    "$RUN/human-decisions/decisions_reviewer_4.jsonl" \
  --output-dir "$RUN/imported-preferences"
```

Partial pilot decisions can be imported into a separate fresh diagnostic output to assess timing/coverage; the missing decisions keep training blocked. Actual disagreements need adjudication. Ties and skips remain reported and do not become fabricated DPO orderings. The usable training count may be below 99 and must be measured after import. Reviewed training data then needs a new exact sequence audit and GPU qualification, even if the synthetic capacity pilot succeeds.

R04's 24-item explanation workbooks remain available separately. These preference decisions do not substitute for explanation rubric ratings or actual integration peer review.
