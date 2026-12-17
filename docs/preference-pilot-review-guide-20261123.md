# Small DPO pilot: correction review

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

This is the next annotation task, after the completed R07 diagnostic ratings.
Those ratings found weak evidence and causal support, plus substantial rubric
disagreement. They did not collect preferred/less-preferred response pairs.
Here, make an explicit preference on the SAME telemetry prompt. No preference
has been filled in for you. One primary reviewer can complete these 12 items;
a second reviewer can check uncertain corrections separately.

## What to prefer

Prefer a response that is supported by the observations, locates the failure in
the correct stage, and explains the relevant deviation without inventing causes,
expected ranges, trajectories or trends. Read the supplied telemetry and exact
model input. Dataset reference mode/stage are reviewer context: matching a label
alone does not make an explanation supported. They must not be pasted into the
model's input.

Fewer unsupported claims is BETTER. A fluent response with unsupported causal
claims should lose to a grounded response. Abstention is appropriate when the
visible evidence does not support a diagnosis; it is not automatically better.
An empty sample list in one stage does not establish that the entire trace has
no observations. When judging a claimed trend or deviation, check the relevant
observed samples, stages and supplied comparison; do not invent missing values.

## How to submit each item

1. Enter a stable reviewer ID at the top of the workbook. Inspect C1, the actual
   model response, and its evidence against the visible input.
2. If you can improve it, copy C1 into the preferred-response JSON editor, edit
   it, choose the correction as preferred and C1 as less preferred, and click
   Apply. Only change claims you can justify. A correction can retain a correct
   diagnosis while repairing the explanation and citations.
3. Keep the five response fields. For status `ok`, use allowed mode/stage names
   and exact observed evidence values/timestamps. Keep the explanation within
   512 JSON-string bytes and use one or two observed failure citations for an
   answer. For `abstain`, use JSON `null` for both predictions and an empty
   evidence list. The workbook and importer validate the contract.
4. Write a short rationale stating why the preferred response is better. Use
   "No change needed / no strict preference" when there is no justified strict
   improvement; use Skip or Disputed when needed. Do not invent a bad response
   merely to obtain a pair. Nonordered decisions do not produce DPO examples.
5. Download the full decisions JSONL after all 12 items have a decision and
   rationale. Partial download is available for saving completed work. Return
   the downloaded file in this pilot's completed-reviews folder. Save downloads
   rather than relying solely on browser local storage.

Eight items retain their original train split and four retain dev; the workbook
does not reveal those assignments. Dev responses never enter optimization. If
ties/skips leave too few usable pairs, we will add fitting train/dev items rather
than repurpose evaluation cases or manufacture preferences.

Completing this workbook enables import and exact chosen/rejected token audits.
It does not by itself qualify GPU training. The source prompts fit a 49,152-token
selection budget including the existing 2,048-token output reserve. All human
corrections will be checked again before the actual reviewed-data CUDA
qualification and DPO run. The first tiny run is an execution and behavior
experiment; improvement must be measured on separate dev cases.
