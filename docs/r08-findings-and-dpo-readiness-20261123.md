# R08 return, diagnostic feedback and the first reviewed-data pilot

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

We can prepare a small DPO experiment now, but the completed diagnostic files
contain **zero DPO preference pairs**. The earlier diagnostic packets asked for
absolute rubric scores, not a preferred correction versus a rejected response.
All eight diagnostic cases also belong to the original dev split. We preserve
that split and the submitted ratings. They inform the review protocol; they do
not become optimizer examples.

## Evidence from the return

The frozen R08 verifier independently passes the returned artifact and source
checks. All 49 returned files also match the checksummed tarball byte for byte.
The full synthetic run failed, but these lengths individually completed real
forward/backward, optimizer updates and adapter save/reload:

| Complete sequence length | R07 | R08 |
| --- | --- | --- |
| 24,576 | Passed | Passed |
| 32,768 | Passed | Passed |
| 49,152 | CUDA OOM | Passed |
| 57,344 | Not attempted | CUDA OOM in policy forward/backward |

At 49,152, R08 used about 28.52 GiB allocated / 29.63 GiB reserved at peak,
with five allocator retries and zero allocator OOMs recorded for the shape.
This is a demonstrated workload, not a guarantee of arbitrary real-data fit.
The 57,344 failure had only about 182 MiB reserved but unused in the final error;
the allocator retry does not remove the GPU's physical limit. Failure stats,
summary and snapshot are present and hashed. The active native allocator and
`PYTORCH_ALLOC_CONF=expandable_segments:True` were verified.

There is no need for another broad capacity-only R09 before collecting actual
preferences. R08 remains explicitly ineligible as a project-training receipt.
Use the same R06 training environment and allocator policy for the eventual
reviewed-data qualification and training. No package reinstall is needed based
on this return. Match the source, config, export and runtime for those two steps.

## What the reviews establish

Both task packets import successfully: 16 ratings each, four ratings per item,
no missing items, no notes or corrections. All eight items trigger the existing
rubric disagreement threshold; no adjudications were supplied. The reports
therefore retain `explanation_review_complete=false`. This distinguishes fully
submitted forms from a settled final evaluation. It does not prevent us from
preparing a new train/dev preference pilot.

| Mean rubric score (5 is best) | Pickup | Transport |
| --- | ---: | ---: |
| Factual consistency | 1.375 | 2.563 |
| Evidence support, answered items | 1.250 | 1.500 |
| Causal support, answered items | 1.500 | 1.750 |
| Abstention appropriateness, abstaining items | 1.375 | 1.750 |
| Clarity/completeness | 2.750 | 2.625 |

These are eight deliberately selected diagnostic cases, not a representative
accuracy estimate or 32 independent model examples. Two transport cases also
share identical model prompts and outputs. Readable prose is not sufficient:
the feedback prioritizes grounded explanations, supported claims and correct
stage localization. The `unsupported_claims` rubric also uses 5 as best; large
reviewer differences could reflect different interpretations, but without notes
we cannot establish that or reverse anybody's scores. The next guide explicitly
states that fewer unsupported claims is better.

## The released correction packet

`runs/preference-pilot-20261123-r09/` supersedes the **unreviewed draft** at
`runs/preference-pilot-20261122-r08/` for the next annotation task. The older
57,344-budget draft is retained unchanged and should not be reviewed now.
The new packet has eight train and four dev items, balanced across tasks, with
four represented training failure modes per task. Selection uses original
train/dev identities, source status, mode/group diversity and length; it does
not select by diagnosis correctness or open test predictions. Partial group
coverage is recorded explicitly.

The locked tokenizer freshly verifies every exact source prompt, actual
completion, prompt prefix and rendered EOS. The largest prompt plus the existing
2,048-token output reserve is **48,826**, within a **49,152** selection budget.
Human edits are not yet token-audited. The new
`configs/training-qualification-qlora-pilot-49k-v1.yaml` enforces that complete
sequence ceiling without changing the prior NF4/LoRA/optimizer settings.

Open `workbooks/workbook.html`, read the embedded instructions, and make a real
correction/preference or a nonordered decision with rationale for each item.
One primary reviewer is sufficient for this pilot's declared minimum. An
additional check of uncertain corrections is useful; repeating all four ratings
on every item is not required. Save the downloaded decisions in this pilot's
`completed-reviews/` folder. The standalone ZIP contains only reviewer material.
No preferred response, rejected response or human assertion has been invented.

Reproduction (use an absent output directory):

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_correction_pilot.py \
  --cohort runs/continuation-20261120-r02/prospective-preference-cohort.json \
  --source-index runs/study-expansion-20261120-r05/postrun-analysis/review-candidate-source-index.json \
  --manifest runs/dataset-v2-certification-20261120/handoff/dataset_manifest.json \
  --bt-dir data/processed/production-v2-20261120 \
  --tokenizer-dir data/raw/tokenizers/llama31-8b-0e9e39f \
  --context-tokens 49152 \
  --review-guidance docs/preference-pilot-review-guide-20261123.md \
  --output-dir runs/preference-pilot-20261123-r09
```

## From actual decisions to DPO

Import the actual downloaded file, using its real filename:

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_preference_review.py import \
  --packet runs/preference-pilot-20261123-r09/packet \
  --decisions runs/preference-pilot-20261123-r09/completed-reviews/decisions_reviewer.jsonl \
  --output-dir runs/preference-pilot-20261123-r09/imported
```

Only proceed if the import publishes `reviewed.jsonl` with
`training_acceptance=reviewed_annotations_supplied`. Missing/disputed decisions
remain unresolved; ties/skips create no DPO ordering. If usable train/dev pairs
are insufficient, add fitting cases rather than fabricate preferences.

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_dpo_data.py \
  --bt-dir data/processed/production-v2-20261120 \
  --preferences runs/preference-pilot-20261123-r09/imported/reviewed.jsonl \
  --manifest runs/dataset-v2-certification-20261120/handoff/dataset_manifest.json \
  --config configs/training-data-v2.yaml \
  --prompt-serialization telemetry_columnar_v1 \
  --response-serialization observed_json_v2 \
  --output-dir runs/preference-pilot-20261123-r09/formatted

PYTHONPATH=src .venv/bin/python scripts/qualify_training.py \
  --data-dir runs/preference-pilot-20261123-r09/formatted --variant main \
  --config configs/training-qualification-qlora-pilot-49k-v1.yaml \
  --tokenizer-dir data/raw/tokenizers/llama31-8b-0e9e39f \
  --output-dir runs/preference-pilot-20261123-r09/cpu-input-check
```

These commands are a handoff, not claimed executions: actual decisions are
still absent. The formatter notes file points to the general 65,536 candidate;
the explicit 49,152 config above is the authoritative pilot execution ceiling.
Next package the exact source/config/verified export for the Alienware, perform
genuine `qualify_training.py --run`, and run `train_adapter.py --run` against that
exact successful receipt. Preserve allocator settings and reuse the installed
R06 `.venv-training`. A new export/config/source requires new qualification.

With eight ordered train pairs, the unchanged one-epoch/accumulation-eight
settings produce only one optimizer update. This first run proves execution;
it cannot establish meaningful model improvement. Evaluate generated dev
responses against the matched adapter-disabled NF4 control, not only the older
BF16 model outputs. Dev preference loss alone is not explanation-quality proof.
Check diagnosis, stage, evidence support, unsupported claims and abstention.

For the three-week schedule, use the tiny run to validate the loop, then collect
a larger useful batch (for example 24–40 cumulative train pairs) before another
substantial experiment. Train later adapters from the same pinned base/fixed
reference on all accumulated train preferences; do not rely only on the latest
eight or blindly continue an old adapter. Keep a stable separate dev set and
test sealed until the final evaluation. Generate new annotation candidates only
from train identities; evaluate dev without moving it into training.

## Verification

Fresh reports are under `runs/r08-findings-20261123/`; packet preparation hashes
and source-only token audits are in the new pilot directory. The targeted
correction/review/import/format suite passed **99 tests**, including generated
JavaScript execution, fixture correction import and prompt preservation. Another
**103 training/qualification/capacity/transfer tests passed**, with three opt-in
tiny-runtime tests skipped. Those three had passed in the previous pinned CPU
verification; no new CUDA acceptance is inferred. The actual released workbook's
JavaScript also validates all 12 source responses and refuses blank downloads.
No real project DPO, new GPU qualification or improvement measurement is claimed.
