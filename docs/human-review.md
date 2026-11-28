# Human explanation and preference review

The current small-pilot workflow is documented in [R08 implementation and correction review](r08-implementation-and-preference-pilot-20261122.md). Correction mode starts from one audited actual response and requires a genuine reviewer-authored improvement for an ordered DPO pair; the default comparison workflow below is preserved. Existing R07 diagnostic review packets remain valid and unchanged.

These tools prepare immutable packets and validate decisions supplied by actual
reviewers. Export never supplies ratings, and successful import preserves reviewer
assertions rather than independently establishing identity or annotation quality.
Only files listed under `reviewer_files` belong with raters. Keep the packet
manifest and private key with the analysis owner. No tool contacts a reviewer.

## Explanation review

`scripts/review_explanations.py export` accepts metadata, strict prediction JSONL,
run manifests and the exact BT directory. It samples pair identities with a
declared seed, shuffles variants, includes `ok` and `abstain` explanations, and
excludes stubs. Private keys bind items to prediction and run hashes. Source
inventories include BT bytes and are checked again when importing ratings.
Blinded records contain reference labels, failure observations, predictions,
citations and explanations, with pair/variant/backend identifiers omitted.
Explanation wording can still reveal stylistic cues to a rater.

```bash
PYTHONPATH=src .venv/bin/python scripts/review_explanations.py export \
  --metadata "$METADATA" --predictions "$PREDICTIONS" \
  --run-manifest "$RUN_MANIFEST" --bt-dir "$EXACT_BT_DIRECTORY" \
  --variants baseline_2 baseline_3 main --n-pairs 4 --seed 723 \
  --min-raters 2 --output-dir "$NEW_PACKET_DIRECTORY"
```

Reviewers copy `ratings_template.jsonl` to their own submission. Each rating
requires an actual unique annotation ID, reviewer ID and ISO-8601 time with an
explicit timezone. Scores are integers 1 through 5, with 5 best in every
dimension: factual consistency, absence of unsupported claims, evidence support,
appropriateness of abstention, causal support, and clarity/completeness. Missing
ratings are not zero. Causal support is not applicable for abstention;
abstention appropriateness is not applicable for `ok`; evidence support is not
applicable without citations. Each not-applicable value requires a reason.

```bash
PYTHONPATH=src .venv/bin/python scripts/review_explanations.py import \
  --packet "$PACKET_DIRECTORY" --ratings "$FIRST_REVIEW" "$SECOND_REVIEW" \
  --output "$NEW_REPORT_JSON"
```

Import rejects stale hashes, changed sources, duplicate ratings/annotations,
unknown fields, out-of-range scores and missing reviewer provenance. Reports
retain actual rater counts, incomplete items, means and not-applicable counts.
A score range of two or more marks an item disputed under the default declared
policy. Completion requires enough raters for every item and resolution of all
disputes. Optional `--adjudications` contains separate Rating records, plus
`annotation_ids` binding every independent source rating for that disputed item
and a rationale in `notes`. Independent ratings remain intact. One reviewer
does not establish inter-rater agreement.

The real v3 smoke packets in
`runs/completion-20261119-r01/review-pick_up_object` and
`runs/completion-20261119-r01/review-transport_object` contain all 24 actual HF
abstention explanations. Adjacent status reports record zero submitted ratings
and `explanation_review_complete=false`. These packets do not establish the
final representative dev/test review protocol.

## Prospective preference review

`scripts/prepare_preference_review.py export` takes an explicit candidate cohort,
grouped dataset manifest, exact BT root, required declared experiment scope and
seed. That cohort defines the annotation budget. It requires nonempty train/dev,
includes all manifest pairs in selected `(task, initial_condition_id)` groups
for every intended variant, and refuses test identities before prompt creation.
Private manifest counts expose tasks, failure modes and condition groups so the
owner can check intended stratification. A bounded engineering pilot does not
establish a scientifically powered study cohort.

Candidate input JSONL rows contain `task`, `pair_id`, `model_variant`, and
`candidates`. Each candidate has a structured response JSON string in `response`
and explicit `source`. Valid sources are:

- `{"kind":"model_output","prediction_file":"...","run_file":"..."}`:
  the actual HF prediction must match the candidate, and its run request must
  bind the exact prompt. Stub and synthetic runs are refused.
- `{"kind":"proposed","proposal_id":"...","rationale":"..."}`:
  an honestly labelled proposal on the actual BT. It supplies no reviewer
  assertion or preference ordering.

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_preference_review.py export \
  --bt-dir "$BT_ROOT" --candidates "$CANDIDATES_JSONL" \
  --manifest "$DATASET_MANIFEST" --scope "$DECLARED_SCOPE" \
  --prompt-serialization telemetry_columnar_v1 --seed 723 --min-raters 2 \
  --output-dir "$NEW_PACKET_DIRECTORY"
```

Blinded packets contain exact variant-specific inference messages, BT/prompt
hashes and seeded candidate order. Private files retain task-local identity,
split/group and source-run/completion provenance. No storage label, review
metadata or split identity enters model messages.

Reviewers fill `decisions_template.jsonl` with actual provenance and rationale.
`decision` is `prefer`, `tie`, `skip`, or `disputed`. Preferences supply exactly
one candidate ID or corrected structured response for each choice. Both responses
must satisfy the strict structured and exact observed-citation contract and
differ after canonical JSON normalization. Invalid JSON never silently becomes
a DPO negative.

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_preference_review.py import \
  --packet "$PACKET_DIRECTORY" --decisions "$ACTUAL_DECISIONS_JSONL" \
  --output-dir "$NEW_IMPORTED_DIRECTORY"
```

Missing, skipped, tied and disputed decisions remain visible. Conflicting
independent orderings require further actual review; the importer does not
invent adjudication. Only completed packets with nonempty reviewed train/dev
for every intended variant publish `reviewed.jsonl`. Partial accepted rows are
inspectable with `packet_review_complete=false`; training formatting refuses
them. Provenance binds exact manifest/group/split, BT/prompt bytes, packet
manifest, candidate sources and actual annotation IDs. Changed bytes require
revalidation; changed BT/prompt/response content requires genuine re-review.
Never rewrite hashes to make an old annotation follow changed input.

Run `scripts/prepare_dpo_data.py` afterward with the same
`--prompt-serialization` and template directory. It uses the common inference
prompt API and records effective serialization, preserving exact prompt equality
in DPO and chosen-only SFT exports. Provenance remains in sidecars. Synthetic
demo formatting remains separate and cannot qualify genuine optimization.
