# R09: reviewed DPO and matched before/after dev evaluation

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

This is a real preference-training experiment, following R08's successful
49,152-token synthetic workload. It is staged while the new correction reviews
are pending. The stage contains no training preferences and cannot launch.
Finalization imports the actual completed decisions, performs the exact CPU
token audit, and creates the runnable transfer. Do not run a capacity-only R09.

The active annotation packet remains
`runs/preference-pilot-20261123-r09/`. Its packet ID is
`2a015cd7f68fccf84225fba872b8f3f0205eba4e75e3acc359d3eb719e013035`.
Its prompts, responses, instructions and source-bound modules have not been
changed during this implementation. Continue that workbook.

## Prespecified experiment

| Component | Fixed choice |
| --- | --- |
| Training data | Actual ordered preferences from the original eight train cases |
| Dev preferences | Only the original four dev cases, used for evaluation |
| Generated dev results | All four fixed dev cases, even if their review decision was tie/skip |
| Base | Pinned Llama-3.1-8B-Instruct revision `0e9e39f249a16976918f6564b8830bc894c89659` |
| Precision | BnB NF4 double quantization, BF16 compute, one CUDA device |
| Training | Fresh LoRA rank 16/alpha 32; learning rate 5e-6; beta 0.1; three epochs; accumulation two |
| Update budget | 12 updates / 24 pair exposures if all eight train pairs are usable; fewer otherwise |
| Context | 49,152 complete tokens; no truncation; same columnar prompts and observed JSON v2 |
| Generation | Greedy, seed 723, batch one, 2,048 output-token reserve, 2,048-token prefill chunks |
| Environment | Reused R06 `.venv-training` for both inference and DPO; no installation |
| Allocator | Native `PYTORCH_ALLOC_CONF=expandable_segments:True`, competing aliases cleared |

This separate behavior-experiment config is
`configs/training-dpo-pilot-49k-v1.yaml`. The earlier
`training-qualification-qlora-pilot-49k-v1.yaml` remains a one-update smoke; it is
not the config used here. The matched inference config is
`configs/llm-dpo-pilot-49k-v1.yaml`. Fresh qualification must use the exact
three-epoch/accumulation-two config and reviewed export used by training.

The executable sequence is:

1. Verify immutable input/source checksums, pinned environment and corrected
   sequence lengths, then perform a fresh fused-only CUDA kernel probe.
2. Generate literal pretrained NF4 responses on all four dev cases, without an
   adapter. Preserve raw completions, predictions and actual runtime receipts.
3. Qualify the actual reviewed train/dev export on the Alienware. An OOM or
   failed qualification stops the run before project training.
4. Reload the pinned base and initialize a fresh LoRA adapter for DPO.
   Qualification's optimizer probes and temporary adapter are not continued.
5. Load the final verified adapter with it disabled, then enabled, generating
   both conditions on the same four dev prompts with identical settings.
6. Verify the literal pretraining output against the final disabled control and
   compare disabled versus enabled. Baseline drift prevents a clean training
   attribution. Errors and abstentions stay in the full denominator.

Automatic results include mode, stage and joint accuracy, answer coverage,
abstentions, errors, citation validity, and each item's improvements/regressions.
The training receipt also retains actual optimizer steps, pair exposures and
dev preference metrics. Preference loss and valid citations do not establish
causal explanation quality. A local post-return command prepares a blinded
comparison of distinct usable responses for that judgment. Unchanged responses
and errors remain visible in the four-case coverage report.

Four dev cases give very coarse accuracy changes. These are exploratory
observations; no statistical or general model-improvement claim is assumed.
No test case is generated, annotated for training, or optimized.

## Local preparation after the reviews arrive

The review-pending snapshot is
`runs/dpo-pilot-staging-20261123-r09/`. Use actual downloaded JSONL filenames;
the filename below is an example. Pass every submitted file explicitly if more
than one reviewer supplied decisions. Never pass the old diagnostic ratings.

```bash
PYTHONPATH=src .venv/bin/python scripts/prepare_dpo_run.py finalize \
  --staged-dir runs/dpo-pilot-staging-20261123-r09 \
  --pilot-dir runs/preference-pilot-20261123-r09 \
  --decisions runs/preference-pilot-20261123-r09/completed-reviews/decisions_reviewer.jsonl \
  --output-dir runs/dpo-pilot-20261123-r09
```

The finalizer refuses missing or disputed decisions, stale inputs, changed
splits, identical responses, unsupported citations and over-budget complete
alternatives. Ties/skips retain their meaning and produce no preference pair.
At least one ordered train and one ordered dev preference must remain. The
fixed generation cohort stays at all four dev cases.

Source changes after staging cause a refusal. Re-stage into a fresh staging
directory if a reviewed implementation fix is necessary. Do not change the
packet-bound prompt/review modules while annotations are in progress or silently
rewrite their hashes. Adding files to `completed-reviews/` is allowed.

The output is an envelope:

- `runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/`: runnable payload.
- `runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09.tar.gz` and `.sha256`.
- `transfer-verification.json`: independent safe extraction and byte checks.

The archive contains the exact dirty-working-tree source snapshot, original
human assertions, verified portable DPO export, locked tokenizer and fixed dev
inputs. A Git revision is ancestry, not a claim that the checkout was clean.
Weights and environments are not copied into the transfer.

## On the Alienware

Transfer the final tarball and sidecar to `$HOME/CMSC723`, then:

```bash
cd "$HOME/CMSC723"
sha256sum -c dpo-pilot-20261123-r09.tar.gz.sha256
tar -xzf dpo-pilot-20261123-r09.tar.gz
cd dpo-pilot-20261123-r09
bash run_dpo_pilot.sh \
  --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

The pinned checkpoint must already be in the same cache used for R08. The
runner is offline and does not install or upgrade packages. It refuses an
existing results directory or return archive; there is no automatic resume.
Every model stage runs in a new process so GPU memory is released between
stages. The complete compute pipeline has a two-hour hard limit, with separate
kernel, generation, qualification and training stage limits.

Return these files, including on a failed run:

```text
$HOME/CMSC723/dpo-pilot-results-20261123-r09.tar.gz
$HOME/CMSC723/dpo-pilot-results-20261123-r09.tar.gz.sha256
```

The exit trap preserves environment/pip snapshots, GPU diagnostics, stage logs,
qualification/training receipts, adapter files and any completed evaluations.
Exit zero means the pipeline and matched baseline comparison completed cleanly;
it does not mean the adapter improved. A baseline-drift or generation-error
comparison returns one with its report retained. Setup, qualification, training
and timeout failures retain their nonzero status and diagnostic artifacts.

## Verify and inspect the return locally

Verify the sidecar and extract the returned `results/` under a fresh directory.
The verifier also supports checking archive bytes directly against that extracted
tree. Run the frozen verifier so future working-tree changes cannot reinterpret
the experiment:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/source/src \
.venv/bin/python \
  runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/source/scripts/verify_dpo_pilot.py \
  --job-root runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09 \
  --results runs/dpo-pilot-20261123-r09/returned/results \
  --return-archive runs/dpo-pilot-20261123-r09/dpo-pilot-results-20261123-r09.tar.gz \
  --output-dir runs/dpo-pilot-20261123-r09/return-verification
```

For a completed experiment, the verifier recomputes the comparison locally under
`return-verification/comparison-local/`. Its source fingerprints now refer to
the returned files on this machine. Read `comparison.json`, `report.md` and
`per_item.jsonl`, plus the training receipt's actual counts and dev metrics.

Only if the matched comparison is valid, prepare the blinded human workbook:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/source/src \
.venv/bin/python \
  runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/source/scripts/export_dpo_comparison_review.py \
  --before-dir runs/dpo-pilot-20261123-r09/returned/results/control \
  --after-dir runs/dpo-pilot-20261123-r09/returned/results/after \
  --bt-dir runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/inputs/evaluation \
  --manifest runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/inputs/dataset_manifest.json \
  --cohort runs/dpo-pilot-20261123-r09/dpo-pilot-20261123-r09/inputs/cohort.json \
  --comparison-dir runs/dpo-pilot-20261123-r09/return-verification/comparison-local \
  --output-dir runs/dpo-pilot-20261123-r09/comparison-review
```

Candidates are independently randomized for each item. The ZIP excludes source
identity and the private key. These dev evaluation decisions remain excluded
from training. If nothing usable changed, the exporter reports that without
inventing a contrast or asking for redundant reviews.

The new frozen CLI entrypoints also disable bytecode writes before importing
project modules. Local verification must preserve the frozen source inventory
just as the Alienware runner does.

## Verification boundary

Implementation checks and the actual review-pending snapshot audit are recorded
under `runs/dpo-pilot-implementation-verification-20261123/`. Native/tiny CPU
tests verify APIs and real optimizer mechanics on explicit fixtures, not this
8B NF4 model on the Alienware. Actual human preferences, corrected-pair audits,
GPU qualification, project DPO and before/after model results remain pending
until their respective stages execute.
