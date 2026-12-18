# Telemetry-Driven Abductive Reasoning for Natural Language Explanations of Robotics Failures

This project tests whether telemetry can identify what went wrong during a robot episode and at which subtask. The pipeline simulates pickup and transport with a MuJoCo Panda arm, compresses paired success and failure traces into behavior trees, and compares diagnoses from rules and language models.

**Held-out result.** The failure-only LLM and the divergence-aware LLM with the R09 adapter each identified both the failure mode and subtask correctly on 33 of 200 pairs (16.5%). The divergence-aware base model scored 31/200. All 200 pairs are in each denominator, including abstentions and context-budget rejections. The study checked cited telemetry automatically. Human explanation ratings are unavailable for this held-out set.

- **Results.** [Held-out study report](results/r14-held-out/REPORT.md) · [Five-condition results table](results/r14-held-out/summary.md) · [Predictions and per-pair outcomes](results/r14-held-out/README.md) · [Development results](results/README.md)
- **Dataset.** [Certified dataset v2 and CPU archive](https://github.com/arikgershman/telemetry-failure-explainability/releases/tag/dataset-v2) · [Restore and verify the dataset](results/README.md#restore-and-verify-dataset-v2)
- **Code and methods.** [Documentation index](docs/README.md) · [Pipeline walkthrough](docs/telemetry-pipeline.md)

## From the report to the code

The implementation lives in `src/telemetry_reasoning/`. The [scripts](scripts/) run individual stages, [configs](configs/) holds the study settings and prompt templates, and [results](results/README.md) collects the evidence used in the report.

| Report concept | Where to look |
| --- | --- |
| Paired robot episodes | The [MuJoCo dataset generator](src/telemetry_reasoning/sim/dataset.py) runs a successful reference and a perturbed attempt from the same initial conditions. The [split builder](src/telemetry_reasoning/sim/split_robot_dataset.py) keeps each initial-condition group in one split. |
| Compressed behavior trees | The [compressor](src/telemetry_reasoning/parser/compressor.py) groups samples by subtask and retains endpoints, spaced observations, and samples around abrupt changes. See a [sample paired tree](data/sample/pair_000_bt.json). |
| Explicit divergence | The parser [aligns the two traces within each subtask](src/telemetry_reasoning/parser/divergence.py) and [computes feature differences and the first threshold crossing](src/telemetry_reasoning/parser/divergence_metrics.py). |
| Rules and LLM baselines | B1 uses [failure-only rules](src/telemetry_reasoning/models/rule_based.py). The [prompt builder](src/telemetry_reasoning/models/prompts.py) selects failure-only telemetry (B2), paired traces (B3), or paired traces with divergence (Main). |
| Preference tuning | The [review importer](src/telemetry_reasoning/models/preference_review.py) turns human decisions into preference pairs. The [QLoRA DPO implementation](src/telemetry_reasoning/models/qlora_dpo.py) trains the adapter evaluated alongside the base model. |
| Held-out evaluation | The [evaluator](src/telemetry_reasoning/eval/metrics.py) scores failure mode, subtask, and cited measurements. The [summary script](scripts/summarize_final_study.py) builds the report tables for all test pairs and for inputs that fit each model condition. |

## Reproduce the held-out summary

These commands use Python 3.10 or newer on macOS or Linux. The CPU check uses the saved study artifacts and runs without model weights or MuJoCo assets. If you already have a checkout, start in its root and skip the first two lines.

```bash
git clone https://github.com/arikgershman/telemetry-failure-explainability.git
cd telemetry-failure-explainability
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Run the following in the same terminal. It downloads the R14 CPU archive, checks its SHA-256 digest, and rebuilds the tables from saved predictions, token counts, task metrics, and test metadata. Both diffs should be empty.

```bash
(
  set -e
  work=$(mktemp -d)
  asset=r14-cpu-rescore.tar.gz
  release=https://github.com/arikgershman/telemetry-failure-explainability/releases/download/dataset-v2
  curl -fsSL "$release/$asset" -o "$work/$asset"
  (cd "$work" && echo "ee319b0e42120011d94dca974b242598f10269ab97adb94030f4f959c0c74b0e  $asset" | shasum -a 256 -c -)
  tar -xzf "$work/$asset" -C "$work"
  scores="$work/r14-cpu-rescore/results"
  python scripts/summarize_final_study.py --results "$scores"
  diff -u results/r14-held-out/summary.csv "$scores/summary.csv"
  diff -u results/r14-held-out/summary.md "$scores/summary.md"
)
```

Fresh GPU inference requires separate access to the pinned Llama base model and the frozen R09 adapter weights. The public release provides saved outputs and scoring inputs. The exact model revision and adapter hash are in the [study specification](results/r14-held-out/study_spec.json).

## Verify the pipeline and dataset

The smoke test generates synthetic telemetry and runs parsing, divergence analysis, stub inference, and scoring. It prints the path to a manifest with stage checks and artifact hashes.

```bash
python scripts/integration_smoke.py --backend stub --output-dir "$(mktemp -d)/smoke"
```

The full test suite also exercises small neural models on the CPU. Install its model dependencies before collecting the tests. Some checks require optional assets or opt-in hardware runs and will report skips.

```bash
python -m pip install torch transformers accelerate
python -m pytest -q
```

Dataset v2 contains 1,000 pairs grouped by initial condition into 700 training, 100 development, and 200 test pairs. Use the manifests bundled with the release for the final study. [Dataset v2 restore instructions](results/README.md#restore-and-verify-dataset-v2)
