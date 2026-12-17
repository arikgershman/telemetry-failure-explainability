# Telemetry-Driven Abductive Reasoning for Natural Language Explanations of Robotics Failures

Given telemetry from a failed robot episode, can a model identify what went wrong and at which subtask? This project simulates pickup and transport with a MuJoCo Panda arm, compresses paired success and failure traces into behavior trees, and compares diagnoses from rules and language models.

**Held-out result.** Of 200 pairs, the failure-only LLM and the divergence-aware LLM with the R09 adapter each diagnosed both the failure mode and subtask correctly on 33 (16.5%). The same divergence-aware prompt with the base model scored 31/200. The denominator includes abstentions and inputs that exceeded the context budget. [Final report](results/r14-held-out/REPORT.md) · [Results table](results/r14-held-out/summary.md) · [Per-pair outcomes](results/r14-held-out/pairs.csv)

## Reproduce the held-out summary

From the repository root, install the CPU dependencies with Python 3.10 or newer on macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
```

Run the following in the same terminal. It downloads the 453 KiB R14 archive, checks its SHA-256 digest, and rebuilds the tables from saved predictions, token counts, task metrics, and test metadata. Both diffs should be empty.

```bash
(
  set -e
  work=$(mktemp -d)
  asset=r14-cpu-rescore.tar.gz
  release=https://github.com/arikgershman/telemetry-failure-explainability/releases/download/dataset-v2
  curl -fsSL "$release/$asset" -o "$work/$asset"
  (cd "$work" && echo "eaec5044a5124004d534f6487cce8a9fd83a5d944bd63fc717a072ae68bfc17b  $asset" | shasum -a 256 -c -)
  tar -xzf "$work/$asset" -C "$work"
  scores="$work/r14-cpu-rescore/results"
  python scripts/summarize_final_study.py --results "$scores"
  diff -u results/r14-held-out/summary.csv "$scores/summary.csv"
  diff -u results/r14-held-out/summary.md "$scores/summary.md"
)
```

This check runs on a CPU. Generating new model predictions requires the pinned Llama base model, the frozen R09 adapter, and the GPU setup recorded in the [study specification](results/r14-held-out/study_spec.json) and [study runner](scripts/run_final_study.sh).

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

- **Full dataset.** Dataset v2 contains 1,000 pairs grouped by initial condition into 700 train, 100 development, and 200 test pairs. The release includes the raw telemetry, enriched behavior trees, splits, and certification evidence. [Release downloads](https://github.com/arikgershman/telemetry-failure-explainability/releases/tag/dataset-v2) · [Restore and verify](results/README.md#restore-and-verify-dataset-v2)
- **Development results.** Inspect the dataset statistics, adapter comparisons, and per-case development scores alongside the final evaluation. [Results index](results/README.md)
- **Implementation.** Follow a sample from CSV through compression, divergence, prediction, and scoring. [Pipeline walkthrough](docs/telemetry-pipeline.md) · [Parser](src/telemetry_reasoning/parser/README.md) · [Models and prompts](src/telemetry_reasoning/models/README.md)
