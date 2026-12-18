# Alienware milestone R05: certified v2 development and train candidates

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

In the local commands, replace `lab-gpu` with your SSH destination (an SSH config alias or `user@host`). Start in the local checkout.

R05 has completed and its return independently verifies. All 349 planned generations are accounted for, and all 33 context refusals remain in scoring. See [the results and next requirements](progress-and-r05-results-20261121.md). The commands below preserve the executed runbook; do not rerun this milestone.

R04 passed constrained execution on the bounded smoke; see [the measured results](gpu-r04-results-20261120.md). This stage uses the same BF16 columnar v4 settings on certified dataset-v2. It is development and prospective candidate collection, with no test inference, training, NF4 package installation, or annotation claims.

The dev bundle retains **300 intended requests** (100 pairs, all three LLM views), with **267 fitting generations and 33 explicit context refusals**. The declared train bundle contains **80 main requests**, 40/task, in the existing grouped train split. It uses the approved prospective cohort; the later preference packet can combine these with 19 fitting main dev outputs. One transport dev group remains 9/10, with its excluded pair recorded. Review timing may require a newly declared smaller packet; do not silently change this cohort.

The script qualifies each bundle's own longest request before running it: dev pickup `000111/main`, 51,834 input tokens; train pickup `000103/main`, 51,075 input tokens. Output reserve is 2,048 and declared context is 65,536. These requests qualify this cohort's maximum, not every possible input filling the entire context window. The planned count is **349 actual HF generations**, including two qualification requests, plus 33 refusal predictions. Source, raw completions, errors, memory/process snapshots and full denominators are retained.

Local verification: **1,670 passed, 2 skipped** in the full native suite (170.39 s), with **89/89** focused handoff/runner tests passing. All 99 cohort main prompts match their exact recorded hashes; all **486** transfer file hashes and both bundles pass after a fresh extraction. The portable input bytes and token budgets match the earlier preparation; no dataset or prompt bytes were changed.

Frozen source: `6140d6c1b6d9aa9c8fa51f9525fc96f10f37776d`. Archive SHA-256: `12aba405ef94a37a3a4ada0d76d832e841644a74aa237404c578bdfb27d3645e` (22,000,327 bytes). Evidence: `runs/study-expansion-20261120-r05/{source.json,bundle-preparation.json,cohort-handoff-audit.json,transfer-packaging.json,transfer-verification.json}`. GPU execution of this stage remains pending.

## 1. Mac: verify and upload

```bash
cd "$(git rev-parse --show-toplevel)/runs/study-expansion-20261120-r05/transfer"
shasum -a 256 -c milestone-study-20261120-r05.tar.gz.sha256
scp milestone-study-20261120-r05.tar.gz milestone-study-20261120-r05.tar.gz.sha256 lab-gpu:CMSC723/
```

## 2. Alienware: fresh extraction and execution

Inspect `nvidia-smi` first. Run from an Ubuntu bash terminal. Keep earlier milestone directories intact.

```bash
set -euo pipefail
cd "$HOME/CMSC723"
sha256sum -c milestone-study-20261120-r05.tar.gz.sha256
test ! -e milestone-study-20261120-r05
tar -xzf milestone-study-20261120-r05.tar.gz
cd milestone-study-20261120-r05
sha256sum -c SHA256SUMS
bash run_gpu_milestone.sh study
```

The script uses the existing `.venv-gpu` and weight cache, with the pinned Torch/Transformers versions, offline loading and batch size one. It runs the kernel probe, dev qualification, dev inference, train qualification, then train candidate inference. A qualification failure stops expansion and still packages evidence. Inference exit 1 retains response rejections for Mac analysis. Use the explicit `study` argument; the default `protocol` mode belongs to the historical R04 bundle.

The return files are `$HOME/CMSC723/milestone-study-results-20261120-r05.tar.gz` and its adjacent `.sha256`. Return them even if a stage fails. No direct agent SSH session is required.

## 3. Mac: return and extract

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/study-expansion-20261120-r05"
cd "$RUN/transfer"
scp lab-gpu:CMSC723/milestone-study-results-20261120-r05.tar.gz lab-gpu:CMSC723/milestone-study-results-20261120-r05.tar.gz.sha256 .
shasum -a 256 -c milestone-study-results-20261120-r05.tar.gz.sha256
cd "$RUN"
"$ROOT/.venv/bin/python" - <<'PY'
from pathlib import Path
import tarfile
out = Path('returned-study-r05')
out.mkdir(exist_ok=False)
with tarfile.open('transfer/milestone-study-results-20261120-r05.tar.gz') as archive:
    archive.extractall(out, filter='data')
PY
```

## 4. Mac: verify and score with frozen source

Run this only for arms with completed inference. Return a failed qualification receipt without starting later stages by hand.

```bash
export PYTHONPATH="$RUN/source/src"
export MPLCONFIGDIR="$RUN/runtime-matplotlib"
export XDG_CACHE_HOME="$RUN/runtime-cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
cd "$ROOT"
for arm in v2-dev-columnar v2-preference-train-main; do
  "$ROOT/.venv/bin/python" "$RUN/source/scripts/evaluate_gpu_results.py" \
    --bundle "$RUN/bundles/$arm" \
    --results "$RUN/returned-study-r05/results/$arm" \
    --output-dir "$RUN/evaluation-$arm" --score-response-errors
done
```

The primary dev denominator remains 100 pairs per variant, including every abstention, error and context refusal. The train outputs are candidate sources, not validation scores for method selection. Review packets must bind exact BT/prompt hashes and import actual decisions before training. When exporting the approved 99-pair preference cohort, supply `--cohort` with `runs/continuation-20261120-r02/prospective-preference-cohort.json` and `--prompt-serialization telemetry_columnar_v1`; the exporter reports all incomplete group coverage and retains the default intact-group requirement for other exports.
