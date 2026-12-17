# Alienware milestone 1: bounded v4 protocol comparison

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

R03 returned a verified memory-admission failure before generation. Preserve its directory and return archive. Use [the separately frozen R04 retry](ALIENWARE_RUNBOOK_02_R04_RETRY.md) for the next attempt.

This milestone executes **75 HF requests**: three identical eight-pair / three-view cohorts, plus one longest fitting qualification request per arm. It uses the existing BF16 inference environment and cached weights. No training, test inputs, human annotations, package upgrades, or direct agent SSH execution are involved.

The three arms are `protocol-legacy-v4` (new grammar, legacy representation), `protocol-columnar-v4` (new grammar, lossless columnar representation), and `protocol-columnar-raw` (unconstrained strict-JSON control). All use the same physical pairs and instructions. Each arm qualifies its own longest request. A raw-control parse failure is preserved and does not become a production acceptance claim.

## 1. Mac: transfer the prepared artifact

Run in Terminal; enter the SSH password there if requested.

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/continuation-20261120-r02/transfer
shasum -a 256 -c milestone-v4-20261120-r03.tar.gz.sha256
scp milestone-v4-20261120-r03.tar.gz milestone-v4-20261120-r03.tar.gz.sha256 a7l6@10.229.45.109:~/CMSC723/
```

The archive's source revision, every file hash, bundle counts and common-cohort checks are recorded in its `transfer_manifest.json` and `SHA256SUMS`. Keep the adjacent checksum file and the Mac preparation receipts.

## 2. Alienware: verify and execute

Run in an Ubuntu bash terminal. Use a fresh destination; failed evidence is retained instead of overwritten.

```bash
set -euo pipefail
cd "$HOME/CMSC723"
sha256sum -c milestone-v4-20261120-r03.tar.gz.sha256
test ! -e milestone-v4-20261120-r03
tar -xzf milestone-v4-20261120-r03.tar.gz
cd milestone-v4-20261120-r03
sha256sum -c SHA256SUMS
bash run_gpu_milestone.sh
```

The script uses `$HOME/CMSC723/telemetry-failure-explainability-alienware-20261118/.venv-gpu/bin/python` and the existing cache at `$HOME/CMSC723/telemetry-failure-explainability/weights/hub`. It checks installed Torch/Transformers versions, verifies each bundle, runs the fused-SDPA kernel probe, and performs qualification then inference sequentially. It packages results even if a measured stage fails. A qualification failure stops expansion; inference exit 1 preserves rejected responses for Mac scoring.

It creates `milestone-v4-results-20261120-r03.tar.gz` and its checksum in `$HOME/CMSC723`. Preserve both, along with the extracted milestone directory, until Mac verification succeeds.

## 3. Mac: return and independently verify

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/continuation-20261120-r02/transfer
scp a7l6@10.229.45.109:~/CMSC723/milestone-v4-results-20261120-r03.tar.gz a7l6@10.229.45.109:~/CMSC723/milestone-v4-results-20261120-r03.tar.gz.sha256 .
shasum -a 256 -c milestone-v4-results-20261120-r03.tar.gz.sha256
cd ..
../../.venv/bin/python - <<'PY'
from pathlib import Path
import tarfile
archive = Path('transfer/milestone-v4-results-20261120-r03.tar.gz')
out = Path('returned-v4-protocol')
out.mkdir(exist_ok=False)
with tarfile.open(archive) as handle:
    handle.extractall(out, filter='data')
PY
```

From the repository root, verify and evaluate with the frozen source that produced these bundles:

```bash
ROOT=/Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability
RUN="$ROOT/runs/continuation-20261120-r02"
export PYTHONPATH="$RUN/validated-source/src"
export MPLCONFIGDIR="$RUN/runtime-matplotlib"
export XDG_CACHE_HOME="$RUN/runtime-cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
for arm in protocol-legacy-v4 protocol-columnar-v4 protocol-columnar-raw; do
  "$ROOT/.venv/bin/python" "$RUN/validated-source/scripts/evaluate_gpu_results.py" \
    --bundle "$RUN/validated-bundles/$arm" \
    --results "$RUN/returned-v4-protocol/results/$arm" \
    --output-dir "$RUN/evaluation-$arm" --score-response-errors
done
```

A failed acceptance exit can coexist with generated full-denominator metrics. Read each evaluation receipt and preserved errors; do not remove a failed arm from the comparison. If qualification failed, return its retained receipt first and do not launch later stages.

For the matched-input raw versus constrained columnar comparison:

```bash
"$ROOT/.venv/bin/python" "$RUN/validated-source/scripts/compare_protocols.py" \
  --baseline-bundle "$RUN/validated-bundles/protocol-columnar-raw" \
  --baseline-results "$RUN/returned-v4-protocol/results/protocol-columnar-raw" \
  --constrained-bundle "$RUN/validated-bundles/protocol-columnar-v4" \
  --constrained-results "$RUN/returned-v4-protocol/results/protocol-columnar-v4" \
  --output "$RUN/protocol-comparison.json"
```

Keep representation comparisons separate from the same-input grammar comparison. These eight cases are a bounded diagnostic smoke, not an unbiased study. Expansion to the full dev cohort, genuine preference collection, and QLoRA qualification follows Mac verification; held-out test remains sealed.
