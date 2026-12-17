# Alienware R04 retry: retain the memory failure and improve diagnostics

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

R04 has now returned and been independently verified. Both constrained arms pass; the raw control retains 22 response errors. See [the results and limitations](gpu-r04-results-20261120.md) and use [R05](ALIENWARE_RUNBOOK_03_V2_DEV.md) for the next execution. The commands below remain the historical R04 record.

R03 passed all four fused-attention kernel cases, then refused its first longest request before generation. Its resident guard required 11.14 GiB free (7.14 GiB KV cache plus 4 GiB workspace), with only 9.17 GiB available. The 56,474-token input fits the declared context window; that alone does not establish physical memory capacity. R03 generated one error prediction, zero raw completions, and no cohort results. The returned archive SHA-256 is `90bf9162b70c8f9b6ce823d4e81fda116fc6bc858e668807ef38e6cf3d65eebb`; all 12 extracted files and qualification inventory hashes verified. Audit: `runs/gpu-recovery-20261120-r04/r03-return-audit.json`.

About 7.08 GiB was unavailable at the first kernel case, before loading weights. The later user-provided `nvidia-smi` snapshot showed only 578 MiB used and no compute processes. The original allocation owner is unknown. This may be transient competing usage or memory owned outside PyTorch's allocator in the CUDA process; the historical evidence cannot distinguish these possibilities.

R04 reports the actual generation exception, preserves device state before loading, captures allocator memory and live compute-process lists while qualification is running, and saves read-only `nvidia-smi` snapshots at script boundaries and exit. Missing diagnostic utilities do not replace the actual failure. The same eight physical pairs, all three arms, BF16 precision, 65,536-token context, 2,048-token output reserve, chunk size, and memory safety thresholds are retained. No source hashes in R03 were edited. This is a diagnostic correction awaiting GPU validation.

Before running, inspect `nvidia-smi`. If an unrelated job is consuming several GiB, let it finish or close your own unused application normally. Do not terminate unknown processes. No package upgrades or SSH access for the agent are needed. The script still packages results and stops expansion if qualification fails; return that archive even on failure.

Local validation: **1,656 passed, 2 skipped** with `HF_TINY_NATIVE=1 TRACK2_REAL_SIM=1 PYTHONPATH=src .venv/bin/python -m pytest -q` (169.55 s); the skips require the separate pinned training environment. The targeted qualification, inference, v4, and shell-failure tests passed **255/255**. A fresh extraction verified all **345** checksummed files and all three portable bundles. Each bundle's complete portable input inventory and token budget exactly match R03; only the implementation provenance changed.

Frozen source: `6bae9edb7cb798fb5ae788c2190d4b612390901f`. Transfer SHA-256: `c7c30561b814c276a2fa6de20d10294d29a1f05b013d087fc57d749c1425831d` (10,560,365 bytes). Preserve the original R03 evidence. This run still plans 75 HF requests, with longest-request qualification before each 24-request arm. GPU success and diagnostic quality remain unmeasured.

## 1. Mac: transfer the prepared artifact

Run in Terminal; enter the SSH password there if requested.

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/gpu-recovery-20261120-r04/transfer
shasum -a 256 -c milestone-v4-20261120-r04.tar.gz.sha256
scp milestone-v4-20261120-r04.tar.gz milestone-v4-20261120-r04.tar.gz.sha256 a7l6@10.229.45.109:~/CMSC723/
```

The archive's source revision, every file hash, bundle counts and common-cohort checks are recorded in its `transfer_manifest.json` and `SHA256SUMS`. Keep the adjacent checksum file and the Mac preparation receipts.

## 2. Alienware: verify and execute

Run in an Ubuntu bash terminal. Use a fresh destination; failed evidence is retained instead of overwritten.

```bash
set -euo pipefail
cd "$HOME/CMSC723"
sha256sum -c milestone-v4-20261120-r04.tar.gz.sha256
test ! -e milestone-v4-20261120-r04
tar -xzf milestone-v4-20261120-r04.tar.gz
cd milestone-v4-20261120-r04
sha256sum -c SHA256SUMS
bash run_gpu_milestone.sh
```

The script uses `$HOME/CMSC723/telemetry-failure-explainability-alienware-20261118/.venv-gpu/bin/python` and the existing cache at `$HOME/CMSC723/telemetry-failure-explainability/weights/hub`. It checks installed Torch/Transformers versions, verifies each bundle, runs the fused-SDPA kernel probe, and performs qualification then inference sequentially. It packages results even if a measured stage fails. A qualification failure stops expansion; inference exit 1 preserves rejected responses for Mac scoring.

It creates `milestone-v4-results-20261120-r04.tar.gz` and its checksum in `$HOME/CMSC723`. Preserve both, along with the extracted milestone directory, until Mac verification succeeds.

## 3. Mac: return and independently verify

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/gpu-recovery-20261120-r04/transfer
scp a7l6@10.229.45.109:~/CMSC723/milestone-v4-results-20261120-r04.tar.gz a7l6@10.229.45.109:~/CMSC723/milestone-v4-results-20261120-r04.tar.gz.sha256 .
shasum -a 256 -c milestone-v4-results-20261120-r04.tar.gz.sha256
cd ..
../../.venv/bin/python - <<'PY'
from pathlib import Path
import tarfile
archive = Path('transfer/milestone-v4-results-20261120-r04.tar.gz')
out = Path('returned-v4-protocol-r04')
out.mkdir(exist_ok=False)
with tarfile.open(archive) as handle:
    handle.extractall(out, filter='data')
PY
```

From the repository root, verify and evaluate with the frozen source that produced these bundles:

```bash
ROOT=/Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability
RUN="$ROOT/runs/gpu-recovery-20261120-r04"
export PYTHONPATH="$RUN/source/src"
export MPLCONFIGDIR="$RUN/runtime-matplotlib"
export XDG_CACHE_HOME="$RUN/runtime-cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
for arm in protocol-legacy-v4 protocol-columnar-v4 protocol-columnar-raw; do
  "$ROOT/.venv/bin/python" "$RUN/source/scripts/evaluate_gpu_results.py" \
    --bundle "$RUN/bundles/$arm" \
    --results "$RUN/returned-v4-protocol-r04/results/$arm" \
    --output-dir "$RUN/evaluation-$arm" --score-response-errors
done
```

A failed acceptance exit can coexist with generated full-denominator metrics. Read each evaluation receipt and preserved errors; do not remove a failed arm from the comparison. If qualification failed, return its retained receipt first and do not launch later stages.

For the matched-input raw versus constrained columnar comparison:

```bash
"$ROOT/.venv/bin/python" "$RUN/source/scripts/compare_protocols.py" \
  --baseline-bundle "$RUN/bundles/protocol-columnar-raw" \
  --baseline-results "$RUN/returned-v4-protocol-r04/results/protocol-columnar-raw" \
  --constrained-bundle "$RUN/bundles/protocol-columnar-v4" \
  --constrained-results "$RUN/returned-v4-protocol-r04/results/protocol-columnar-v4" \
  --output "$RUN/protocol-comparison.json"
```

Keep representation comparisons separate from the same-input grammar comparison. These eight cases are a bounded diagnostic smoke, not an unbiased study. Expansion to the full dev cohort, genuine preference collection, and QLoRA qualification follows Mac verification; held-out test remains sealed.
