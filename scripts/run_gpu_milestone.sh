#!/usr/bin/env bash
# User-executed, bounded BF16 protocol milestone. Run from the transfer root.
set -euo pipefail
JOB_ROOT="$PWD"
GPU_PY="$HOME/CMSC723/telemetry-failure-explainability-alienware-20261118/.venv-gpu/bin/python"
RETURN_ROOT="$HOME/CMSC723"
RETURN_NAME="milestone-v4-results-20261120-r02.tar.gz"
test -f "$JOB_ROOT/transfer_manifest.json"
test -x "$GPU_PY"
test ! -e "$JOB_ROOT/results"
test ! -e "$RETURN_ROOT/$RETURN_NAME"
test ! -e "$RETURN_ROOT/$RETURN_NAME.sha256"
mkdir "$JOB_ROOT/results"
RESULTS="$JOB_ROOT/results"
package_results() {
  local code=$?
  trap - EXIT
  printf '{"script_exit_code": %s}\n' "$code" > "$RESULTS/runner_exit.json"
  (cd "$JOB_ROOT" && sha256sum -c SHA256SUMS) > "$RESULTS/input_hash_recheck.log" 2>&1 || code=2
  tar -czf "$RETURN_ROOT/$RETURN_NAME" -C "$JOB_ROOT" results || exit 2
  (cd "$RETURN_ROOT" && sha256sum "$RETURN_NAME" > "$RETURN_NAME.sha256") || exit 2
  printf 'Return artifact: %s\n' "$RETURN_ROOT/$RETURN_NAME"
  exit "$code"
}
trap package_results EXIT
export PYTHONPATH="$JOB_ROOT/source/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_CACHE="$HOME/CMSC723/telemetry-failure-explainability/weights/hub"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$JOB_ROOT" && sha256sum -c SHA256SUMS) > "$RESULTS/input_hash_check.log"
"$GPU_PY" - <<'PY' > "$RESULTS/environment.json"
import importlib.metadata as m, json, platform
versions = {n: m.version(n) for n in ('torch','transformers')}
if versions != {'torch':'2.14.1+cu130', 'transformers':'5.23.0'}:
    raise SystemExit(f'Unexpected inference environment: {versions}')
print(json.dumps({'python': platform.python_version(), 'platform': platform.platform(), 'versions': versions}))
PY
cd "$JOB_ROOT/source"
"$GPU_PY" scripts/probe_cuda_inference.py --chunk-tokens 2048 --prefix-tokens 65536 \
  --output "$RESULTS/kernel_report.json" 2>&1 | tee "$RESULTS/kernel_probe.log"
for arm in protocol-legacy-v4 protocol-columnar-v4 protocol-columnar-raw; do
  bundle="$JOB_ROOT/bundles/$arm"
  "$GPU_PY" scripts/gpu_experiment.py verify --bundle "$bundle"
  "$GPU_PY" scripts/qualify_gpu_experiment.py --bundle "$bundle" \
    --kernel-report "$RESULTS/kernel_report.json" \
    --output-dir "$RESULTS/qualification-$arm" 2>&1 | tee "$RESULTS/qualification-$arm.log"
  set +e
  "$GPU_PY" scripts/gpu_experiment.py run --bundle "$bundle" --backend hf --inference-only \
    --qualification "$RESULTS/qualification-$arm" --output-dir "$RESULTS/$arm" \
    2>&1 | tee "$RESULTS/inference-$arm.log"
  codes=("${PIPESTATUS[@]}")
  set -e
  printf '{"inference_exit_code": %s, "log_exit_code": %s}\n' "${codes[0]}" "${codes[1]}" > "$RESULTS/exit-$arm.json"
  if [[ "${codes[1]}" -ne 0 || "${codes[0]}" -gt 1 ]]; then
    exit 2
  fi
done
