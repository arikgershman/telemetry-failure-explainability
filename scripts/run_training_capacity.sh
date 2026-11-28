#!/usr/bin/env bash
# User-executed synthetic NF4 capacity pilot. Run from the frozen transfer root.
set -euo pipefail
REUSE_ENV=""
if [[ "$#" -eq 2 && "$1" == --reuse-training-env ]]; then REUSE_ENV=$2
elif [[ "$#" -ne 0 ]]; then echo 'Usage: bash run_training_capacity.sh [--reuse-training-env /absolute/path]' >&2; exit 2; fi
JOB_ROOT="$PWD"
BASE_PY="$HOME/CMSC723/telemetry-failure-explainability-alienware-20261118/.venv-gpu/bin/python"
TRAIN_ENV="$JOB_ROOT/.venv-training"
if [[ -n "$REUSE_ENV" ]]; then
  [[ "$REUSE_ENV" == /* ]] || { echo 'Reused environment must be an absolute path.' >&2; exit 2; }
  TRAIN_ENV="$REUSE_ENV"
fi
TRAIN_PY="$TRAIN_ENV/bin/python"
RETURN_ROOT="$HOME/CMSC723"
JOB_NAME="${JOB_ROOT##*/}"
[[ "$JOB_NAME" =~ ^training-capacity-[0-9]{8}-r[0-9]+$ ]] || { echo 'Unexpected capacity job directory name.' >&2; exit 2; }
RETURN_NAME="${JOB_NAME/training-capacity-/training-capacity-results-}.tar.gz"
test -f "$JOB_ROOT/transfer_manifest.json"
test -x "$BASE_PY"
if [[ -n "$REUSE_ENV" ]]; then test -x "$TRAIN_PY"; else test ! -e "$TRAIN_ENV"; fi
test ! -e "$JOB_ROOT/results"
test ! -e "$RETURN_ROOT/$RETURN_NAME"
test ! -e "$RETURN_ROOT/$RETURN_NAME.sha256"
command -v timeout >/dev/null
mkdir "$JOB_ROOT/results"
RESULTS="$JOB_ROOT/results"
gpu_snapshot() {
  {
    date -u +'%Y-%m-%dT%H:%M:%SZ'
    timeout 10 nvidia-smi || true
    timeout 10 nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv || true
  } > "$RESULTS/gpu-$1.txt" 2>&1
}
package_results() {
  local code=$? hash_code=0
  trap - EXIT
  gpu_snapshot exit
  (cd "$JOB_ROOT" && sha256sum -c SHA256SUMS) > "$RESULTS/input_hash_recheck.log" 2>&1 || hash_code=$?
  if [[ "$hash_code" -ne 0 ]]; then code=2; fi
  printf '{"script_exit_code": %s, "input_hash_recheck_exit_code": %s}\n' "$code" "$hash_code" > "$RESULTS/runner_exit.json"
  tar -czf "$RETURN_ROOT/$RETURN_NAME" -C "$JOB_ROOT" results || exit 2
  (cd "$RETURN_ROOT" && sha256sum "$RETURN_NAME" > "$RETURN_NAME.sha256") || exit 2
  printf 'Return artifact: %s\n' "$RETURN_ROOT/$RETURN_NAME"
  exit "$code"
}
trap package_results EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
gpu_snapshot initial
(cd "$JOB_ROOT" && sha256sum -c SHA256SUMS) > "$RESULTS/input_hash_check.log"
# Prevent an unrelated bitsandbytes CUDA override or source tree from changing this experiment.
if [[ -n "${BNB_CUDA_VERSION:-}" ]]; then echo 'Unset BNB_CUDA_VERSION before this pilot.' >&2; exit 2; fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
# R08 changes only allocator policy; pin it before any model runtime is imported.
# Preserve inherited values in the receipt rather than silently conflating runs.
INHERITED_ALLOC_CONF="${PYTORCH_ALLOC_CONF-}"
INHERITED_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-}"
INHERITED_NO_CACHING="${PYTORCH_NO_CUDA_MEMORY_CACHING-}"
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTORCH_ALLOC_CONF=expandable_segments:True
"$BASE_PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' > "$RESULTS/bootstrap-python.txt" 2>&1
if [[ -z "$REUSE_ENV" ]]; then "$BASE_PY" -m venv "$TRAIN_ENV"; fi
"$TRAIN_PY" -c 'import sys; assert sys.version_info[:2] == (3, 12), sys.version' > "$RESULTS/training-python.txt" 2>&1
"$TRAIN_PY" - "$INHERITED_ALLOC_CONF" "$INHERITED_CUDA_ALLOC_CONF" "$INHERITED_NO_CACHING" <<'PY' > "$RESULTS/allocator-environment.json"
import json, os, sys
keys = ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING')
print(json.dumps({'schema_version': 1, 'policy': 'expandable_segments_native_v1',
    'inherited': dict(zip(keys, sys.argv[1:])),
    'effective': {key: os.environ.get(key) for key in keys}}))
PY
"$TRAIN_PY" -m pip --version > "$RESULTS/pip-version.txt"
# Installation is separate from the 45/60-minute compute bounds. Each install is capped at 20 minutes.
if [[ -z "$REUSE_ENV" ]]; then
timeout --signal=TERM --kill-after=30s 1200s "$TRAIN_PY" -m pip install \
  --report "$RESULTS/install-torch.json" --index-url https://download.pytorch.org/whl/cu130 \
  'torch==2.14.1+cu130' 2>&1 | tee "$RESULTS/install-torch.log"
timeout --signal=TERM --kill-after=30s 1200s "$TRAIN_PY" -m pip install \
  --report "$RESULTS/install-training.json" \
  -r "$JOB_ROOT/source/configs/training-qualification-qlora-v1.requirements.txt" \
  2>&1 | tee "$RESULTS/install-training.log"
else
  # Read-only reuse: runtime validation still enforces every training-library pin.
  "$TRAIN_PY" - "$TRAIN_ENV" <<'PY' > "$RESULTS/environment-reuse.json"
import json,sys
print(json.dumps({'training_environment':sys.argv[1], 'package_installation':'not_attempted', 'runtime_pins_rechecked_by_pilot':True}))
PY
fi
"$TRAIN_PY" -m pip check > "$RESULTS/pip-check.txt" 2>&1
"$TRAIN_PY" -m pip freeze --all > "$RESULTS/pip-freeze.txt"
export PYTHONPATH="$JOB_ROOT/source/src"
export HF_HUB_CACHE="$HOME/CMSC723/telemetry-failure-explainability/weights/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$TRAIN_PY" - <<'PY' > "$RESULTS/model-cache-inventory.json"
import hashlib, json, os
from pathlib import Path
revision = '0e9e39f249a16976918f6564b8830bc894c89659'
snapshot = Path(os.environ['HF_HUB_CACHE']) / 'models--meta-llama--Llama-3.1-8B-Instruct' / 'snapshots' / revision
if not (snapshot / 'config.json').is_file() or not list(snapshot.glob('*.safetensors')):
    raise SystemExit(f'Pinned model must already be cached: {snapshot}')
inventory = {}
for path in sorted(snapshot.rglob('*')):
    if path.is_file():
        h = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                h.update(block)
        inventory[path.relative_to(snapshot).as_posix()] = {'size_bytes': path.stat().st_size, 'sha256': h.hexdigest()}
print(json.dumps({'revision': revision, 'snapshot': str(snapshot), 'files': inventory}, indent=2))
PY
gpu_snapshot before-pilot
cd "$JOB_ROOT/source"
set +e
timeout --signal=TERM --kill-after=30s 3600s "$TRAIN_PY" scripts/qualify_training.py \
  --config configs/training-qualification-qlora-v1.yaml \
  --probe-lengths 24576 32768 49152 57344 --max-wall-seconds 2700 \
  --shape-plan "$JOB_ROOT/shape_plan.json" --output-dir "$RESULTS/capacity" \
  2>&1 | tee "$RESULTS/capacity.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '{"pilot_exit_code": %s, "log_exit_code": %s, "hard_limit_seconds": 3600, "cooperative_limit_seconds": 2700}\n' \
  "${codes[0]}" "${codes[1]}" > "$RESULTS/pilot_exit.json"
if [[ "${codes[0]}" -ne 0 || "${codes[1]}" -ne 0 ]]; then exit 2; fi
"$TRAIN_PY" - "$RESULTS/capacity/memory_ceiling_probe.json" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
assert report['status'] == 'completed'
assert report['synthetic'] is True and report['qualified_for_project_training'] is False
assert [row['total_tokens'] for row in report['probes']] == [24576, 32768, 49152, 57344]
assert all(row['status'] == 'passed' for row in report['probes'])
print('Synthetic capacity pilot completed. Reviewed-data training remains unqualified.')
PY
