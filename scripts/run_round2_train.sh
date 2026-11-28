#!/usr/bin/env bash
# User-executed Round-2 QLoRA DPO qualification, training (32 train + 8 dev), and 24-case dev eval.
# Reuses the verified training virtualenv offline with zero package installation.
set -euo pipefail
TRAIN_ENV="$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
if [[ "$#" -eq 2 && "$1" == --reuse-training-env ]]; then TRAIN_ENV=$2
elif [[ "$#" -ne 0 ]]; then echo 'Usage: bash run_round2_train.sh [--reuse-training-env /absolute/path]' >&2; exit 2; fi
[[ "$TRAIN_ENV" == /* ]] || { echo 'Reused training environment must be absolute.' >&2; exit 2; }
JOB_ROOT="$PWD"
JOB_NAME="${JOB_ROOT##*/}"
[[ "$JOB_NAME" =~ ^dpo-round2-train-[0-9]{8}-r[0-9]+$ ]] || { echo 'Unexpected Round-2 training directory name.' >&2; exit 2; }
TRAIN_PY="$TRAIN_ENV/bin/python"
RETURN_ROOT="$HOME/CMSC723"
RETURN_NAME="${JOB_NAME/dpo-round2-train-/dpo-round2-train-results-}.tar.gz"
test -x "$TRAIN_PY"
test -f "$JOB_ROOT/transfer_manifest.json"
test -f "$JOB_ROOT/SHA256SUMS"
test -f "$JOB_ROOT/inputs/reviewed-data/training_manifest.json"
test -f "$JOB_ROOT/inputs/tokenizer/tokenizer.json"
test -f "$JOB_ROOT/inputs/dev_eval_cohort.json"
test ! -e "$JOB_ROOT/results"
test ! -e "$RETURN_ROOT/$RETURN_NAME"
test ! -e "$RETURN_ROOT/$RETURN_NAME.sha256"
command -v timeout >/dev/null
mkdir "$JOB_ROOT/results"
RESULTS="$JOB_ROOT/results"
gpu_snapshot() {
  { date -u +'%Y-%m-%dT%H:%M:%SZ'; timeout 10 nvidia-smi || true
    timeout 10 nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv || true
  } > "$RESULTS/gpu-$1.txt" 2>&1
}
package_results() {
  local code=$? hash_code=0
  trap - EXIT
  gpu_snapshot exit
  (cd "$JOB_ROOT" && sha256sum -c SHA256SUMS) > "$RESULTS/input_hash_recheck.log" 2>&1 || hash_code=$?
  if [[ "$hash_code" -ne 0 ]]; then code=2; fi
  printf '{"script_exit_code": %s, "input_hash_recheck_exit_code": %s, "hard_limit_seconds": 14400}\n' "$code" "$hash_code" > "$RESULTS/runner_exit.json"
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
if [[ -n "${BNB_CUDA_VERSION:-}" ]]; then echo 'Unset BNB_CUDA_VERSION before this run.' >&2; exit 2; fi
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
INHERITED_ALLOC_CONF="${PYTORCH_ALLOC_CONF-}"
INHERITED_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF-}"
INHERITED_NO_CACHING="${PYTORCH_NO_CUDA_MEMORY_CACHING-}"
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$JOB_ROOT/source/src"
export HF_HUB_CACHE="$HOME/CMSC723/telemetry-failure-explainability/weights/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
"$TRAIN_PY" - "$INHERITED_ALLOC_CONF" "$INHERITED_CUDA_ALLOC_CONF" "$INHERITED_NO_CACHING" <<'PY' > "$RESULTS/environment.json"
import importlib.metadata as m, json, os, platform, sys
from pathlib import Path
from telemetry_reasoning.models.qlora_dpo import QLORA_PINS
assert sys.version_info[:2] == (3, 12), sys.version
versions = {name: m.version(name) for name in QLORA_PINS}
assert versions == QLORA_PINS, {'expected': QLORA_PINS, 'actual': versions}
revision = '0e9e39f249a16976918f6564b8830bc894c89659'
snapshot = Path(os.environ['HF_HUB_CACHE']) / 'models--meta-llama--Llama-3.1-8B-Instruct' / 'snapshots' / revision
assert (snapshot / 'config.json').is_file() and list(snapshot.glob('*.safetensors')), str(snapshot)
keys = ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_NO_CUDA_MEMORY_CACHING')
print(json.dumps({'python': platform.python_version(), 'executable': sys.executable,
 'package_versions': versions, 'package_installation': 'not_attempted',
 'allocator': {'inherited': dict(zip(keys, sys.argv[1:])), 'effective': {k: os.environ.get(k) for k in keys}},
 'model_snapshot': str(snapshot)}, indent=2))
PY
"$TRAIN_PY" -m pip check > "$RESULTS/pip-check.txt" 2>&1
"$TRAIN_PY" -m pip freeze --all > "$RESULTS/pip-freeze.txt"
cd "$JOB_ROOT/source"
set +e
timeout --signal=TERM --kill-after=30s 14400s "$TRAIN_PY" scripts/execute_round2_train.py \
  --job-root "$JOB_ROOT" --run 2>&1 | tee "$RESULTS/train.log"
codes=("${PIPESTATUS[@]}")
set -e
printf '{"train_exit_code": %s, "log_exit_code": %s}\n' "${codes[0]}" "${codes[1]}" > "$RESULTS/train_exit.json"
if [[ "${codes[1]}" -ne 0 ]]; then exit 2; fi
exit "${codes[0]}"
