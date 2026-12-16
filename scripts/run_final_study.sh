#!/usr/bin/env bash
# One-time held-out test study on the lab GPU (RTX 5090 Alienware).
#
# Runs, in priority order, on the 200 test pairs (100 per task):
#   rules-<task>        Baseline 1 (CPU rules, failure-only view)
#   kernel              49,152-token fused-SDPA sanity probe (~3 s)
#   adapter-<task>      main prompt + frozen R09 adapter      <- the final model
#   base-main-<task>    main prompt, base model
#   base-b2b3-<task>    Baselines 2 and 3, base model
#   eval-*/summary      CPU scoring + results table (non-fatal if it fails here)
#
# Restart skips completed stages and retries interrupted stages. Use tmux so the
# job survives disconnects:
#   tmux new -s final 'bash run_final_study.sh'
set -uo pipefail

TRAIN_ENV="$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
if [[ "$#" -eq 2 && "$1" == --reuse-training-env ]]; then TRAIN_ENV=$2
elif [[ "$#" -ne 0 ]]; then echo 'Usage: bash run_final_study.sh [--reuse-training-env /absolute/path]' >&2; exit 2; fi
[[ "$TRAIN_ENV" == /* ]] || { echo 'Training environment path must be absolute.' >&2; exit 2; }

JOB_ROOT="$PWD"
JOB_NAME="${JOB_ROOT##*/}"
[[ "$JOB_NAME" =~ ^final-test-[0-9]{8}-r[0-9]+$ ]] || { echo "Run this from inside the extracted final-test-YYYYMMDD-rNN directory." >&2; exit 2; }
PY="$TRAIN_ENV/bin/python"
RETURN_ROOT="$HOME/CMSC723"
RETURN_NAME="${JOB_NAME/final-test-/final-test-results-}.tar.gz"
RESULTS="$JOB_ROOT/results"
TASKS=(pick_up_object transport_object)
LLM_CONFIG="$JOB_ROOT/source/configs/llm-dpo-pilot-49k-v1.yaml"
ADAPTER_SPEC="$JOB_ROOT/inputs/adapter/adapter_spec.json"

for f in "$PY" ; do test -x "$f" || { echo "Missing python: $f" >&2; exit 2; }; done
for f in study_spec.json SHA256SUMS run_final_study.sh "${ADAPTER_SPEC#$JOB_ROOT/}"; do
  test -f "$JOB_ROOT/$f" || { echo "Missing $f — is this the extracted job directory?" >&2; exit 2; }
done
command -v timeout >/dev/null || { echo 'GNU timeout is required.' >&2; exit 2; }
command -v flock >/dev/null || { echo 'flock is required.' >&2; exit 2; }
if [[ -n "${BNB_CUDA_VERSION:-}" ]]; then echo 'Unset BNB_CUDA_VERSION before this run.' >&2; exit 2; fi
mkdir -p "$RESULTS"
exec 9>>"$RESULTS/.lock"
flock -n 9 || { echo 'This job is already running.' >&2; exit 2; }

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" | tee -a "$RESULTS/progress.log"; }

gpu_snapshot() {
  { date -u +'%Y-%m-%dT%H:%M:%SZ'; timeout 10 nvidia-smi || true
    timeout 10 nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv || true
  } > "$RESULTS/gpu-$1.txt" 2>&1
}

package_results() {
  local code=$?
  trap - EXIT
  gpu_snapshot exit
  (cd "$JOB_ROOT" && sha256sum -c --quiet SHA256SUMS) > "$RESULTS/input_hash_recheck.log" 2>&1 \
    || { log 'Input hash recheck failed (see results/input_hash_recheck.log)'; code=2; }
  printf '{"script_exit_code": %s, "finished_utc": "%s"}\n' "$code" "$(date -u +%FT%TZ)" > "$RESULTS/runner_exit.json"
  if [[ -e "$RETURN_ROOT/$RETURN_NAME" ]]; then
    mv "$RETURN_ROOT/$RETURN_NAME" "$RETURN_ROOT/$RETURN_NAME.previous-$(date +%s)"
  fi
  tar -czf "$RETURN_ROOT/$RETURN_NAME" -C "$JOB_ROOT" results study_spec.json \
    && (cd "$RETURN_ROOT" && sha256sum "$RETURN_NAME" > "$RETURN_NAME.sha256") \
    && log "Return archive: $RETURN_ROOT/$RETURN_NAME" || exit 2
  exit "$code"
}
trap package_results EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

log "Checking input hashes"
(cd "$JOB_ROOT" && sha256sum -c --quiet SHA256SUMS) > "$RESULTS/input_hash_check.log" 2>&1 \
  || { log 'Input hash check FAILED (see results/input_hash_check.log). Re-extract the archive.'; exit 2; }
gpu_snapshot initial

unset PYTHONHOME PYTORCH_CUDA_ALLOC_CONF PYTORCH_NO_CUDA_MEMORY_CACHING
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$JOB_ROOT/source/src"
export HF_HUB_CACHE="$HOME/CMSC723/telemetry-failure-explainability/weights/hub"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
SNAPSHOT="$HF_HUB_CACHE/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
test -f "$SNAPSHOT/config.json" || { log "Base model snapshot not found at $SNAPSHOT"; exit 2; }
"$PY" -m pip freeze --all > "$RESULTS/pip-freeze.txt" 2>&1 || true

# run_stage NAME DONE_MARKER TIMEOUT_S ALLOWED_EXITS(csv) CMD...
run_stage() {
  local name=$1 marker=$2 limit=$3 allowed=$4; shift 4
  if [[ -e "$marker" ]]; then log "SKIP $name (already finished)"; return 0; fi
  log "START $name"
  local started=$SECONDS code
  (cd "$JOB_ROOT/source" && timeout --signal=TERM --kill-after=30s "${limit}s" "$@") > "$RESULTS/$name.log" 2>&1
  code=$?
  printf '%s\t%s\t%s\n' "$name" "$code" "$((SECONDS - started))" >> "$RESULTS/stages.tsv"
  if [[ ",$allowed," != *",$code,"* ]]; then
    log "FAILED $name (exit $code after $((SECONDS - started)) s). Last lines of results/$name.log:"
    tail -n 25 "$RESULTS/$name.log" | tee -a "$RESULTS/progress.log"
    return 1
  fi
  # The LLM CLI publishes its manifest and outputs together in an atomic rename.
  if [[ "$marker" == *.done ]]; then touch "$marker" || return 1; fi
  log "DONE  $name (exit $code, $((SECONDS - started)) s)"
}

llm_stage() {  # llm_stage NAME TASK OUTDIR VARIANTS... [-- extra args]
  local name=$1 task=$2 outdir=$3; shift 3
  local variants=() extra=()
  while [[ "$#" -gt 0 && "$1" != -- ]]; do variants+=("$1"); shift; done
  [[ "${1:-}" == -- ]] && { shift; extra=("$@"); }
  mkdir -p "$(dirname "$outdir")"
  run_stage "$name" "$outdir/run_manifest.json" 21600 0,1 \
    "$PY" scripts/run_llm.py --bt-dir "$JOB_ROOT/inputs/test/$task/bt" --config "$LLM_CONFIG" \
      --variants "${variants[@]}" --backend hf --output-dir "$outdir" "${extra[@]}" || exit 2
  "$PY" - "$outdir/run_manifest.json" "$name" <<'PY' || exit 2
import json, sys
m = json.load(open(sys.argv[1]))
rt = m.get("backend_provenance") or {}
if rt.get("weights_loaded") is not True or (rt.get("device_placement") or {}).get("validated") is not True:
    sys.exit(f"{sys.argv[2]}: model weights / CUDA placement not confirmed in run_manifest.json")
print(f"{sys.argv[2]}: {m.get('status_counts')}")
PY
}

# 1. Rules baseline (seconds, CPU)
for task in "${TASKS[@]}"; do
  mkdir -p "$RESULTS/rules/$task"
  run_stage "rules-$task" "$RESULTS/rules-$task.done" 600 0 \
    "$PY" scripts/run_baseline.py --bt-dir "$JOB_ROOT/inputs/test/$task/bt" \
      --config "$JOB_ROOT/source/configs/rules.yaml" --output "$RESULTS/rules/$task/baseline_1.jsonl" || exit 2
done

# 2. CUDA kernel sanity probe
if [[ ! -e "$RESULTS/kernel.done" && -e "$RESULTS/kernel-report.json" ]]; then
  mv "$RESULTS/kernel-report.json" "$RESULTS/kernel-report.previous-$(date +%s).json" || exit 2
fi
run_stage kernel "$RESULTS/kernel.done" 180 0 \
  "$PY" scripts/probe_cuda_inference.py --chunk-tokens 2048 --prefix-tokens 49152 \
    --output "$RESULTS/kernel-report.json" || exit 2

# 3. Final model first, then base-model comparisons
for task in "${TASKS[@]}"; do
  llm_stage "adapter-$task" "$task" "$RESULTS/adapter/$task" main -- \
    --adapter-spec "$ADAPTER_SPEC" --adapter-condition enabled
done
for task in "${TASKS[@]}"; do
  llm_stage "base-main-$task" "$task" "$RESULTS/base-main/$task" main
done
for task in "${TASKS[@]}"; do
  llm_stage "base-b2b3-$task" "$task" "$RESULTS/base-b2b3/$task" baseline_2 baseline_3
done
gpu_snapshot after-inference

# 4. Scoring (CPU). Failures here do not affect the generated predictions; rerun on the Mac if needed.
EVAL_CONFIG="$JOB_ROOT/source/configs/eval-study-v1.yaml"
for task in "${TASKS[@]}"; do
  IN="$JOB_ROOT/inputs/test/$task"
  run_stage "eval-base-$task" "$RESULTS/eval-base-$task.done" 1800 0 \
    "$PY" scripts/evaluate.py --metadata "$IN/metadata.csv" --bt-dir "$IN/bt" \
      --manifest "$IN/eval_manifest.json" --split test --config "$EVAL_CONFIG" \
      --predictions "$RESULTS/rules/$task/baseline_1.jsonl" "$RESULTS/base-b2b3/$task/baseline_2.jsonl" \
                    "$RESULTS/base-b2b3/$task/baseline_3.jsonl" "$RESULTS/base-main/$task/main.jsonl" \
      --run-manifest "$RESULTS/rules/$task/baseline_1.manifest.json" "$RESULTS/base-b2b3/$task/run_manifest.json" \
                     "$RESULTS/base-main/$task/run_manifest.json" \
      --output-dir "$RESULTS/eval/base/$task"
  run_stage "eval-adapter-$task" "$RESULTS/eval-adapter-$task.done" 1800 0 \
    "$PY" scripts/evaluate.py --metadata "$IN/metadata.csv" --bt-dir "$IN/bt" \
      --manifest "$IN/eval_manifest.json" --split test --config "$EVAL_CONFIG" --variants main \
      --predictions "$RESULTS/adapter/$task/main.jsonl" --run-manifest "$RESULTS/adapter/$task/run_manifest.json" \
      --output-dir "$RESULTS/eval/adapter/$task"
done
"$PY" "$JOB_ROOT/source/scripts/summarize_final_study.py" --results "$RESULTS" > "$RESULTS/summary.log" 2>&1 \
  && cat "$RESULTS/summary.md" | tee -a "$RESULTS/progress.log" \
  || log 'Summary step failed here; run summarize_final_study.py on the Mac (see results/summary.log).'
log 'All inference stages finished.'
exit 0
