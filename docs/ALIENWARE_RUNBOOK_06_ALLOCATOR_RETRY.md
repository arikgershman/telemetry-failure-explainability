# Alienware R08: controlled allocator capacity retry

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

In the local commands, replace `lab-gpu` with your SSH destination (an SSH config alias or `user@host`). Start in the local checkout.

R07 verified actual optimizer/save/reload operations at 24,576 and 32,768 tokens, then failed during the 49,152-token policy forward/backward stage. The 57,344-token shape was not attempted. R08 preserves that model, runtime pins, NF4/BF16 settings, exact synthetic token shapes, 512-token completion, optimizer configuration, placement checks, stop-on-first-failure rule, and 45/60-minute cooperative/external compute bounds. No review annotations are needed for this synthetic pilot. It cannot qualify project training.

The runner configures `PYTORCH_ALLOC_CONF=expandable_segments:True` before any model imports, removes the legacy alias and no-caching override, and records their inherited and effective values. The live allocator backend and pre-import environment are bound to the shape plan and return verifier. This tests fragmentation as a hypothesis; it does not assume the longer lengths will fit. PyTorch 2.14 documents the canonical variable, backward-compatible alias and expandable segments in its [allocator documentation](https://docs.pytorch.org/docs/2.14/notes/cuda.html#optimizing-memory-usage-with-pytorch-alloc-conf).

On a caught stage failure, the receipt records public CUDA memory statistics, a text summary and an allocator snapshot. Each diagnostic is independently best effort, with explicit collection errors; an unavailable diagnostic cannot replace the original OOM. These files participate in the returned artifact hashes. No allocation-history recorder, retry, smaller sequence, CPU offload, model download or package upgrade is introduced. A hard process kill can prevent final diagnostics; completed shapes remain verifiable from the previously persisted inventory.

The reusable isolated R06 environment remains at `~/CMSC723/training-capacity-20261121-r06/.venv-training`. It supplied R07's Python 3.12.3, Torch 2.14.1+cu130, Transformers 5.23.0, PEFT 0.21.3 and bitsandbytes 0.50.2 on the RTX 5090. Runtime pins and pip consistency are rechecked, and the exact cached base revision is inventoried again. Reuse performs no package installation; bytecode writes are disabled.

## Mac: upload the verified R08 bundle

The archive SHA-256 and size are recorded in `runs/training-capacity-20261122-r08/transfer-verification.json`; the sidecar contains the executable checksum. `source.json` describes exact working-tree bytes, including new/modified implementation files. Its Git revision is ancestry, not a claim that those bytes are an unmodified Git archive. The packaging utility independently re-extracts and verifies the complete source/payload file sets.

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/training-capacity-20261122-r08"
cd "$RUN/transfer"
shasum -a 256 -c training-capacity-20261122-r08.tar.gz.sha256
scp training-capacity-20261122-r08.tar.gz training-capacity-20261122-r08.tar.gz.sha256 lab-gpu:CMSC723/
```

## Alienware: fresh extraction and bounded execution

Inspect `nvidia-smi` first. Keep all R06/R07 directories and results. Use an absent R08 job/results path and preserve a failed run instead of bypassing its guard or rerunning in place.

```bash
set -euo pipefail
cd "$HOME/CMSC723"
sha256sum -c training-capacity-20261122-r08.tar.gz.sha256
test ! -e training-capacity-20261122-r08
tar -xzf training-capacity-20261122-r08.tar.gz
cd training-capacity-20261122-r08
sha256sum -c SHA256SUMS
bash run_training_capacity.sh --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

The exit trap packages success or failure as `~/CMSC723/training-capacity-results-20261122-r08.tar.gz` plus its checksum. Return those artifacts even if the compute command exits 2. GPU execution is user-driven; building the bundle on the Mac does not launch it.

## Mac: return and verify against frozen source

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/training-capacity-20261122-r08"
cd "$RUN/transfer"
scp lab-gpu:CMSC723/training-capacity-results-20261122-r08.tar.gz lab-gpu:CMSC723/training-capacity-results-20261122-r08.tar.gz.sha256 .
shasum -a 256 -c training-capacity-results-20261122-r08.tar.gz.sha256
cd "$RUN"
"$ROOT/.venv/bin/python" - <<'PY'
from pathlib import Path
import tarfile
out = Path('returned-capacity-r08')
out.mkdir(exist_ok=False)
with tarfile.open('transfer/training-capacity-results-20261122-r08.tar.gz') as archive:
    archive.extractall(out, filter='data')
PY
"$ROOT/.venv/bin/python" "$RUN/source/scripts/verify_training_capacity.py" \
  --results "$RUN/returned-capacity-r08/results" \
  --shape-plan "$RUN/shape_plan.json" \
  --output "$RUN/capacity-return-verification.json"
```

Read `pilot_status`, `completed_lengths`, `allocator_policy_verified` and the failure stage separately from `artifact_verification`. A verified failure remains a failed pilot. Even a fully passing synthetic pilot must be followed by exact reviewed-sequence CUDA qualification before project training.

For a fresh rebuild under a different absent preparation directory, run `scripts/package_training_capacity.py --help`. Keep the R07 shape plan as the baseline. Do not overwrite a distributed transfer or return artifact.
