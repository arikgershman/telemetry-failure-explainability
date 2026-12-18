# Alienware R07: measured placement and bounded NF4 capacity retry

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

In the local commands, replace `lab-gpu` with your SSH destination (an SSH config alias or `user@host`). Start in the local checkout.

**Ready for user execution.** Frozen source: `5087234c5ecbdace8dc8f30a8df3394571154c5a`. Transfer SHA-256: `31b6628a22703e2d234250d4647039ce7655f0ca91109c3c47b33039baabb7bb`, 2,739,045 bytes. Fresh extraction verifies 282 payload hashes, all 278 exact source files and the complete file set. The retry has not been launched.

R06 returned a verified setup failure before any forward, backward or optimizer operation. It recorded zero CUDA OOMs. Its guard required optional `hf_device_map` metadata, which the pinned Transformers loader can omit for a single-device load. The return did not record the actual tensor placements, so R06 cannot establish whether any tensor was offloaded or whether training fits.

R07 checks every actual parameter and buffer against the selected CUDA device, rejects CPU/disk/meta placement, other GPUs and active offload hooks, and retains present dispatch metadata as an additional consistency check. It saves placement diagnostics before validation and on reload. The same check is shared by capacity, genuine qualification and training. No memory floor, model setting, sequence length or output protocol is relaxed.

The compute contract remains four synthetic lengths **24,576 / 32,768 / 49,152 / 57,344**, 512 completion tokens, at most one optimizer update per length, stop on first failure, 45-minute cooperative and 60-minute external timeout plus 30-second kill grace. Real reference, forward/backward, optimizer, save and reload operations are measured. Synthetic adapters are discarded for study purposes; no outcome qualifies project training.

Reuse the successfully installed isolated R06 training environment **read-only**. R07 records pip checks/freeze and revalidates the pinned runtime. It does not reinstall packages, modify `.venv-gpu`, or alter R06. Cached weights and the exact R06 synthetic shape plan are reused. Genuine reviews are unnecessary for this capacity pilot.

## 1. Mac: verify and upload

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/training-capacity-20261122-r07"
cd "$RUN/transfer"
shasum -a 256 -c training-capacity-20261122-r07.tar.gz.sha256
scp training-capacity-20261122-r07.tar.gz training-capacity-20261122-r07.tar.gz.sha256 lab-gpu:CMSC723/
```

## 2. Alienware: fresh extraction and execution

Inspect `nvidia-smi` first. Retain all prior directories and return files.

```bash
set -euo pipefail
cd "$HOME/CMSC723"
sha256sum -c training-capacity-20261122-r07.tar.gz.sha256
test ! -e training-capacity-20261122-r07
tar -xzf training-capacity-20261122-r07.tar.gz
cd training-capacity-20261122-r07
sha256sum -c SHA256SUMS
bash run_training_capacity.sh --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

If a stage fails, return the diagnostic without rerunning or bypassing its guard. The exit trap packages results even after a compute failure. The new return name is `training-capacity-results-20261122-r07.tar.gz`; do not substitute the R06 return.

## 3. Mac: return and verify

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/training-capacity-20261122-r07"
cd "$RUN/transfer"
scp lab-gpu:CMSC723/training-capacity-results-20261122-r07.tar.gz lab-gpu:CMSC723/training-capacity-results-20261122-r07.tar.gz.sha256 .
shasum -a 256 -c training-capacity-results-20261122-r07.tar.gz.sha256
cd "$RUN"
"$ROOT/.venv/bin/python" - <<'PY'
from pathlib import Path
import tarfile
out = Path('returned-capacity-r07')
out.mkdir(exist_ok=False)
with tarfile.open('transfer/training-capacity-results-20261122-r07.tar.gz') as archive:
    archive.extractall(out, filter='data')
PY
"$ROOT/.venv/bin/python" "$RUN/source/scripts/verify_training_capacity.py" \
  --results "$RUN/returned-capacity-r07/results" \
  --shape-plan "$RUN/shape_plan.json" \
  --output "$RUN/capacity-return-verification.json"
```

`artifact_verification=passed` means the returned evidence verifies. Inspect `pilot_status` and `completed_lengths` separately. A valid failure receipt is still a failed pilot. R07 additionally requires measured placement proof and saved placement artifacts for every passed length.

## Review timing

Hold the full R06 99-item preference review. See [the review approach and R06 findings](r06-findings-and-review-approach-20261122.md). Actual preferences are required before the first genuine reviewed-data optimizer smoke, rather than before this synthetic capacity retry. Explanation reviews of trained-model outputs belong after development inference and before reporting human evaluation.
