# Alienware R06: bounded NF4 training-capacity pilot

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

In the local commands, replace `lab-gpu` with your SSH destination (an SSH config alias or `user@host`). Start in the local checkout.

**Historical run completed with a verified setup failure.** No length or optimizer operation completed. Use [the R07 retry](ALIENWARE_RUNBOOK_05_CAPACITY_RETRY.md) and [the November 22 findings](r06-findings-and-review-approach-20261122.md); preserve these executed R06 commands and artifacts.

This is a **synthetic capacity experiment**, run while people review the R05 candidates. It performs at most four optimizer updates on arbitrary repeated token IDs. It produces no reviewed-data adapter or project-training qualification. Keep R05 and the inference environment intact. No test examples or model predictions enter this pilot.

**Ready for user execution.** Frozen executable source: `015a789357d05510913d33860a2301a7e9aca46c`. Transfer SHA-256: `3a3953a5e90efad74361a3392fac740d4eedd5428696d4bced1f89c1e2232a92` (2,727,295 bytes). All 276 payload hashes, 272 exact Git-archive source files and the complete extracted file set verify in a fresh directory. GPU execution has not started. Local evidence is `runs/training-capacity-20261121-r06/transfer-verification.json`.

The four complete sequence lengths are **24,576, 32,768, 49,152 and 57,344 tokens**, each with a 512-token completion including EOS. Each length independently loads NF4/double-quantized weights, computes adapter-disabled reference probabilities, runs sequential policy forward/backward, verifies finite nonzero gradients and an actual update, checks the frozen base/reference, saves and reloads optimizer/adapter artifacts, and compares inference before/after reload. It releases the original model before reloading. There is one update per length, with no automatic retry or shrinking after failure.

The compute pilot has a **45-minute cooperative deadline** between operations and an external **60-minute timeout** plus 30 seconds to kill a stuck process. Dependency installation precedes that compute limit; each pip install has a separate 20-minute limit. The script creates its own `.venv-training` inside the fresh job directory, using the existing Python 3.12 interpreter only to create it. It records installation reports, complete package versions, cached checkpoint hashes, GPU snapshots, operation timings and memory. Model loading is offline, pinned to the existing cached checkpoint. The `nvidia-smi` CUDA capability version does not override Torch's pinned CUDA 13.0 runtime.

The shape plan is tied to a CPU audit of all 99 prospective preference items and both complete candidate sequences. Its longest shape covers the selected prompts plus the declared 2,048-token output reserve. This does **not** prove capacity for every 65,536-token input, different completion lengths, genuine reviewer edits, gradient accumulation across an experiment, or adapter quality. A completed synthetic pilot remains unusable as the launcher's genuine reviewed-data qualification receipt.

All **198 actual/proposed complete candidate sequences** pass prefix, EOS, mask and budget audits. Their longest complete sequence is **51,988 tokens**; the longest prompt plus output reserve is **53,882**. Completion lengths range from 34 to 247 tokens including EOS, below the pilot's deliberately larger 512-token tail. Human corrections can change these lengths and require another exact audit.

## 1. Mac: verify and upload

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/training-capacity-20261121-r06"
cd "$RUN/transfer"
shasum -a 256 -c training-capacity-20261121-r06.tar.gz.sha256
scp training-capacity-20261121-r06.tar.gz training-capacity-20261121-r06.tar.gz.sha256 lab-gpu:CMSC723/
```

## 2. Alienware: fresh extraction and execution

Inspect `nvidia-smi` and use the same Ubuntu bash workflow as R05. Run the following once; retain the directory and returned diagnostic if installation, a shape, or a timeout fails. Do not start later shapes manually.

```bash
set -euo pipefail
cd "$HOME/CMSC723"
sha256sum -c training-capacity-20261121-r06.tar.gz.sha256
test ! -e training-capacity-20261121-r06
tar -xzf training-capacity-20261121-r06.tar.gz
cd training-capacity-20261121-r06
sha256sum -c SHA256SUMS
bash run_training_capacity.sh
```

The script uses the existing cached model at `~/CMSC723/telemetry-failure-explainability/weights/hub`, and installs pinned training packages in the new directory. It does not install into `.venv-gpu`. A failed compute operation returns exit 2; an installation failure may retain pip's own nonzero code. The exit trap packages evidence in either case. A hard timeout can leave the last stage marked `running`; that is incomplete evidence. Return the files even when the script exits nonzero.

Return artifact: `~/CMSC723/training-capacity-results-20261121-r06.tar.gz` and its adjacent `.sha256`. The archive includes results and the discarded synthetic adapter/optimizer artifacts, not the virtual environment or base checkpoint.

## 3. Mac: return, extract and verify

```bash
ROOT=$(git rev-parse --show-toplevel)
RUN="$ROOT/runs/training-capacity-20261121-r06"
cd "$RUN/transfer"
scp lab-gpu:CMSC723/training-capacity-results-20261121-r06.tar.gz lab-gpu:CMSC723/training-capacity-results-20261121-r06.tar.gz.sha256 .
shasum -a 256 -c training-capacity-results-20261121-r06.tar.gz.sha256
cd "$RUN"
"$ROOT/.venv/bin/python" - <<'PY'
from pathlib import Path
import tarfile
out = Path('returned-capacity-r06')
out.mkdir(exist_ok=False)
with tarfile.open('transfer/training-capacity-results-20261121-r06.tar.gz') as archive:
    archive.extractall(out, filter='data')
PY
"$ROOT/.venv/bin/python" "$RUN/source/scripts/verify_training_capacity.py" \
  --results "$RUN/returned-capacity-r06/results" \
  --shape-plan "$RUN/capacity-audit/shape_plan.json" \
  --output "$RUN/capacity-return-verification.json"
```

The verifier distinguishes a completed pilot, a failed measured operation and an incomplete timeout. It checks the source/config/shape-plan binding and saved artifact hashes. Receipt-only partial evidence cannot establish verified completed capacity. Every outcome reports `qualified_for_project_training=false`.

## 4. Before actual training

Import genuine reviewer decisions; preserve ties/skips and original grouped splits. Export exact reviewed response bytes using `observed_json_v2`; repeat complete chosen/rejected/EOS/mask and context audits after any reviewer edit. Then qualify that exact export, configuration and source on this GPU with real reference, backward, optimizer, save, reload and dev operations. Start with a small genuine optimizer smoke before the declared experiment. A capacity failure informs a separately declared next plan; it does not authorize dropping observations, truncating prompts, fabricating preferences or changing held-out choices.

Review preparation instructions are in [the R06 review guide](review-preparation-r06-20261121.md). R05 does not require another inference run.
