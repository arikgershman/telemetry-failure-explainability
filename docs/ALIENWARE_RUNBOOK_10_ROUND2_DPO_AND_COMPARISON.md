# R12: Round-2 QLoRA DPO Training (32 Train + 8 Dev) and 3-Way Dev Comparison

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

R12 trains a **fresh-from-base QLoRA DPO adapter** on the combined **Round-1 + Round-2 human-reviewed preferences** (**32 unique train pairs + 8 unique dev pairs = 40 unique prompts**, zero overlap, zero test data), then evaluates both **Pre-DPO Base (`dev-control`, adapter disabled)** and **Round-2 DPO (`dev-after`, adapter enabled)** across **all 24 unique fitting dev prompts** (covering 100% of the 48 fitting dev pairs from the certified 100-pair `dev` split).

After returning the archive to your Mac, `verify_round2_train.py` independently verifies every training, qualification, and inference receipt and generates the complete **3-way comparison**:
- **Pre-DPO Base** (`dev-control`, verified zero-drift against R11 `dev-control`)
- **Round-1 DPO (R09, 8 train pairs)** (verified from R11 `dev-after`)
- **Round-2 DPO (R12, 32 train pairs)** (`dev-after`)

across all **24 unique fitting dev prompts**, **48 multiplicity-weighted fitting dev pairs**, **dev-membership slices** (16 completely unreviewed dev prompts vs 4 R09 dev-packet prompts vs 4 Round-2 dev-packet prompts; zero gradients ever touch any dev prompt), and all **5 fitting `(task, failure_mode)` cells**.

## Configuration & Proven Safeguards

- **Training config**: `configs/training-dpo-round2-49k-v1.yaml`
  - Base: `meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659`, NF4 double-quant + BF16 compute, fused SDPA only, zero truncation (`max_length: 49152`).
  - LoRA: `r=16, alpha=32, dropout=0.0`, `target_modules=[q_proj, k_proj, v_proj, o_proj]`, pinned `revision` written to `adapter_config.json`.
  - Optimization: `epochs=3.0` (`32 × 3 = 96` pair exposures), `gradient_accumulation_steps=4` (**24 optimizer updates**), `lr=5e-6`, `beta=0.1`, `seed=723`.
- **Token lengths (all 40 pairs audited with locked Llama-3.1 tokenizer)**:
  - Train (`n=32`): `23,919 – 46,991` tokens (mean `31,402`; the single longest row is the exact `46,991`-token row that already completed with 0 OOMs and 0 allocator retries in R09).
  - Dev (`n=8`): `24,382 – 33,909` tokens (mean `29,409`).
- **Environment & Memory**:
  - Reuses `$HOME/CMSC723/training-capacity-20261121-r06/.venv-training` offline (zero package installs).
  - Enforces `PYTORCH_ALLOC_CONF=expandable_segments:True`, unsets `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_NO_CUDA_MEMORY_CACHING`, refuses `BNB_CUDA_VERSION`, verifies exact `QLORA_PINS` and cached Llama snapshot.
  - Runs `validate_single_cuda_placement` (no `hf_device_map` dependency), `loaded_revision` check (Transformers 5.23 compatible), `revision` check in both qualification and training, and `verify_adapter()` immediately after training.

## Prespecified R12 Stages (~80–95 min total on RTX 5090; 14,400 s / 4 hr hard limit)

1. `kernel` (`timeout 180 s`): fresh 49,152-token fused-only SDPA probe (~3 s).
2. `qualification` (`timeout 2,400 s`): reviewed CUDA QLoRA probe on worst-case train shapes + all 8 dev pairs + save/reload (~5–6 min).
3. `training` (`timeout 9,000 s` / 2.5 hr): fresh-from-base QLoRA DPO training (96 pair exposures, 24 optimizer updates) + dev preference evaluation + save/reload + `verify_adapter` (~60–70 min).
4. `dev-control-pick_up_object` (`timeout 1,800 s`, 9 cases) & `dev-control-transport_object` (`timeout 1,800 s`, 15 cases): Round-2 adapter disabled (~7.5 min total).
5. `dev-after-pick_up_object` (`timeout 1,800 s`, 9 cases) & `dev-after-transport_object` (`timeout 1,800 s`, 15 cases): Round-2 adapter enabled (~8 min total).

## Step 1 — Transfer R12 to the Alienware (from your Mac)

```bash
scp /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-train-20261128-r12/dpo-round2-train-20261128-r12.tar.gz /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-train-20261128-r12/dpo-round2-train-20261128-r12.tar.gz.sha256 a7l6@10.229.45.109:/home/a7l6/CMSC723/
```

## Step 2 — Run R12 on the Alienware

> [!TIP]
> Since R12 runs ~85–95 minutes, running inside `tmux` or `screen` protects the job if your SSH session drops.

```bash
cd "$HOME/CMSC723" && sha256sum -c dpo-round2-train-20261128-r12.tar.gz.sha256 && tar -xzf dpo-round2-train-20261128-r12.tar.gz && cd dpo-round2-train-20261128-r12 && bash run_round2_train.sh --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

## Step 3 — Copy the return archive back to your Mac

```bash
scp 'a7l6@10.229.45.109:/home/a7l6/CMSC723/dpo-round2-train-results-20261128-r12.tar.gz*' /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-train-20261128-r12/
```

## Step 4 — Verify the return and generate the 3-way comparison (on your Mac)

First verify the returned archive checksum and extract it:

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-train-20261128-r12 && shasum -a 256 -c dpo-round2-train-results-20261128-r12.tar.gz.sha256 && mkdir returned && tar -xzf dpo-round2-train-results-20261128-r12.tar.gz -C returned
```

Then run the local CPU verifier and 3-way comparison (`Pre-DPO Base` vs `Round-1 R09` vs `Round-2 R12`):

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/dpo-round2-train-20261128-r12/dpo-round2-train-20261128-r12/source/src .venv/bin/python runs/dpo-round2-train-20261128-r12/dpo-round2-train-20261128-r12/source/scripts/verify_round2_train.py --job-root runs/dpo-round2-train-20261128-r12/dpo-round2-train-20261128-r12 --results runs/dpo-round2-train-20261128-r12/returned/results --return-archive runs/dpo-round2-train-20261128-r12/dpo-round2-train-results-20261128-r12.tar.gz --r11-results runs/dpo-round2-rollout-20261125-r11/returned/results --r11-adapter-spec runs/r09-adapter-recovery-20261125/package/adapter_spec.json --output-dir runs/dpo-round2-train-20261128-r12/return-verification
```

This writes:
- `runs/dpo-round2-train-20261128-r12/return-verification/verification.json`
- `runs/dpo-round2-train-20261128-r12/return-verification/comparison/report.md`
- `runs/dpo-round2-train-20261128-r12/return-verification/comparison/comparison.json`
- `runs/dpo-round2-train-20261128-r12/return-verification/comparison/per_item.jsonl`
