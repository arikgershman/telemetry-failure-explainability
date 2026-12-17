# R11: Round-2 On-Policy Train Rollouts (24 New) + 24-Case Dev Evaluation

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

R11 prepares the **on-policy R09 NF4 rollouts** needed for the Round-2 human
correction review workbook (**24 brand-new unique train pairs + 4 brand-new
unique dev pairs = 28 review items**), while simultaneously evaluating
**Pre-DPO (`dev-control`) vs Post-DPO R09 (`dev-after`)** across **all 24
unique fitting dev prompts** from the certified 100-pair `dev` split (covering
100% of the 48 dev pairs that fit the strict `≤ 49,152` budget).

**Zero train/dev/test leakage:**
- **24 new train pairs** come strictly from the 700-pair `train` split, with
  unique `prompt_sha256`s completely disjoint from R09's 8 train prompts and
  disjoint from all `dev` and `test` initial conditions (`4` pickup
  `orientation_error`, `4` pickup `position_error`, `6` transport
  `early_gripper_release`, `6` transport `inadequate_grip_strength`, `4`
  transport `position_error`; combined with R09's 8 train pairs = **32 unique
  train pairs** balanced `7 / 7 / 7 / 11` across the 4 modes).
- **24 unique dev prompts** come strictly from the 100-pair `dev` split
  (covering all 48 fitting dev pairs across all 5 dev initial conditions per
  task, including R09's 4 dev cases + 20 new unique dev prompts).
- **0 test pairs** are included (`test_data_used: false`).
- **No retraining** runs here (`retraining_performed: false`).

## Prespecified R11 Stages (~20–26 min total on RTX 5090; 5,400 s hard limit)

1. `kernel`: fresh 49,152-token fused-only SDPA kernel probe (~2 s).
2. `train-rollout-pick_up_object` (8 cases) & `train-rollout-transport_object`
   (16 cases): R09 NF4 adapter enabled (`--adapter-condition enabled`) on the 24
   brand-new unique train pairs.
3. `dev-control-pick_up_object` (9 cases) & `dev-control-transport_object`
   (15 cases): R09 NF4 adapter disabled (`--adapter-condition disabled`) on all
   24 unique fitting dev prompts.
4. `dev-after-pick_up_object` (9 cases) & `dev-after-transport_object`
   (15 cases): R09 NF4 adapter enabled (`--adapter-condition enabled`) on all
   24 unique fitting dev prompts.

All 7 stages run in separate subprocesses with the exact R09/R10 NF4/BF16 49k
config (`configs/llm-dpo-pilot-49k-v1.yaml`), reused R06 `.venv-training`,
offline cache-only mode, `PYTORCH_ALLOC_CONF=expandable_segments:True`, and
`validate_inference_loaded()` fail-fast checks.

## Step 1 — Transfer R11 to the Alienware (from your Mac)

```bash
scp /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-rollout-20261125-r11/dpo-round2-rollout-20261125-r11.tar.gz /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-rollout-20261125-r11/dpo-round2-rollout-20261125-r11.tar.gz.sha256 a7l6@10.229.45.109:/home/a7l6/CMSC723/
```

## Step 2 — Run R11 on the Alienware

```bash
cd "$HOME/CMSC723" && sha256sum -c dpo-round2-rollout-20261125-r11.tar.gz.sha256 && tar -xzf dpo-round2-rollout-20261125-r11.tar.gz && cd dpo-round2-rollout-20261125-r11 && bash run_round2_rollout.sh --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

## Step 3 — Copy return archive back to your Mac

```bash
scp 'a7l6@10.229.45.109:/home/a7l6/CMSC723/dpo-round2-rollout-results-20261125-r11.tar.gz*' /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-rollout-20261125-r11/
```

## Step 4 — Verify return, score 24-case dev comparison, and generate your Round-2 HTML review workbook (on your Mac)

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-round2-rollout-20261125-r11 && shasum -a 256 -c dpo-round2-rollout-results-20261125-r11.tar.gz.sha256 && mkdir returned && tar -xzf dpo-round2-rollout-results-20261125-r11.tar.gz -C returned
```

Then run the local CPU verifier + Round-2 review workbook builder:

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/dpo-round2-rollout-20261125-r11/dpo-round2-rollout-20261125-r11/source/src .venv/bin/python runs/dpo-round2-rollout-20261125-r11/dpo-round2-rollout-20261125-r11/source/scripts/build_round2_review_packet.py --job-root runs/dpo-round2-rollout-20261125-r11/dpo-round2-rollout-20261125-r11 --results runs/dpo-round2-rollout-20261125-r11/returned/results --return-archive runs/dpo-round2-rollout-20261125-r11/dpo-round2-rollout-results-20261125-r11.tar.gz --r10-results runs/dpo-eval-20261125-r10/returned/results --bt-dir data/processed/production-v2-20261120 --manifest runs/dataset-v2-certification-20261120/handoff/dataset_manifest.json --tokenizer-dir data/raw/tokenizers/llama31-8b-0e9e39f --review-guidance docs/preference-round2-review-guide-20261125.md --output-dir runs/preference-round2-20261125
```

This single command verifies R11 byte-for-byte, writes the full 24-case dev
comparison under `runs/preference-round2-20261125/dev-comparison/report.md`, and
outputs your ready-to-annotate Round-2 HTML workbook at:
- `runs/preference-round2-20261125/review-packet/workbooks/workbook.html`
- `runs/preference-round2-20261125/review-packet/reviewer-packet.zip`
