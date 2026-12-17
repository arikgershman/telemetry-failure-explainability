# R13: Step-A Diagnostic — Length-Normalized RPO + Structured-Header Weighting (32 Train + 8 Dev)

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

R13 is a **controlled objective ablation** on the **exact byte-identical R12 reviewed dataset** (**32 unique train pairs + 8 unique dev pairs**, zero data drift, zero new annotations, zero test data), evaluated across **all 24 unique fitting dev prompts** (covering 100% of the 48 fitting dev pairs from the certified 100-pair `dev` split).

## What Changed vs R12 (and Why)

In R12 (pure summed-token DPO, `lr=5e-6`, `beta=0.1`), dev preference margin jumped to `8.4529` (`reward_acc=1.000`), yet greedy dev joint accuracy dipped from `41.7%` (R09) to `37.5%` and `transport_object` grip modes stayed at `0/10`. Forensic audit of R12 identified three mechanical causes:
1. **Off-policy likelihood displacement**: human corrections had mean `ref_chosen_logp = -277.9` vs `ref_rejected_logp = -57.7` (−220.3 nats), so pure DPO gained margin largely by pushing down rejected prose rather than lifting chosen diagnosis tokens.
2. **Token-count starvation of `predicted_failure_mode`**: under `observed_json_v2`, `predicted_failure_mode` (4–7 tokens) is emitted first before any explanation, receiving <3% of the summed-token gradient while ~200 prose/evidence tokens absorb >91%.
3. **Tiny per-token shift**: `8.45 / 200 ≈ 0.042` nats/token over 24 steps at constant `lr=5e-6`.

R13 tests a single focused fix in `configs/training-rpo-step-a-49k-v1.yaml` with **zero extra VRAM and zero extra forward/backward passes**:
- **Length-normalized DPO + NLL anchor (RPO)**: `length_normalize_dpo: true`, `beta: 2.0`, `sft_loss_weight: 1.0` (2:1 chosen pull-up to rejected push-down at initialization; eliminates 5.4× length bias between abstentions and full explanations).
- **Structured-header token upweighting**: `prefix_tokens: 21`, `prefix_weight_multiplier: 8.0` (covers 100% of `{"predicted_failure_mode":"...","predicted_subtask":"...` across all 40 pairs; gives ~47% weighted mass to diagnosis tokens and ~53% to prose/evidence, applied identically to policy and frozen reference log-probs).
- **Cosine LR schedule with warmup**: `learning_rate: 2.0e-5`, `lr_schedule: cosine`, `warmup_steps: 2` (24 steps, decaying to `2.0e-6`), plus per-step `step_history` and `eval_chosen_logp_delta` / `eval_rejected_logp_delta` logging.

All base model/revision/quantization/LoRA/seed/context/allocator/inference settings remain identical to R12 (`meta-llama/Llama-3.1-8B-Instruct` @ `0e9e39f249a16976918f6564b8830bc894c89659`, NF4/BF16, `r=16, alpha=32, dropout=0.0`, `max_length: 49152`, `seed: 723`, fused SDPA only, `PYTORCH_ALLOC_CONF=expandable_segments:True`).

## Prespecified R13 Stages (~80–85 min total on RTX 5090; 14,400 s hard limit)

1. `kernel` (`timeout 180 s`): fresh 49,152-token fused-only SDPA probe (~3 s).
2. `qualification` (`timeout 2,400 s`): reviewed CUDA QLoRA RPO probe on worst-case train shapes + all 8 dev pairs + save/reload (~5–6 min).
3. `training` (`timeout 9,000 s`): fresh-from-base QLoRA RPO (96 pair exposures, 24 optimizer updates) + dev evaluation + save/reload + `verify_adapter` (~60 min).
4. `dev-control-{pick_up_object,transport_object}` (`timeout 1,800 s` each): Step-A adapter disabled (~7.5 min total).
5. `dev-after-{pick_up_object,transport_object}` (`timeout 1,800 s` each): Step-A adapter enabled (~8 min total).

## Step 1 — Transfer R13 to the Alienware (from your Mac)

```bash
scp /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-rpo-step-a-20261128-r13/dpo-rpo-step-a-20261128-r13.tar.gz /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-rpo-step-a-20261128-r13/dpo-rpo-step-a-20261128-r13.tar.gz.sha256 a7l6@10.229.45.109:/home/a7l6/CMSC723/
```

## Step 2 — Run R13 on the Alienware

> [!TIP]
> Since R13 runs ~80–85 minutes, running inside `tmux` or `screen` protects the job if your SSH session drops.

```bash
cd "$HOME/CMSC723" && sha256sum -c dpo-rpo-step-a-20261128-r13.tar.gz.sha256 && tar -xzf dpo-rpo-step-a-20261128-r13.tar.gz && cd dpo-rpo-step-a-20261128-r13 && bash run_rpo_step_a.sh --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

## Step 3 — Copy the return archive back to your Mac

```bash
scp 'a7l6@10.229.45.109:/home/a7l6/CMSC723/dpo-rpo-step-a-results-20261128-r13.tar.gz*' /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-rpo-step-a-20261128-r13/
```

## Step 4 — Verify the return and generate the 4-way comparison (on your Mac)

First verify the returned archive checksum and extract it:

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability/runs/dpo-rpo-step-a-20261128-r13 && shasum -a 256 -c dpo-rpo-step-a-results-20261128-r13.tar.gz.sha256 && mkdir returned && tar -xzf dpo-rpo-step-a-results-20261128-r13.tar.gz -C returned
```

Then run the local CPU verifier and 4-way comparison (`Pre-DPO Base` vs `Round-1 R09` vs `Round-2 Pure-DPO R12` vs `Step-A RPO R13`):

```bash
cd /Users/arikgershman/Desktop/CMSC723/telemetry-failure-explainability && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/dpo-rpo-step-a-20261128-r13/dpo-rpo-step-a-20261128-r13/source/src .venv/bin/python runs/dpo-rpo-step-a-20261128-r13/dpo-rpo-step-a-20261128-r13/source/scripts/verify_rpo_step_a.py --job-root runs/dpo-rpo-step-a-20261128-r13/dpo-rpo-step-a-20261128-r13 --results runs/dpo-rpo-step-a-20261128-r13/returned/results --return-archive runs/dpo-rpo-step-a-20261128-r13/dpo-rpo-step-a-results-20261128-r13.tar.gz --r11-results runs/dpo-round2-rollout-20261125-r11/returned/results --r11-adapter-spec runs/r09-adapter-recovery-20261125/package/adapter_spec.json --r12-results runs/dpo-round2-train-20261128-r12/returned/results --r12-adapter-spec runs/dpo-round2-train-20261128-r12/returned/results/training/adapter_spec.json --output-dir runs/dpo-rpo-step-a-20261128-r13/return-verification
```

This writes:
- `runs/dpo-rpo-step-a-20261128-r13/return-verification/verification.json`
- `runs/dpo-rpo-step-a-20261128-r13/return-verification/comparison/report.md`
- `runs/dpo-rpo-step-a-20261128-r13/return-verification/comparison/comparison.json`
- `runs/dpo-rpo-step-a-20261128-r13/return-verification/comparison/per_item.jsonl`
