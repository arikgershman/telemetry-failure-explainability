# Dataset v2 Certification, Enriched BTs (`production-v2-20261120`), and Token-Budget Audit (2026-11-20)

This November 20 record covers simulation certification, grouped development-set compression selection, enriched behavior tree production, and lossless prompt token-budget measurements. Mechanical replay certification and lossless BT production covered all splits. The test split was reserved for the later held-out evaluation. [Download and verify dataset v2](../results/README.md#restore-and-verify-dataset-v2) · [December 16 held-out results](../results/r14-held-out/REPORT.md)

## 1. Raw Dataset & Certification (`dataset-v2`)

- **Raw batch directory:** `data/raw/dataset-v2-20261120/batch_20261120_131205_d90f9d96/`
  - `pick_up_object`: 500 accepted pairs from 502 attempts (`2` rejected: `injection_did_not_fail`); 50 initial conditions x 10 pairs/condition; 125 pairs per failure mode (`position_error`, `orientation_error`, `inadequate_grip_strength`, `early_gripper_release`).
  - `transport_object`: 500 accepted pairs from 500 attempts (`0` rejected); 50 initial conditions x 10 pairs/condition; 125 pairs per failure mode.
  - Producer inputs: `producer_input_version: 2`, pinned SHA-256 (`pick_up_object`: `73a0f6dcbf0a3ead2c12b4ee215f5fba9f29afa70ec333ef29d8c583020b2237`, `transport_object`: `b1fa79de9340ca3a13ea03fed750855c8a0e7e901f5c7dd7b2dbcfe47fa0c531`).
- **Representative replay receipt:** `runs/dataset-v2-certification-20261120/replay-representative/evidence.json`
  - Selected 8/8 representative pairs (32 fresh executions); `status: "matched"`.
- **Full deterministic replay receipt:** `runs/dataset-v2-certification-20261120/replay-all/evidence.json`
  - `pair_records: 1000`, `matched_run_records: 2000`, `mismatched_run_records: 0`
  - `unique_episode_inputs: 595`, `fresh_executions: 1190`
  - `full_dataset_coverage: true`, `source_files_unchanged: true`, `status: "matched"`, `runtime_s: 497.36`
  - `source_inventory_sha256: 6d9364fdac539495cc3b0b3fbb0b210ea94f0f7585ffd3ddbc071aae1378e4ff`
- **Certified frozen handoff:** `runs/dataset-v2-certification-20261120/handoff/`
  - Verified with `python -m telemetry_reasoning.sim.freeze_robot_dataset ... --verify ... --require-certified` (`Dataset verification passed!`)
  - `release_status: "certified"`
  - `inventory_sha256: cfe216b5199a6497471d0a48957f46bddc65c4bc962cca0c05c5b76556b37aff`
  - `dataset_manifest.json` sha256: `fa133810dcd7d20aba65ef9a8fee03151ef0bae2c522451ff6455ca92414d528`
  - `dataset_splits.json` (`seed: 723`, `split_unit: "initial_condition_id"`):
    - `pick_up_object`: `train` 35 conditions (350 pairs), `dev` 5 conditions (50 pairs), `test` 10 conditions (100 pairs)
    - `transport_object`: `train` 35 conditions (350 pairs), `dev` 5 conditions (50 pairs), `test` 10 conditions (100 pairs)

## 2. Grouped Dev Compression Selection & Enriched BTs (`production-v2-20261120`)

- **Dev compression sweeps (`--split dev`, 9 candidates per task):**
  - `runs/dataset-v2-certification-20261120/tune-compression-dev-pickup.json`: sole eligible candidate `k=5;threshold_scale=1` (`config_sha256: eecce4bc8eeda4f70ad38c378f996d1742a2329f28d6101060d6745fad346f07`), `7,343,092` paired payload UTF-8 bytes across 50 dev pairs.
  - `runs/dataset-v2-certification-20261120/tune-compression-dev-transport.json`: sole eligible candidate `k=5;threshold_scale=1` (`config_sha256: eecce4bc8eeda4f70ad38c378f996d1742a2329f28d6101060d6745fad346f07`), `6,889,761` paired payload UTF-8 bytes across 50 dev pairs.
- **Versioned parser config & receipt:**
  - `configs/parser-production-v2.yaml`
  - `configs/parser-production-v2.selection.json` (`dataset_tag: "dataset-v2"`, `test_data_used_for_selection: false`)
- **Published enriched BTs:** `data/processed/production-v2-20261120/` (`production_report.json`)
  - `pair_count: 1000`, `release_status: "certified"`
  - `pick_up_object`: `written_pairs: 500`, `rejected_pairs: 0`, `extra_compressed_crossing: 0`, `missed_compressed_crossing: 0`, `max_absolute_error_s: 0.0`
  - `transport_object`: `written_pairs: 500`, `rejected_pairs: 0`, `extra_compressed_crossing: 0`, `missed_compressed_crossing: 0`, `max_absolute_error_s: 0.0`

## 3. Lossless Token-Budget Audit (`train` & `dev` Only; `test` Unopened)

Tokenized with byte-pinned CPU Llama-3.1-8B-Instruct tokenizer (`data/raw/tokenizers/llama31-8b-0e9e39f`, `reserved_output_tokens: 2048`) and recorded in `runs/dataset-v2-certification-20261120/token-budget-{dev,train}-columnar.json` plus `runs/dataset-v2-certification-20261120/token-budget-audit-v2-summary.json`:

- **65,536 context window (`telemetry_columnar_v1`, max input `63,488`):**
  - `dev` (`300` intended variant requests across `100` pairs): **`267 / 300` fitting requests (`89.0%`)**, **`89 / 100` fitting `main` pairs** (`pick_up_object`: `46 / 50`; `transport_object`: `43 / 50`).
    - `pick_up_object` `main` input tokens: `min=31,363`, `p50=50,845`, `p90=51,834`, `max_fitting=51,834`, `max_overall=190,459`.
    - `transport_object` `main` input tokens: `min=23,791`, `p50=42,545`, `p85=50,572`, `max_fitting=51,694` (`<= 51,834` across both tasks), `max_overall=150,694`.
  - `train` (`2,100` intended variant requests across `700` pairs): **`1,851 / 2,100` fitting requests (`88.1%`)**, **`617 / 700` fitting `main` pairs** (`pick_up_object`: `303 / 350`; `transport_object`: `314 / 350`).
    - `pick_up_object` `main` input tokens: `min=29,914`, `p50=49,864`, `p85=52,471`, `max_fitting=54,123`, `max_overall=188,087`.
    - `transport_object` `main` input tokens: `min=23,372`, `p50=41,832`, `p85=49,820`, `max_overall=162,627`.
    - Condition-group availability on `train` at `65,536`: `17` complete `10/10`-pair groups (`7` pickup, `10` transport) and `67 / 70` groups with `>= 8` fitting pairs.
- **Implication for QLoRA (`Option B`):** Every single `65,536`-fitting request on `dev` (`<= 51,834`) and `train` (`<= 54,123`) leaves a bimodal gap (`54,123` to `126,427`), so `max_length: 57,344–65,536` covers **100%** of 65K-fitting train/dev prompts under lossless `telemetry_columnar_v1` without truncation.
