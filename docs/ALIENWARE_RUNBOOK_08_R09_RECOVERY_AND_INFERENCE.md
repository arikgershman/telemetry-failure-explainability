# R10: R09 Adapter Recovery and Matched Before/After Dev Inference

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

Run R09 (`runs/dpo-pilot-20261123-r09/`) completed all 12 QLoRA DPO updates
(8 reviewed train pairs × 3 passes = 24 pair exposures; 256 updated BF16 LoRA
tensors; frozen-reference checks and save/reload logit & tensor byte checks
passed; post-training dev DPO loss `0.5903`, preference reward accuracy `1.000`
across 4 dev pairs; zero CUDA OOMs) before failing on two post-training /
inference integration bugs.

**No retraining is performed in R10.** R10 evaluates the transparently recovered,
byte-identical R09 LoRA weights (`adapter_model.safetensors`, SHA-256
`0641229b9cc6c3d42c552c101452338f8229a77fa3e3a093904d47e71ab3b439`) on the same
four fixed dev cases under matched NF4/BF16 inference so we can compare post-DPO
outputs directly against the pre-DPO baseline.

## Root causes fixed before R10

| # | Bug | Impact in R09 / Latent Risk | Fix |
| --- | --- | --- | --- |
| 1 | `peft.LoraConfig(...)` in `training.py` and `training_qualification.py` omitted `revision=config.revision` (and `save_embedding_layers=False`). | PEFT 0.21.3 wrote `"revision": null` into `adapter_config.json`; `verify_adapter()` rejected it after all 12 DPO updates completed, and the failure handler left a stale `adapter_spec.json`. | Pass `revision=config.revision` to all `LoraConfig` calls, pass `save_embedding_layers=False` to all `save_pretrained` calls, validate saved `adapter_config.json` during qualification and before manifest write, and delete stale `adapter_spec.json` on post-write failure. |
| 2 | `HFBackend._load_model()` in `llm.py` required non-empty `model.hf_device_map` for `bnb_nf4_bf16_v1`. | Transformers 5.23.0 omits `hf_device_map` on single-device CUDA loads; all 4 R09 baseline requests failed before text generation and leaked VRAM across batches. | Replaced with `validate_single_cuda_placement()` (`device_placement.py`), added post-adapter CUDA placement check, exposed `device_placement` in provenance, added VRAM cleanup on load errors, and added `validate_inference_loaded()` fail-fast checks in `execute_dpo_pilot.py` and `execute_dpo_eval.py`. |
| 3 | **Latent bug caught during audit:** `adapters.load_verified_adapter()` checked `getattr(base_model.config, "_commit_hash", None) != verified.spec.base_revision`. | Transformers 5.23.0 strips `_commit_hash` (`None` on local loads, confirmed in R09's `resolved_revision: null`). This would have crashed 100% of `control-*` and `after-*` adapter inference stages. | Added explicit `loaded_revision` keyword parameter passed from `HFBackend._load_model()`, still failing closed if either `model_revision` or `loaded_revision` mismatches or both are `None`. |
| 4 | Minor latent fixes | `HFBackend.provenance()` unwrapped `base_model.model` fallback for PEFT wrappers; `export_dpo_comparison_review.py` passed `run["response_policy"]` explicitly; `verify_dpo_pilot.py` / `verify_dpo_eval.py` / `recover_dpo_adapter.py` disabled bytecode writes while loading frozen scripts so immutable jobs cannot be polluted by `__pycache__`. | Applied and covered by unit/integration tests. |

## Recovered R09 adapter provenance

Original R09 artifacts under `runs/dpo-pilot-20261123-r09/` and
`runs/r09-findings-20261125/` are **completely untouched** and verified
byte-for-byte against `dpo-pilot-results-20261123-r09.tar.gz`.

Recovery output: `runs/r09-adapter-recovery-20261125/`
- Receipt: `runs/r09-adapter-recovery-20261125/recovery_report.json`
- Recovered package: `runs/r09-adapter-recovery-20261125/package/`
- Adapter ID: `main-dpo-pilot-20261123-r09-recovered`
- Weights (`adapter/adapter_model.safetensors`): byte-identical, `27,297,544` bytes, SHA-256 `0641229b9cc6c3d42c552c101452338f8229a77fa3e3a093904d47e71ab3b439` (256 finite BF16 LoRA tensors)
- Only repaired field: `adapter/adapter_config.json` `"revision": null` → `"0e9e39f249a16976918f6564b8830bc894c89659"`
- Recovered `adapter_spec.json` SHA-256: `6e238211fce0cfe69c36cf5b02e662b6b8f995ff9ee4f5a73a7002d7800393f2` (verified by `adapters.verify_adapter()`)

## Prespecified R10 inference-only evaluation

| Component | Fixed choice |
| --- | --- |
| Retraining | **None** (`retraining_performed: false`); evaluates recovered R09 adapter |
| Fixed dev cases | Same 4 dev cases: `pick_up_object` (`000005`, `000010`, ic `31`) and `transport_object` (`000096`, `000122`, ic `0`) |
| Test data | None (`test_data_used: false`) |
| Base | Pinned `meta-llama/Llama-3.1-8B-Instruct` revision `0e9e39f249a16976918f6564b8830bc894c89659` |
| Precision | BnB NF4 double quantization, BF16 compute, single CUDA device |
| Inference config | `configs/llm-dpo-pilot-49k-v1.yaml` (49,152 ctx, 2,048 max new tokens, 2,048 prefill chunks, greedy, seed 723, `telemetry_columnar_v1`, `observed_json_v2`, `strict_json_v1`) |
| Environment | Reused R06 `.venv-training`; offline; zero package installations |
| Allocator | `PYTORCH_ALLOC_CONF=expandable_segments:True`, competing aliases unset |
| Hard time limit | 3,600 s total (expected wall time ~10–20 min on RTX 5090) |

The 8 bounded stages run in separate subprocesses so GPU memory is released between stages:
1. `kernel`: fresh 49,152-token fused-only SDPA kernel probe (must pass all 4 shapes without math fallback).
2. `pretraining-pick_up_object` & `pretraining-transport_object`: literal pretrained NF4 base (no adapter loaded).
3. `control-pick_up_object` & `control-transport_object`: recovered R09 adapter loaded with `--adapter-condition disabled` (primary pre-DPO control).
4. `after-pick_up_object` & `after-transport_object`: recovered R09 adapter loaded with `--adapter-condition enabled` (post-DPO treatment).
5. `comparison`: `compare_dpo_pilot.py` verifies `pretraining == control` (no baseline drift) and compares `control` (pre-DPO) vs `after` (post-DPO) on every fixed dev case.

Every inference stage is checked by `validate_inference_loaded()` immediately after exit; any failure to load weights, tokenizer, or validated CUDA placement stops the run immediately.

## On the Alienware

Transfer these two files from your local machine to `$HOME/CMSC723` on the Alienware:

```text
runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10.tar.gz
runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10.tar.gz.sha256
```

Then run on the Alienware:

```bash
cd "$HOME/CMSC723"
sha256sum -c dpo-eval-20261125-r10.tar.gz.sha256
tar -xzf dpo-eval-20261125-r10.tar.gz
cd dpo-eval-20261125-r10
bash run_dpo_eval.sh \
  --reuse-training-env "$HOME/CMSC723/training-capacity-20261121-r06/.venv-training"
```

The runner is completely offline, reuses the existing cached Llama-3.1-8B-Instruct
snapshot under `$HOME/CMSC723/telemetry-failure-explainability/weights/hub`, and
refuses an existing `results/` directory or return archive.

Copy these two return files back to `runs/dpo-eval-20261125-r10/` on your local machine (even if the run exits nonzero):

```text
$HOME/CMSC723/dpo-eval-results-20261125-r10.tar.gz
$HOME/CMSC723/dpo-eval-results-20261125-r10.tar.gz.sha256
```

Exit codes:
- `0`: all 8 stages completed, `pretraining == control` matched identically, and zero generation errors occurred (does not itself claim improvement).
- `1`: all 8 stages completed, but baseline drift or generation errors occurred; `results/comparison/` is retained for inspection.
- `2` / `124`: setup, load, validation, or timeout failure; all logs and snapshots are packaged in the return archive.

## Verify and report results locally after return

1. Verify the return archive checksum and extract into a fresh `returned/` directory:

```bash
cd runs/dpo-eval-20261125-r10
shasum -a 256 -c dpo-eval-results-20261125-r10.tar.gz.sha256
mkdir returned
tar -xzf dpo-eval-results-20261125-r10.tar.gz -C returned
cd ../..
```

2. Run the frozen CPU verifier to check archive bytes, payload immutability, kernel/runtime receipts, and independently recompute the before/after comparison:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/source/src \
.venv/bin/python \
  runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/source/scripts/verify_dpo_eval.py \
  --job-root runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10 \
  --results runs/dpo-eval-20261125-r10/returned/results \
  --return-archive runs/dpo-eval-20261125-r10/dpo-eval-results-20261125-r10.tar.gz \
  --output-dir runs/dpo-eval-20261125-r10/return-verification
```

3. Inspect the matched pre-DPO vs post-DPO results:
   - `runs/dpo-eval-20261125-r10/return-verification/verification.json`
   - `runs/dpo-eval-20261125-r10/return-verification/comparison-local/report.md` (summary table of `failure_mode_accuracy`, `failed_subtask_accuracy`, `joint_accuracy`, `coverage`, `abstain_rate`, `error_rate`, baseline equivalence check, and paired transitions)
   - `runs/dpo-eval-20261125-r10/return-verification/comparison-local/comparison.json`
   - `runs/dpo-eval-20261125-r10/return-verification/comparison-local/per_item.jsonl` (item-by-item pre-DPO vs post-DPO predictions, citations, and explanations)

4. If `comparison_valid` is `true`, export the blinded human comparison workbook to evaluate explanation quality across any changed usable responses:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/source/src \
.venv/bin/python \
  runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/source/scripts/export_dpo_comparison_review.py \
  --before-dir runs/dpo-eval-20261125-r10/returned/results/control \
  --after-dir runs/dpo-eval-20261125-r10/returned/results/after \
  --bt-dir runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/inputs/evaluation \
  --manifest runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/inputs/dataset_manifest.json \
  --cohort runs/dpo-eval-20261125-r10/dpo-eval-20261125-r10/inputs/cohort.json \
  --comparison-dir runs/dpo-eval-20261125-r10/return-verification/comparison-local \
  --output-dir runs/dpo-eval-20261125-r10/comparison-review
```

## Verification boundary

Local CPU tests verify adapter recovery, strict `verify_adapter()` checks,
inference placement/revision logic, transfer packaging, shell orchestration, and
independent CPU comparison recomputation on explicit fixtures. Actual 8B NF4
GPU generation on the Alienware RTX 5090 and resulting pre-DPO vs post-DPO
accuracy, citation support, and blinded explanation quality remain unmeasured
until R10 returns.
