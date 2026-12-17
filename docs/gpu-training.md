# Reviewed-data GPU adapter training

> **Historical project record.** This page describes the setup or status at that milestone. For the completed R14 evaluation and public verification steps, see the [submission README](../README.md).

November 23: the verified R08 return adds successful synthetic optimizer/save/reload at 49,152 tokens, then fails at 57,344. The [current findings and released correction pilot](r08-findings-and-dpo-readiness-20261123.md) use a 49,152 ceiling. Completed diagnostic ratings contain no DPO orderings and all eight cases are dev. The older 57,344 draft is superseded. Genuine reviewed-data CUDA qualification remains required; qualification/launch also bind allocator settings and the measured backend.

The [R09 reviewed DPO runbook](ALIENWARE_RUNBOOK_07_REVIEWED_DPO_PILOT.md) prepares the next real experiment while correction reviews are pending. It uses a separate three-epoch/accumulation-two config, literal pretrained NF4 dev generation, exact reviewed-data qualification, fresh-base training, and matched disabled/enabled adapter evaluation. The one-epoch 49k smoke config remains separate. No preference or GPU result is supplied by staging.

The optional `scripts/train_adapter.py` entrypoint prepares one **LoRA/DPO
adapter for one explicit model variant**. Its default mode only checks CPU
inputs. Optimization, trained-adapter inference, and quality acceptance have not
run on this laptop. No reviewed project preference dataset exists yet; the
synthetic formatter demonstration is explicitly refused by this launcher.

The launcher uses the same immutable Llama-3.1-8B-Instruct checkpoint and
revision as inference. It supports a dedicated single-process CUDA/BF16 profile,
with a frozen base model as DPO reference by disabling the trainable PEFT
adapter. It does not merge adapters into base weights, upload artifacts, run on
the CPU/MPS, or mix baseline/main prompt variants.

## Before optimization

Create reviewed train and dev preferences using `scripts/prepare_dpo_data.py`.
Each annotation must retain its reviewer, timestamp, rationale, unique annotation
ID, and exact BT/prompt hashes. Test preferences never enter the export. The
formatter's `training_acceptance` must be `reviewed_annotations_supplied`;
`synthetic_demo_only` cannot pass checking or reach GPU preflight.

Run the default CPU check against a fresh, absent intended output path:

```bash
PYTHONPATH=src python scripts/train_adapter.py \
  --data-dir data/processed/reviewed-preferences \
  --config configs/training-gpu.yaml --variant main \
  --output-dir runs/main-dpo-v1 --check
```

This imports no Torch, Transformers, TRL, PEFT, or Datasets runtime and performs
no downloads or weight loading. It verifies portable export bytes/counts,
complete unique sidecar row coverage, reviewed annotation provenance, exact
prompt/response hashes, matching chosen-SFT views, and disjoint task/initial
condition train/dev groups. Every task-local pair retains its group across
variants. One explicit variant must have nonempty train and dev rows.
`--check-original-inputs` additionally verifies original local formatter inputs;
omit it after transferring an already verified export to another machine.
Neither mode upgrades the archived dataset's certification status.

After reviewed annotations exist, add
`--tokenizer-dir data/raw/tokenizers/llama31-8b-0e9e39f` to this CPU check. This
optional mode verifies the tokenizer's pinned byte inventory and computes exact
prompt/completion budgets locally, without model weights or device creation.
It can import tokenizer/runtime helpers, unlike the default dependency-light
check. Choose and record a training context budget using this audit before
launching optimization. The current production dev audit found a minimum main
prompt of 25,309 tokens before completions, so the default 8,192-token starting
profile cannot fit any of those main records. It is not a practical training
claim for the current main dataset or a 24 GiB GPU.

## Dedicated GPU environment and launch

Use a separate Python 3.11 environment with the CUDA build of Torch 2.6.0
appropriate for the machine, then install the pinned profile and this project:

```bash
python -m pip install -r configs/training-gpu.requirements.txt
python -m pip install -e .
```

These explicit API pins are separate from the inference environment; they are
not a claim that real optimization has been validated. The implementation was
checked against the official [TRL 0.15.2 DPO API](https://huggingface.co/docs/trl/v0.15.2/dpo_trainer),
its [tokenization implementation](https://github.com/huggingface/trl/blob/v0.15.2/trl/trainer/dpo_trainer.py),
and [PEFT 0.14.0 LoRA API](https://huggingface.co/docs/peft/v0.14.0/package_reference/lora).
The GPU process refuses incompatible installed versions.

Download/access the exact checkpoint on that machine before running. Loading
is cache-only (`local_files_only: true`) and does not execute remote model code:

```bash
hf download meta-llama/Llama-3.1-8B-Instruct \
  --revision 0e9e39f249a16976918f6564b8830bc894c89659
PYTHONPATH=src python scripts/train_adapter.py \
  --data-dir data/processed/reviewed-preferences \
  --config configs/training-gpu.yaml --variant main \
  --output-dir runs/main-dpo-v1 --run
```

The default profile requires verified 64 GiB total/48 GiB currently available
host RAM before importing training runtimes, then a BF16 CUDA GPU and at least
32 GiB free/total VRAM. The resource floor rises to 48/64/80 GiB for maximum
sequence budgets above 8,192/16,384/32,768 tokens respectively. These are refusal
floors, not guarantees that a particular workload fits. Batch size is fixed at
one preference pair, with gradient accumulation and gradient checkpointing.

The default `max_length: 8192` is an explicit starting budget. Production BT
prompts can exceed it. Before weight loading, the exact pinned tokenizer renders
each system/user/assistant conversation and counts both complete alternatives,
including TRL's appended EOS token. Oversized records fail with their split,
row, and required token count. No record, task stage, or comparison is silently
truncated. Increase the declared budget only with sufficient hardware; changing
the profile does not justify tuning on held-out data. The actual trainer's
processed IDs are also checked against the preflight IDs before optimization.

## Receipts and acceptance

Setup, resource and context refusals create no training output directory.
Once optimization setup starts, the new directory retains
`training_run_manifest.json` with running/completed/failed status and, on
failure, the error and any partial checkpoints. Existing directories are always
refused. Use a fresh output for another attempt.

A completed run saves:

- `adapter/`: PEFT adapter configuration and safetensors weights.
- `tokenizer/`: the tokenizer used for exact formatting and token preflight.
- `training_config.yaml` and `training_data_manifest.json`: exact input snapshots.
- `checkpoints/`: trainer checkpoints/state under the fixed save policy.
- `training_run_manifest.json`: model revision, variant, annotation/split
  provenance, source/config/export hashes, runtime versions, resource admission,
  token counts, metrics, adapter/tokenizer artifact hashes, and unchanged inputs.

`optimizer_acceptance: executed_on_reviewed_data` records successful execution,
not an improvement claim. `adapter_quality` remains `not_evaluated`. Evaluate
the adapter on dev first under the same structured response and evidence
contracts; reserve held-out test evaluation for the later final study. The
chosen-SFT export remains available for future supervised training, while this
entrypoint intentionally exposes DPO only.

The CPU suite uses isolated fake CUDA/model/trainer objects to test successful
adapter publication, exact-token mismatch rejection, optimizer failures,
synthetic-data refusal, memory admission, and clean CLI errors. It never loads
weights or manufactures real reviewed project labels:

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -W error -m pytest tests/test_training.py tests/test_training_data.py
```

## Practical qualification preparation (November 20, 2026)

The historical profile above remains unchanged. The separate
`configs/training-qualification-v1.yaml` and
`configs/training-qualification-v1.requirements.txt` define a new, currently
GPU-unqualified BF16 LoRA/DPO candidate. It keeps the demonstrated Torch
2.14.1+cu130, Transformers 5.23.0, Accelerate 1.15.0 and Hub 2.4.0 runtime, and
adds TRL 1.18.1, PEFT 0.21.3, Datasets 5.2.0 and PyArrow 24.0.0. Official package
constraints and versioned API sources are recorded in
`runs/completion-20261119-r01/training_dependency_metadata_research.json`.
Datasets 4.8.5 is unsuitable for this candidate because its Hub <2 constraint
conflicts with Hub 2.4.0. A final Linux wheel inventory and transitive hash lock
remain required; package metadata alone does not qualify a GPU runtime.

`qualify_training.py` uses genuine reviewed train/dev exports for its CUDA path.
It compares complete conversational tokens against the exact inference prompt,
requires the rendered EOS, refuses a token-boundary prompt change or any
oversized alternative, and inspects every actual trainer-prepared ID and
collator attention/completion mask. TRL's truncation is disabled with
`max_length=None` after the explicit complete-sequence fit audit; preprocessing
runs in one process. No sample may be shortened or silently dropped.

```bash
# CPU input/tokenizer audit; no model weights or CUDA allocation:
PYTHONPATH=src python scripts/qualify_training.py \
  --data-dir "$REVIEWED_EXPORT" --variant main \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --config configs/training-qualification-v1.yaml \
  --output-dir runs/main-training-qualification-v1

# On the Alienware, in a separately installed/pinned training environment:
PYTHONPATH=src python scripts/qualify_training.py \
  --data-dir "$REVIEWED_EXPORT" --variant main \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --config configs/training-qualification-v1.yaml \
  --output-dir runs/main-training-qualification-v1 --run
```

The CUDA probe measures the longest train prompt, chosen completion, rejected
completion and complete alternative shapes; it evaluates every supplied dev
row. It performs actual reference/chosen/rejected forwards, checkpointed
backward, AdamW updates with the declared accumulation and clipping, dev loss,
optimizer save/reload, adapter save/reload, and adapter inference comparison.
It hashes frozen parameters in bounded chunks, requires them to remain
unchanged, rechecks the disabled-adapter reference, and requires finite loss,
gradients and optimizer state plus changed LoRA parameters. The receipt binds
source, configuration, export, full token IDs, chat template, tokenizer lock,
runtime/build, GPU identity, settings and output artifacts. Runtime or data
changes require new qualification; no resume or resource-floor override exists.
This bounded probe does not run the declared training experiment or complete
adapter quality evaluation.

The `--tiny-cpu` command instead constructs a random tiny Llama and synthetic
conversations locally, without loading project weights or claiming human
review. It exercises the same real DPO/PEFT operations using a separate CPU
runtime. Its receipt always records `synthetic_api_smoke_only` and
`qualified_for_project_training=false`; the genuine training admission verifier
rejects it. It cannot consume project-data flags. This API smoke has executed
successfully; genuine reviewed-data CUDA qualification remains pending.

The retained CPU API evidence is
`runs/completion-20261119-r01/training-qualification-v1`: its immutable 215-file
source snapshot SHA-256 is
`26cff0312a6f1e7e9321d3a3935b6a61a7ee35f9f7ec1ad3b14cf027fe7c8cb4`.
The isolated Python 3.13.3 CPU environment passed 40 training/qualification tests
(including a corrupt optimizer checkpoint refusal), and `pip check`. The fresh
tiny smoke completed two real optimizer updates with 128 trainable LoRA
parameters and 3,056 unchanged frozen parameters. It audited all four synthetic
train/dev alternatives, retained finite gradients/dev loss, reloaded optimizer
state, and matched saved/reloaded adapter logits at absolute 1e-6 tolerance.
The process took 3.28 s and peaked at 451,018,752 resident bytes. These are CPU API
measurements on a random tiny model, not 8B model fit, real human review, or
Alienware optimizer qualification.

## NF4 candidate and reviewed response encoding

`configs/training-qualification-qlora-v1.yaml` is an **unqualified candidate** for the Alienware. It uses the exact completion-only, sequential DPO loss engine in `models/qlora_dpo.py`, with precomputed adapter-disabled references, zero LoRA dropout, fused SDPA only, and no CPU offload. A successful synthetic length probe cannot admit project training. The same reviewed export, config, source and CUDA runtime must pass `qualify_training.py --run` before the QLoRA launcher accepts its receipt.

For this protocol, format genuinely reviewed preferences with both `--prompt-serialization telemetry_columnar_v1` and `--response-serialization observed_json_v2`. The latter records decoder-compatible JSON field order and validates the complete response against the exact observed citations and wire limits. The default `canonical_json_v1` response encoding remains available for historical/other consumers; existing exports and annotation hashes are never rewritten.

The QLoRA launch accepts `--qualification`, `--llm-config configs/llm-production-v4-nf4.yaml`, and `--tokenizer-dir`. Its returned package contains the training and data receipts, recorded qualification, reference cache, safe adapter weights, tokenizer artifacts, and `adapter_spec.json`. The compatibility contract binds input serialization, output protocol, tokenizer, templates, base revision, precision and NF4 settings. Compare it only against its matched adapter-disabled NF4 control when measuring adapter gain.

`qualify_training.py --tiny-qlora-cpu` exercises the real loss, reference, backward, optimizer and save/reload engine on random tiny **unquantized** CPU weights. Its receipt remains synthetic and cannot certify NF4, CUDA memory, genuine annotations or model quality.
