# Verified local adapter inference

`models/adapters.py` defines a new strict contract. Historical synthetic
formatter manifests and old training receipts do not satisfy it. No genuine
project adapter is supplied by this implementation or by the tiny CPU probe.

`verify_adapter(spec_path, expected=AdapterCompatibility(...))` uses file hashes,
JSON and safetensors header/value reads without importing Torch or PEFT. All
package paths are relative, regular, unaliased files; symlinks, traversal, pickle
weights, unexpected adapter-directory files, empty weights, nonfinite values,
invalid offsets and mismatched tensor shapes are refused. Plain causal-LM LoRA
is supported: explicit target modules, positive rank, matching A/B matrices,
no saved base modules, DoRA, rank patterns or alternate tensor layouts.

The required compatibility fields are:

- `base_model_id`, immutable 40-character `base_revision`, `trained_variant`.
- `prompt_serialization`, `output_protocol`, `response_policy`.
- `tokenizer_id`, `tokenizer_revision`, `tokenizer_inventory_sha256`.
- `chat_template_sha256`, `prompt_template_sha256`, `dtype`, `quantization`.

Tokenizer identity must equal the base identity. Quantization currently supports
`none`; incompatible quantized inference is refused. Tokenizer inventory means
SHA-256 of canonical sorted JSON of `configs/tokenizer-llama31.json`'s `files`
mapping. Chat template hash covers actual tokenizer chat-template UTF-8 bytes;
prompt template hash is `Prompt.template_sha256`.

`AdapterSpec` extends these fields with required `schema_version=1`, `adapter_id`,
exact `peft_version`, `adapter_dir`, relative `training_run_manifest` and
`training_data_manifest` filenames, `files` mapping each package file to its
SHA-256/positive byte size, and `tensor_specs` mapping every tensor name to its
relative safetensors file, two-dimensional shape and F16/BF16/F32 dtype. The spec
itself is separately hashed. Its receipt cannot hash itself: the receipt's
artifact inventory must equal the spec inventory minus the receipt file.

The training receipt must explicitly declare `adapter_contract_version=1`,
`status=completed`, `training_acceptance=reviewed_annotations_supplied`,
`optimizer_acceptance=executed_on_reviewed_data`, positive integer
`optimizer_steps`, and true `inputs_unchanged`, `parameter_update_verified` and
`save_reload_verified`. It must contain exact `adapter_compatibility`,
`training_data_manifest_sha256`, `artifacts`, `rows` and `selected_records`.
Each selected record retains task/pair/group/split/variant, exact
`prompt_sha256`/`chosen_sha256`/`rejected_sha256` and complete
`preference_provenance`. Both train and dev must be nonempty, test rows and
foreign variants are forbidden, identities/annotations are unique, and condition
groups cannot cross splits. Human provenance retains real reviewer/time/hash
bindings; incomplete/disputed review packets and synthetic modes are refused.
These checks preserve assertions and bytes, not independent proof of human
identity or experiment quality.

`HFBackend(config, adapter_spec=path, adapter_enabled=True|False)` checks
variant/template and input/output/precision compatibility before weights. It
checks actual cached tokenizer files against the byte-pinned lock, chat template,
complete adapter provenance and the installed PEFT pin before loading base
weights. `load_verified_adapter(base_model, verified)` rechecks the package and
loaded base model identity/precision/target matrix dimensions, then invokes
local-only PEFT loading with `is_trainable=False` and adapter autocasting disabled.
All parameters are frozen for inference. Load failures propagate; the caller
never receives an unadapted fallback.

Enabled and disabled conditions load the same verified PEFT model and use the
same tokenizer, precision, quantization and generation settings.
`adapter_inference_context(model, enabled=False)` uses PEFT's restoring
`disable_adapter()` context. Provenance identifies the condition, spec and
training hashes, and leaves adapter quality unevaluated. The experiment owner
must also match task inputs, decoding limits, runtime and seed between conditions.

The separate random-weight CPU probe is reproducible without model downloads:

```bash
PYTHONPATH=/private/tmp/telemetry-adapter-peft-0213:src \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python scripts/probe_adapter_cpu.py --output "$FRESH_REPORT"
```

Its isolated `/private/tmp` package installation does not change inference
dependencies. The recorded 2026-11-20 probe used Torch 2.14.1, Transformers
5.23.0, PEFT 0.21.3 and safetensors 0.8.0. One genuine CPU optimizer step changed
two tiny LoRA parameters; adapter-enabled logits reloaded exactly, and disabled
logits matched the original base exactly. The receipt is explicitly
`synthetic_runtime_probe_only`, with no reviewed preferences or GPU qualification.
It does not produce a genuine-trained AdapterSpec.

Implementation references: [PEFT model loading and disable context](https://huggingface.co/docs/peft/package_reference/peft_model),
[PEFT 0.21.3 release](https://github.com/huggingface/peft/releases/tag/v0.21.3),
and [safetensors format](https://github.com/huggingface/safetensors#format).

The prospective `bnb_nf4_bf16_v1` condition requires actual NF4 double quantization with BF16 compute, a pinned bitsandbytes version, CUDA-only placement, and original linear-layer dimensions when validating packed 4-bit weights. Both adapter conditions load the same verified package and quantized base. This implementation has CPU contract coverage; target GPU execution and adapter quality remain unverified.
