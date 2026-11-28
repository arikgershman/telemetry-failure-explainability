"""Actual DPO/LoRA qualification, separate from synthetic CPU API acceptance.

No changed resource floors admit this profile. A genuine receipt requires real
reviewed exports, exact complete tokens/masks, and all measured CUDA operations.
The tiny CPU entry point can only produce a synthetic API smoke receipt.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import gc
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import time

from telemetry_reasoning.models.qlora_dpo import (
    QLORA_PINS, QLORA_PROFILE, cast_trainable_lora_dtype,
    decoupled_dpo_backward_step, evaluate_dpo_split, precompute_reference_logps,
)
from telemetry_reasoning.models.device_placement import model_placement_snapshot, validate_single_cuda_placement
from telemetry_reasoning.models.training import (
    TrainingConfig, _canonical, _hash, check_training, load_training_config,
)

PROFILE = 'cuda_bf16_dpo_20261120'
PINS = {'torch': '2.14.1+cu130', 'transformers': '5.23.0', 'trl': '1.18.1',
        'peft': '0.21.3', 'accelerate': '1.15.0', 'datasets': '5.2.0',
        'pyarrow': '24.0.0', 'huggingface-hub': '2.4.0', 'tokenizers': '0.23.3',
        'safetensors': '0.8.0'}
PROFILES = {PROFILE: PINS, QLORA_PROFILE: QLORA_PINS}
ALLOCATOR_ENVIRONMENT_KEYS = ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF',
                              'PYTORCH_NO_CUDA_MEMORY_CACHING')


def _allocator_snapshot(torch=None):
    result = {'environment': {name: os.environ.get(name) for name in ALLOCATOR_ENVIRONMENT_KEYS}}
    if torch is not None:
        result['backend'] = torch.cuda.memory.get_allocator_backend()
    return result


def _validate_allocator_policy(policy, actual):
    if (not isinstance(policy, dict) or policy.get('schema_version') != 1
            or policy.get('environment') != {'PYTORCH_ALLOC_CONF': 'expandable_segments:True',
                'PYTORCH_CUDA_ALLOC_CONF': None, 'PYTORCH_NO_CUDA_MEMORY_CACHING': None}
            or policy.get('backend') != 'native'):
        raise ValueError('unsupported capacity allocator policy')
    if actual.get('environment') != policy['environment'] or actual.get('backend') != policy['backend']:
        raise ValueError('capacity allocator environment/backend differs from the declared retry policy')


def _digest(value):
    return _hash(_canonical(value).encode())


def _write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def audit_complete_sequences(rows, tokenizer, maximum):
    """Require exact inference-context prefix and one already rendered EOS.

    Full conversations are tokenized before splitting; never append a second EOS
    or shorten a prompt at a token-boundary merge. Nothing is silently filtered.
    """
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        raise ValueError('a byte-pinned chat template and EOS are required')
    sequences, report = {}, []
    for split, records in rows.items():
        sequences[split] = []
        for index, record in enumerate(records):
            prompt = tokenizer.apply_chat_template(record['prompt'], tokenize=False, add_generation_prompt=True)
            prompt_ids = list(tokenizer(prompt, add_special_tokens=False)['input_ids'])
            if not prompt_ids:
                raise ValueError('empty inference prompt')
            sequence = {'prompt_ids': prompt_ids}
            for alternative in ('chosen', 'rejected'):
                complete = tokenizer.apply_chat_template(record['prompt'] + record[alternative], tokenize=False,
                                                          add_generation_prompt=False)
                full_ids = list(tokenizer(complete, add_special_tokens=False)['input_ids'])
                if not complete.startswith(prompt) or full_ids[:len(prompt_ids)] != prompt_ids:
                    raise ValueError(f'{split}/{index}/{alternative}: complete tokens alter the inference prompt boundary')
                completion = full_ids[len(prompt_ids):]
                if not completion or completion[-1] != tokenizer.eos_token_id:
                    raise ValueError(f'{split}/{index}/{alternative}: complete assistant turn must include rendered EOS')
                if len(full_ids) > maximum:
                    raise ValueError(f'{split}/{index}/{alternative} needs {len(full_ids)} tokens above {maximum}; no truncation allowed')
                sequence[f'{alternative}_ids'] = completion
            if sequence['chosen_ids'] == sequence['rejected_ids']:
                raise ValueError('chosen and rejected alternatives tokenize identically')
            sequences[split].append(sequence)
            report.append({'split': split, 'row': index, 'prompt_tokens': len(prompt_ids),
                           'chosen_tokens': len(sequence['chosen_ids']), 'rejected_tokens': len(sequence['rejected_ids']),
                           'chosen_total_tokens': len(prompt_ids) + len(sequence['chosen_ids']),
                           'rejected_total_tokens': len(prompt_ids) + len(sequence['rejected_ids']),
                           'sequence_sha256': _digest(sequence)})
    return sequences, report


def audit_processed_sequences(sequences, datasets, collator):
    """Inspect actual SDK IDs, padding, and DPO loss masks for every row."""
    checked = []
    for split, expected in sequences.items():
        actual = datasets[split]
        if len(actual) != len(expected):
            raise ValueError('trainer changed row coverage')
        for index, (record, sequence) in enumerate(zip(actual, expected, strict=True)):
            if any(record.get(name) != values for name, values in sequence.items()):
                raise ValueError('trainer changed complete sequence IDs')
            batch = collator([record])
            values = {name: batch[name].tolist() for name in ('input_ids', 'attention_mask', 'completion_mask')}
            for item, alternative in enumerate(('chosen', 'rejected')):
                complete = sequence['prompt_ids'] + sequence[f'{alternative}_ids']
                width = len(values['input_ids'][item])
                mask = [0] * len(sequence['prompt_ids']) + [1] * len(sequence[f'{alternative}_ids'])
                attention = [1] * len(complete) + [0] * (width - len(complete))
                if (values['input_ids'][item][:len(complete)] != complete or width < len(complete)
                        or values['attention_mask'][item] != attention
                        or values['completion_mask'][item] != mask + [0] * (width - len(mask))):
                    raise ValueError('collator changed complete IDs, padding, or completion loss masks')
            checked.append({'split': split, 'row': index, 'sequence_sha256': _digest(sequence),
                            'collated_sha256': _digest(values)})
    return checked


def _runtime(*, profile=PROFILE, tiny=False):
    if profile not in PROFILES:
        raise ValueError(f'unsupported qualification profile: {profile}')
    pins = PROFILES[profile]
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    versions = {name: metadata.version(name) for name in pins}
    for name, expected in pins.items():
        actual = versions[name]
        if actual != (expected.split('+')[0] if tiny and name == 'torch' else expected):
            raise ValueError(f'qualification requires {name}=={expected}, found {actual}')
    import torch
    if not tiny and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError('genuine qualification requires CUDA/BF16; CPU/MPS cannot qualify it')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('one qualification worker only')
    quantization = 'bnb_nf4_bf16_v1' if profile == QLORA_PROFILE else 'none'
    runtime = {'python': platform.python_version(), 'platform': platform.platform(),
               'executable': sys.executable, 'prefix': sys.prefix, 'package_versions': versions,
               'device': 'cpu' if tiny else 'cuda', 'dtype': 'float32' if tiny else 'bfloat16',
               'quantization': quantization, 'cuda_build': torch.version.cuda,
               'package_locations': {name: str(metadata.distribution(name).locate_file('')) for name in pins}}
    runtime['installed_distributions'] = {dist.metadata['Name']: dist.version for dist in metadata.distributions()
                                          if dist.metadata.get('Name')}
    sdk_files = [('trl', 'trl/trainer/dpo_config.py'), ('trl', 'trl/trainer/dpo_trainer.py'),
                 ('peft', 'peft/peft_model.py'), ('peft', 'peft/tuners/lora/config.py')]
    if profile == QLORA_PROFILE and not tiny:
        sdk_files.append(('bitsandbytes', 'bitsandbytes/__init__.py'))
    runtime['sdk_implementation_sha256'] = {
        str(path.resolve()): _hash(path.read_bytes()) for path in (
            Path(metadata.distribution(package).locate_file(name)) for package, name in sdk_files)}
    if profile == QLORA_PROFILE:
        engine = Path(__file__).with_name('qlora_dpo.py').resolve()
        runtime['sdk_implementation_sha256'][str(engine)] = _hash(engine.read_bytes())
    if not tiny:
        if profile == QLORA_PROFILE:
            torch.backends.cuda.enable_math_sdp(False)
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_cudnn_sdp(True)
            runtime['attention_policy'] = 'sdpa_fused_only_no_math_fallback_v1'
        device = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        runtime.update(cuda_device=device, cuda_name=torch.cuda.get_device_name(device),
                       cuda_capability=list(torch.cuda.get_device_capability(device)),
                       cuda_total_bytes=total, cuda_free_bytes_before=free)
        runtime['allocator'] = _allocator_snapshot(torch)
    return torch, runtime


def _parameter_hashes(model, torch, *, trainable):
    result = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad is not trainable:
            continue
        digest = hashlib.sha256()
        values = parameter.detach().reshape(-1)
        # Bound host memory while checking even an 8B frozen base byte for byte.
        chunk = max(1, 4 * 1024 * 1024 // parameter.element_size())
        for start in range(0, values.numel(), chunk):
            digest.update(values[start:start + chunk].contiguous().view(torch.uint8).cpu().numpy().tobytes())
        result[name] = digest.hexdigest()
    return result


def _probe_shapes(sequences):
    chosen = set()
    records = sequences['train']
    for key in ('prompt_ids', 'chosen_ids', 'rejected_ids'):
        chosen.add(max(range(len(records)), key=lambda i: len(records[i][key])))
    chosen.add(max(range(len(records)), key=lambda i: len(records[i]['prompt_ids']) + max(
        len(records[i]['chosen_ids']), len(records[i]['rejected_ids']))))
    return sorted(chosen)


def _run_operations(model_factory, tokenizer, sequences, rows, config, output, torch, runtime):
    import inspect
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from trl import DPOConfig, DPOTrainer
    from transformers import set_seed
    set_seed(config.seed)
    runtime['sdk_implementation_sha256'] = {
        str(path.resolve()): _hash(path.read_bytes()) for path in {
            Path(inspect.getfile(DPOConfig)), Path(inspect.getfile(DPOTrainer)),
            Path(inspect.getfile(PeftModel)), Path(inspect.getfile(LoraConfig)),
        }}
    device = runtime['device']
    dtype = torch.float32 if device == 'cpu' else torch.bfloat16
    durations = {}
    @contextmanager
    def measured(name):
        if device == 'cuda':
            torch.cuda.synchronize()
        tick = time.monotonic()
        yield
        if device == 'cuda':
            torch.cuda.synchronize()
        durations[name] = durations.get(name, 0.) + time.monotonic() - tick
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with measured('model_and_trainer_setup'):
        model = model_factory()
        model.config.use_cache = False
        lora = LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.,
                         target_modules=list(config.target_modules), bias='none', task_type='CAUSAL_LM',
                         revision=config.revision)
        arguments = DPOConfig(output_dir=str(output / 'trainer'), beta=config.beta, loss_type=['sigmoid'],
                              max_length=None, per_device_train_batch_size=1, per_device_eval_batch_size=1,
                              gradient_accumulation_steps=config.gradient_accumulation_steps,
                              activation_checkpointing=True, activation_checkpointing_kwargs={'use_reentrant': False},
                              bf16=device == 'cuda', fp16=False, use_cpu=device == 'cpu', optim='adamw_torch',
                              learning_rate=config.learning_rate, max_steps=1, report_to=[], push_to_hub=False,
                              save_strategy='no', eval_strategy='no', dataloader_num_workers=0,
                              dataset_num_proc=None, remove_unused_columns=True, seed=config.seed)
        trainer = DPOTrainer(model=model, ref_model=None, peft_config=lora, args=arguments,
                             processing_class=tokenizer, train_dataset=Dataset.from_list(rows['train']),
                             eval_dataset=Dataset.from_list(rows['dev']))
        model = trainer.model
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={'use_reentrant': False})
        if not model.is_activation_checkpointing:
            raise ValueError('declared activation checkpointing was not enabled')
        effective_arguments = {name: getattr(trainer.args, name) for name in (
            'max_length', 'per_device_train_batch_size', 'per_device_eval_batch_size',
            'gradient_accumulation_steps', 'activation_checkpointing', 'activation_checkpointing_kwargs',
            'bf16', 'fp16', 'optim', 'learning_rate', 'max_grad_norm', 'adam_beta1', 'adam_beta2',
            'adam_epsilon', 'weight_decay', 'beta', 'loss_type', 'precompute_ref_log_probs',
            'dataset_num_proc', 'padding_free')}
        effective_arguments['optim'] = str(effective_arguments['optim'])
    collated = audit_processed_sequences(sequences, {'train': trainer.train_dataset, 'dev': trainer.eval_dataset},
                                          trainer.data_collator)
    if trainer.ref_model is not None:
        raise ValueError('fresh LoRA reference must use the frozen base with adapters disabled')
    frozen_before = _parameter_hashes(model, torch, trainable=False)
    adapters_before = _parameter_hashes(model, torch, trainable=True)
    if not frozen_before or not adapters_before or any('lora_' not in name for name in adapters_before):
        raise ValueError('expected frozen base and only trainable LoRA parameters')
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer_settings = dict(lr=config.learning_rate, betas=(trainer.args.adam_beta1, trainer.args.adam_beta2),
                              eps=trainer.args.adam_epsilon, weight_decay=trainer.args.weight_decay)
    maximum_gradient_norm = trainer.args.max_grad_norm
    parameter_counts = {'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad),
                        'frozen': sum(p.numel() for p in model.parameters() if not p.requires_grad)}
    optimizer = torch.optim.AdamW(parameters, **optimizer_settings)
    losses, references, gradients = [], [], []
    shapes = _probe_shapes(sequences)
    for index in shapes:
        batch = {k: v.to(device) for k, v in trainer.data_collator([trainer.train_dataset[index]]).items()}
        model.eval()
        with measured('reference_forward'):
            before = [v.detach().float().cpu() for v in trainer.compute_ref_log_probs(model, batch)]
        if any(not torch.isfinite(v).all() for v in before):
            raise ValueError('nonfinite reference log probabilities')
        optimizer.zero_grad(set_to_none=True)
        model.train()
        for _microstep in range(config.gradient_accumulation_steps):
            with trainer.compute_loss_context_manager(), trainer.accelerator.autocast(), measured('chosen_rejected_forward'):
                loss = trainer.compute_loss(model, dict(batch)) / config.gradient_accumulation_steps
            if not torch.isfinite(loss):
                raise ValueError('nonfinite DPO loss')
            with measured('backward'):
                loss.backward()
            losses.append(float(loss.detach().cpu()) * config.gradient_accumulation_steps)
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise ValueError('missing/nonfinite gradients')
        norm = sum(float(g.detach().float().norm().cpu()) ** 2 for g in grads) ** .5
        if norm == 0:
            raise ValueError('zero optimizer gradient')
        gradients.append(norm)
        if trainer.args.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(parameters, trainer.args.max_grad_norm, error_if_nonfinite=True)
        with measured('optimizer_step'):
            optimizer.step()
        model.eval()
        with measured('reference_recheck'):
            after = [v.detach().float().cpu() for v in trainer.compute_ref_log_probs(model, batch)]
        tolerance = 1e-5 if device == 'cpu' else .02
        if any(not torch.allclose(a, b, atol=tolerance, rtol=0) for a, b in zip(before, after)):
            raise ValueError('frozen reference changed after optimizer step')
        references.append({'row': index, 'before': [v.tolist() for v in before],
                           'after': [v.tolist() for v in after], 'atol': tolerance})
    if frozen_before != _parameter_hashes(model, torch, trainable=False):
        raise ValueError('optimizer changed the frozen base')
    adapters_after = _parameter_hashes(model, torch, trainable=True)
    changed = [name for name in adapters_before if adapters_before[name] != adapters_after[name]]
    if not changed or not optimizer.state:
        raise ValueError('optimizer made no trainable parameter update or state')
    if any(not torch.isfinite(v).all() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v)):
        raise ValueError('nonfinite optimizer state')
    with measured('dev_evaluation'):
        metrics = trainer.evaluate()
    if 'eval_loss' not in metrics or not math.isfinite(metrics['eval_loss']):
        raise ValueError('missing/nonfinite dev loss')
    prompt = torch.tensor([sequences['dev'][0]['prompt_ids']], device=device)
    model.eval()
    with torch.no_grad(), measured('adapter_inference_before_save'):
        expected_logits = model(input_ids=prompt, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
    with measured('save'):
        model.save_pretrained(output / 'adapter', safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(output / 'tokenizer')
        torch.save(optimizer.state_dict(), output / 'optimizer.pt')
    saved_adapter_cfg = json.loads((output / 'adapter/adapter_config.json').read_text(encoding='utf-8'))
    if (saved_adapter_cfg.get('peft_type') != 'LORA'
            or saved_adapter_cfg.get('task_type') != 'CAUSAL_LM'
            or saved_adapter_cfg.get('revision') != config.revision
            or saved_adapter_cfg.get('inference_mode') is not True
            or (device == 'cuda' and saved_adapter_cfg.get('base_model_name_or_path') != config.model_id)):
        raise ValueError('qualification saved adapter_config.json does not bind the exact pinned base revision')
    optimizer_state = torch.load(output / 'optimizer.pt', map_location='cpu', weights_only=True)
    if not optimizer_state.get('state') or len(optimizer_state['state']) != len(optimizer.state):
        raise ValueError('saved optimizer state did not reload')
    del trainer, model, optimizer, parameters, grads, batch, loss, prompt, optimizer_state
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    with measured('reload'):
        restored = PeftModel.from_pretrained(model_factory(), output / 'adapter', is_trainable=False,
                                             local_files_only=True)
        restored.eval()
    prompt = torch.tensor([sequences['dev'][0]['prompt_ids']], device=device)
    with torch.no_grad(), measured('adapter_inference_after_reload'):
        actual_logits = restored(input_ids=prompt, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
    tolerance = 1e-6 if device == 'cpu' else .02
    if not torch.isfinite(actual_logits).all() or not torch.allclose(expected_logits, actual_logits, atol=tolerance, rtol=0):
        raise ValueError('saved/reloaded adapter inference differs')
    # is_trainable=False makes adapter weights frozen too; compare exact named tensors.
    restored_values = dict(restored.named_parameters())
    if any(name not in restored_values for name in adapters_after):
        raise ValueError('reloaded adapter parameter names changed')
    for name, expected in adapters_after.items():
        values = restored_values[name].detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()
        if hashlib.sha256(values).hexdigest() != expected:
            raise ValueError('reloaded adapter parameter bytes changed')
    result = {'operation_seconds': durations, 'optimizer_steps': len(shapes), 'probe_train_rows': shapes,
              'optimizer_settings': optimizer_settings, 'maximum_gradient_norm': maximum_gradient_norm,
              'parameter_counts': parameter_counts,
              'effective_trainer_arguments': effective_arguments,
              'activation_checkpointing_enabled_for_backward': True,
              'all_train_dev_rows_token_and_mask_audited': len(collated), 'collator_audit': collated,
              'losses': losses, 'gradient_norms': gradients, 'changed_trainable_parameters': changed,
              'frozen_base_unchanged': True, 'frozen_reference_checks': references,
              'optimizer_state_reloaded': True, 'dev_metrics': metrics,
              'adapter_save_reload_inference_matched': True, 'reload_atol': tolerance,
              'maximum_resident_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)}
    if device == 'cuda':
        statistics = torch.cuda.memory_stats()
        result.update(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                      cuda_allocator_retries=statistics.get('num_alloc_retries'), cuda_ooms=statistics.get('num_ooms'),
                      cuda_free_bytes_after=torch.cuda.mem_get_info()[0])
    return result


def _qlora_collator_audit(sequences):
    checked = []
    for split, expected in sequences.items():
        for index, sequence in enumerate(expected):
            if not sequence.get('prompt_ids'):
                raise ValueError(f'{split}/{index}: missing prompt_ids')
            for alt in ('chosen_ids', 'rejected_ids'):
                comp = sequence.get(alt)
                if not comp:
                    raise ValueError(f'{split}/{index}: missing {alt}')
            checked.append({'split': split, 'row': index, 'sequence_sha256': _digest(sequence)})
    return checked


def _run_qlora_operations(model_factory, tokenizer, sequences, rows, config, output, torch, runtime):
    import inspect
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import set_seed
    from telemetry_reasoning.models import qlora_dpo
    set_seed(config.seed)
    runtime['sdk_implementation_sha256'] = {
        **runtime.get('sdk_implementation_sha256', {}),
        str(Path(qlora_dpo.__file__).resolve()): _hash(Path(qlora_dpo.__file__).read_bytes()),
        str(Path(inspect.getfile(PeftModel)).resolve()): _hash(Path(inspect.getfile(PeftModel)).read_bytes()),
        str(Path(inspect.getfile(LoraConfig)).resolve()): _hash(Path(inspect.getfile(LoraConfig)).read_bytes()),
    }
    device = runtime['device']
    target_dtype = torch.float32 if device == 'cpu' else torch.bfloat16
    autocast_ctx = (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16)) if device == 'cuda' else nullcontext
    durations = {}

    @contextmanager
    def measured(name):
        if device == 'cuda':
            torch.cuda.synchronize()
        tick = time.monotonic()
        yield
        if device == 'cuda':
            torch.cuda.synchronize()
        durations[name] = durations.get(name, 0.) + time.monotonic() - tick

    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with measured('model_and_trainer_setup'):
        base_model = model_factory()
        if device == 'cuda':
            if getattr(base_model, 'is_loaded_in_4bit', False) is not True:
                raise ValueError('QLoRA qualification requires 4-bit quantized base weights')
            validate_single_cuda_placement(base_model, runtime['cuda_device'], context='QLoRA qualification')
        base_model.config.use_cache = False
        lora = LoraConfig(r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.,
                          target_modules=list(config.target_modules), bias='none', task_type='CAUSAL_LM',
                          revision=config.revision)
        model = get_peft_model(base_model, lora)
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if not (getattr(model, 'is_gradient_checkpointing', False) or getattr(model, 'is_activation_checkpointing', False)):
            raise ValueError('declared gradient checkpointing was not enabled')
        cast_trainable_lora_dtype(model, target_dtype)
    collated = _qlora_collator_audit(sequences)
    frozen_before = _parameter_hashes(model, torch, trainable=False)
    adapters_before = _parameter_hashes(model, torch, trainable=True)
    if not frozen_before or not adapters_before or any('lora_' not in name for name in adapters_before):
        raise ValueError('expected frozen base and only trainable LoRA parameters')
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer_settings = dict(lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    maximum_gradient_norm = 1.0
    parameter_counts = {'trainable': sum(p.numel() for p in parameters),
                        'frozen': sum(p.numel() for p in model.parameters() if not p.requires_grad)}
    optimizer = torch.optim.AdamW(parameters, **optimizer_settings)
    logp_kwargs = {
        'length_normalize': config.length_normalize_dpo,
        'prefix_tokens': config.prefix_tokens,
        'prefix_weight_multiplier': config.prefix_weight_multiplier,
    }
    shapes = _probe_shapes(sequences)
    with measured('reference_forward'):
        ref_train = precompute_reference_logps(model, [sequences['train'][i] for i in shapes],
                                               device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
                                               **logp_kwargs)
        ref_dev = precompute_reference_logps(model, sequences['dev'],
                                             device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
                                             **logp_kwargs)
    _write(output / 'ref_log_probs.json', {
        'schema_version': 1, 'reference_policy': 'frozen_base_with_adapter_disabled',
        'model_id': config.model_id, 'base_revision': config.revision,
        'dtype': runtime['dtype'], 'quantization': runtime['quantization'],
        'length_normalize_dpo': config.length_normalize_dpo,
        'prefix_tokens': config.prefix_tokens,
        'prefix_weight_multiplier': config.prefix_weight_multiplier,
        'tokenization_sha256': _digest(sequences),
        'chat_template_sha256': _hash(tokenizer.chat_template.encode()),
        'train_row_indices': shapes, 'train': ref_train, 'dev': ref_dev,
    })
    reference_peak = ({'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()} if device == 'cuda' else {})
    losses, references, gradients, shape_peaks = [], [], [], []
    for index, (ref_c, ref_r) in zip(shapes, ref_train, strict=True):
        seq = sequences['train'][index]
        if device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        model.train()
        with measured('chosen_rejected_forward_backward'):
            step_stats = decoupled_dpo_backward_step(
                model, seq, ref_chosen_logp=ref_c, ref_rejected_logp=ref_r,
                beta=config.beta, accum_divisor=config.gradient_accumulation_steps,
                device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
                sft_loss_weight=config.sft_loss_weight, **logp_kwargs,
            )
        losses.append(step_stats['loss'])
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise ValueError('missing/nonfinite gradients')
        norm = sum(float(g.detach().float().norm().cpu()) ** 2 for g in grads) ** .5
        if norm == 0:
            raise ValueError('zero optimizer gradient')
        gradients.append(norm)
        torch.nn.utils.clip_grad_norm_(parameters, maximum_gradient_norm, error_if_nonfinite=True)
        with measured('optimizer_step'):
            optimizer.step()
        if device == 'cuda':
            shape_peaks.append({
                'row': index,
                'prompt_tokens': len(seq['prompt_ids']),
                'chosen_tokens': len(seq['chosen_ids']),
                'rejected_tokens': len(seq['rejected_ids']),
                'max_seq_tokens': len(seq['prompt_ids']) + max(len(seq['chosen_ids']), len(seq['rejected_ids'])),
                'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            })
        with measured('reference_recheck'):
            after_c, after_r = precompute_reference_logps(
                model, [seq], device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
                **logp_kwargs)[0]
        tolerance = 1e-5 if device == 'cpu' else .02
        if abs(after_c - ref_c) > tolerance or abs(after_r - ref_r) > tolerance:
            raise ValueError('frozen reference changed after optimizer step')
        references.append({'row': index, 'before': [ref_c, ref_r], 'after': [after_c, after_r], 'atol': tolerance})
    if frozen_before != _parameter_hashes(model, torch, trainable=False):
        raise ValueError('optimizer changed the frozen base')
    adapters_after = _parameter_hashes(model, torch, trainable=True)
    changed = [name for name in adapters_before if adapters_before[name] != adapters_after[name]]
    if not changed or not optimizer.state:
        raise ValueError('optimizer made no trainable parameter update or state')
    if any(not torch.isfinite(v).all() for state in optimizer.state.values() for v in state.values() if torch.is_tensor(v)):
        raise ValueError('nonfinite optimizer state')
    with measured('dev_evaluation'):
        metrics = evaluate_dpo_split(model, sequences['dev'], ref_dev, beta=config.beta,
                                     device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
                                     sft_loss_weight=config.sft_loss_weight, **logp_kwargs)
    if 'eval_loss' not in metrics or not math.isfinite(metrics['eval_loss']):
        raise ValueError('missing/nonfinite dev loss')
    prompt = torch.tensor([sequences['dev'][0]['prompt_ids']], device=device)
    model.eval()
    with torch.no_grad(), measured('adapter_inference_before_save'):
        with autocast_ctx():
            expected_logits = model(input_ids=prompt, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
    with measured('save'):
        model.save_pretrained(output / 'adapter', safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(output / 'tokenizer')
        torch.save(optimizer.state_dict(), output / 'optimizer.pt')
    saved_adapter_cfg = json.loads((output / 'adapter/adapter_config.json').read_text(encoding='utf-8'))
    if (saved_adapter_cfg.get('peft_type') != 'LORA'
            or saved_adapter_cfg.get('task_type') != 'CAUSAL_LM'
            or saved_adapter_cfg.get('revision') != config.revision
            or saved_adapter_cfg.get('inference_mode') is not True
            or (device == 'cuda' and saved_adapter_cfg.get('base_model_name_or_path') != config.model_id)):
        raise ValueError('qualification saved adapter_config.json does not bind the exact pinned base revision')
    optimizer_state = torch.load(output / 'optimizer.pt', map_location='cpu', weights_only=True)
    if not optimizer_state.get('state') or len(optimizer_state['state']) != len(optimizer.state):
        raise ValueError('saved optimizer state did not reload')
    del model, base_model, optimizer, parameters, grads, prompt, optimizer_state
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()
    with measured('reload'):
        restored = PeftModel.from_pretrained(model_factory(), output / 'adapter', is_trainable=False,
                                             local_files_only=True, autocast_adapter_dtype=False, low_cpu_mem_usage=False)
        restored.eval()
    prompt = torch.tensor([sequences['dev'][0]['prompt_ids']], device=device)
    with torch.no_grad(), measured('adapter_inference_after_reload'):
        with autocast_ctx():
            actual_logits = restored(input_ids=prompt, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
    tolerance = 1e-6 if device == 'cpu' else .02
    if not torch.isfinite(actual_logits).all() or not torch.allclose(expected_logits, actual_logits, atol=tolerance, rtol=0):
        raise ValueError('saved/reloaded adapter inference differs')
    restored_values = dict(restored.named_parameters())
    if any(name not in restored_values for name in adapters_after):
        raise ValueError('reloaded adapter parameter names changed')
    for name, expected in adapters_after.items():
        values = restored_values[name].detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()
        if hashlib.sha256(values).hexdigest() != expected:
            raise ValueError('reloaded adapter parameter bytes changed')
    result = {'operation_seconds': durations, 'optimizer_steps': len(shapes), 'probe_train_rows': shapes,
              'optimizer_settings': optimizer_settings, 'maximum_gradient_norm': maximum_gradient_norm,
              'parameter_counts': parameter_counts,
              'effective_trainer_arguments': {'engine': 'completion_only_decoupled_qlora_dpo_v1',
                                              'completion_only_lm_head': True, 'ref_logps_precomputed': True,
                                              'quantization': config.quantization, 'beta': config.beta,
                                              'gradient_accumulation_steps': config.gradient_accumulation_steps,
                                              'sft_loss_weight': config.sft_loss_weight,
                                              'length_normalize_dpo': config.length_normalize_dpo,
                                              'prefix_tokens': config.prefix_tokens,
                                              'prefix_weight_multiplier': config.prefix_weight_multiplier,
                                              'lr_schedule': config.lr_schedule,
                                              'warmup_steps': config.warmup_steps},
              'activation_checkpointing_enabled_for_backward': True,
              'all_train_dev_rows_token_and_mask_audited': len(collated), 'collator_audit': collated,
              'losses': losses, 'gradient_norms': gradients, 'changed_trainable_parameters': changed,
              'frozen_base_unchanged': True, 'frozen_reference_checks': references,
              'shape_memory_peaks': shape_peaks,
              'optimizer_state_reloaded': True, 'dev_metrics': metrics,
              'adapter_save_reload_inference_matched': True, 'reload_atol': tolerance,
              'maximum_resident_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)}
    if device == 'cuda':
        statistics = torch.cuda.memory_stats()
        result.update(cuda_peak_allocated_bytes=max(torch.cuda.max_memory_allocated(), reference_peak['cuda_peak_allocated_bytes'],
                                                   *(p['cuda_peak_allocated_bytes'] for p in shape_peaks)),
                      cuda_peak_reserved_bytes=max(torch.cuda.max_memory_reserved(), reference_peak['cuda_peak_reserved_bytes'],
                                                  *(p['cuda_peak_reserved_bytes'] for p in shape_peaks)),
                      cuda_allocator_retries=statistics.get('num_alloc_retries'), cuda_ooms=statistics.get('num_ooms'),
                      cuda_free_bytes_after=torch.cuda.mem_get_info()[0])
    return result


def _implementation():
    return {str(path.resolve()): _hash(path.read_bytes()) for path in sorted(Path(__file__).parent.glob('*.py'))}


def _capacity_cuda_snapshot(torch):
    """Best-effort diagnostics must never hide the original CUDA failure."""
    result = {}
    if torch is None:
        return result
    for name, getter in (
        ('cuda_peak_allocated_bytes', lambda: torch.cuda.max_memory_allocated()),
        ('cuda_peak_reserved_bytes', lambda: torch.cuda.max_memory_reserved()),
        ('cuda_free_bytes', lambda: torch.cuda.mem_get_info()[0]),
        ('cuda_allocator_retries', lambda: torch.cuda.memory_stats().get('num_alloc_retries')),
        ('cuda_ooms', lambda: torch.cuda.memory_stats().get('num_ooms')),
        ('cuda_allocated_bytes', lambda: torch.cuda.memory_stats().get('allocated_bytes.all.current')),
        ('cuda_reserved_bytes', lambda: torch.cuda.memory_stats().get('reserved_bytes.all.current')),
        ('cuda_inactive_split_bytes', lambda: torch.cuda.memory_stats().get('inactive_split_bytes.all.current')),
    ):
        try:
            result[name] = getter()
        except Exception as exc:
            result.setdefault('diagnostic_errors', {})[name] = type(exc).__name__
    return result


def _capacity_failure_diagnostics(torch, directory):
    """Capture the allocator while the failing operation's traceback is alive.

    These public APIs need no GPU tensor allocation. Each diagnostic is best
    effort: an unsupported API or damaged CUDA context must not mask the OOM.
    No allocation history recorder is enabled and no retry is performed.
    """
    result = {'files': [], 'errors': {}}
    if torch is None:
        result['errors']['cuda'] = 'runtime_not_available'
        return result
    for name, collect, as_json in (
        ('failure-memory-stats.json', lambda: torch.cuda.memory_stats(), True),
        ('failure-memory-summary.txt', lambda: torch.cuda.memory_summary(), False),
        ('failure-memory-snapshot.json', lambda: torch.cuda.memory_snapshot(), True),
    ):
        try:
            value = collect()
            path = directory / name
            if as_json:
                _write(path, value)
            else:
                path.write_text(value, encoding='utf-8')
            result['files'].append(name)
        except Exception as exc:
            result['errors'][name] = {'type': type(exc).__name__, 'message': str(exc)[:1000]}
    return result


def _capacity_state_hash(value, torch):
    """Compare a genuinely loaded optimizer state, including every tensor byte."""
    def normalized(item):
        if torch.is_tensor(item):
            data = item.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()
            return {'dtype': str(item.dtype), 'shape': list(item.shape), 'sha256': _hash(data)}
        if isinstance(item, dict):
            return {str(key): normalized(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalized(val) for val in item]
        return item
    return _digest(normalized(value))


def _capacity_validate_model(base, expected_device=0):
    if getattr(base, 'is_loaded_in_4bit', False) is not True:
        raise ValueError('capacity pilot requires a genuinely 4-bit quantized base')
    placement = validate_single_cuda_placement(base, expected_device, context='capacity pilot')
    quantization = getattr(getattr(base, 'config', None), 'quantization_config', None)
    if callable(getattr(quantization, 'to_dict', None)):
        quantization = quantization.to_dict()
    if (not isinstance(quantization, dict) or quantization.get('bnb_4bit_quant_type') != 'nf4'
            or quantization.get('bnb_4bit_use_double_quant') is not True
            or str(quantization.get('bnb_4bit_compute_dtype')) not in ('bfloat16', 'torch.bfloat16')
            or not (quantization.get('load_in_4bit') is True or quantization.get('_load_in_4bit') is True)):
        raise ValueError('capacity pilot loaded quantization differs from NF4/double-quant/BF16')
    return placement


def _run_capacity_shape(factory, seq, config, output, torch, runtime, stage):
    """One synthetic shape, one update, and a complete adapter round trip.

    Loading a fresh base per shape keeps the memory measurement independent of
    the previous shape and ensures the original model is gone before reload.
    This routine is deliberately unable to create a training qualification.
    """
    device = runtime['cuda_device']
    autocast_ctx = lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16)
    with stage('model_setup'):
        from peft import LoraConfig, get_peft_model
        base = factory()
        _write(output / 'loaded_model_placement.json', model_placement_snapshot(base))
        placement = _capacity_validate_model(base, runtime['cuda_device'])
        loaded_quantization = base.config.quantization_config
        loaded_quantization = (loaded_quantization.to_dict() if callable(getattr(loaded_quantization, 'to_dict', None))
                               else dict(loaded_quantization))
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(
            r=config.lora_rank, lora_alpha=config.lora_alpha, lora_dropout=0.,
            target_modules=list(config.target_modules), bias='none', task_type='CAUSAL_LM',
            revision=config.revision,
        ))
        del base
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        if not (getattr(model, 'is_gradient_checkpointing', False)
                or getattr(model, 'is_activation_checkpointing', False)):
            raise ValueError('capacity pilot gradient checkpointing was not enabled')
        cast_trainable_lora_dtype(model, torch.bfloat16)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer_settings = dict(lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        optimizer = torch.optim.AdamW(parameters, **optimizer_settings)
        frozen_before = _parameter_hashes(model, torch, trainable=False)
        adapters_before = _parameter_hashes(model, torch, trainable=True)
        if not frozen_before or not adapters_before or any('lora_' not in name for name in adapters_before):
            raise ValueError('capacity pilot requires a frozen base and trainable LoRA parameters only')
    logp_kwargs = {
        'length_normalize': config.length_normalize_dpo,
        'prefix_tokens': config.prefix_tokens,
        'prefix_weight_multiplier': config.prefix_weight_multiplier,
    }
    with stage('reference_forward'):
        ref_c, ref_r = precompute_reference_logps(
            model, [seq], device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
            **logp_kwargs)[0]
        _write(output / 'ref_log_probs.json', {'reference_policy': 'frozen_base_with_adapter_disabled',
                                              'sequence_sha256': _digest(seq), 'chosen': ref_c, 'rejected': ref_r})
    with stage('policy_forward_backward'):
        optimizer.zero_grad(set_to_none=True)
        model.train()
        stats = decoupled_dpo_backward_step(
            model, seq, ref_chosen_logp=ref_c, ref_rejected_logp=ref_r,
            beta=config.beta, accum_divisor=config.gradient_accumulation_steps,
            device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
            sft_loss_weight=config.sft_loss_weight, **logp_kwargs,
        )
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise ValueError('capacity pilot produced missing/nonfinite gradients')
        norm = sum(float(g.detach().float().norm().cpu()) ** 2 for g in grads) ** .5
        if not math.isfinite(norm) or norm <= 0:
            raise ValueError('capacity pilot produced zero/nonfinite gradients')
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    with stage('optimizer_step'):
        optimizer.step()
        adapters_after = _parameter_hashes(model, torch, trainable=True)
        changed = [name for name in adapters_before if adapters_before[name] != adapters_after[name]]
        if not changed or not optimizer.state:
            raise ValueError('capacity pilot did not perform a genuine parameter update')
        if any(not torch.isfinite(v).all() for state in optimizer.state.values()
               for v in state.values() if torch.is_tensor(v)):
            raise ValueError('capacity pilot optimizer state is nonfinite')
    with stage('frozen_reference_recheck'):
        after_c, after_r = precompute_reference_logps(
            model, [seq], device=device, torch_mod=torch, autocast_ctx_factory=autocast_ctx,
            **logp_kwargs)[0]
        tolerance = .02
        if abs(after_c - ref_c) > tolerance or abs(after_r - ref_r) > tolerance:
            raise ValueError('capacity pilot frozen reference changed after update')
        if frozen_before != _parameter_hashes(model, torch, trainable=False):
            raise ValueError('capacity pilot changed frozen base weights')
    # Use the same complete sequence for both sides of the reload comparison.
    # logits_to_keep=1 bounds the head without shortening the input sequence.
    with stage('adapter_inference_before_save'):
        model.eval()
        ids = torch.tensor([seq['prompt_ids'] + seq['chosen_ids']], device=device)
        with torch.inference_mode(), autocast_ctx():
            expected = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
        if not torch.isfinite(expected).all():
            raise ValueError('capacity pilot produced nonfinite inference logits')
    with stage('save_and_optimizer_reload'):
        model.save_pretrained(output / 'adapter', safe_serialization=True, save_embedding_layers=False)
        torch.save(optimizer.state_dict(), output / 'optimizer.pt')
        optimizer_hash = _capacity_state_hash(optimizer.state_dict(), torch)
        loaded_state = torch.load(output / 'optimizer.pt', map_location='cpu', weights_only=True)
        restored_optimizer = torch.optim.AdamW(parameters, **optimizer_settings)
        restored_optimizer.load_state_dict(loaded_state)
        if not loaded_state.get('state') or _capacity_state_hash(restored_optimizer.state_dict(), torch) != optimizer_hash:
            raise ValueError('capacity pilot saved optimizer state did not reload exactly')
    with stage('release_before_reload'):
        del model, optimizer, restored_optimizer, loaded_state, parameters, grads, ids
        gc.collect()
        torch.cuda.empty_cache()
    with stage('adapter_reload'):
        from peft import PeftModel
        base = factory()
        _write(output / 'reloaded_model_placement.json', model_placement_snapshot(base))
        reloaded_placement = _capacity_validate_model(base, runtime['cuda_device'])
        restored = PeftModel.from_pretrained(base, output / 'adapter', is_trainable=False,
                                             local_files_only=True, autocast_adapter_dtype=False,
                                             low_cpu_mem_usage=False)
        del base
        restored.eval()
        restored_hashes = _parameter_hashes(restored, torch, trainable=False)
        if any(restored_hashes.get(name) != expected_hash for name, expected_hash in frozen_before.items()):
            raise ValueError('capacity pilot frozen base differs after reload')
        restored_values = dict(restored.named_parameters())
        for name, expected_hash in adapters_after.items():
            parameter = restored_values.get(name)
            if parameter is None:
                raise ValueError('capacity pilot adapter parameter names changed on reload')
            data = parameter.detach().reshape(-1).contiguous().view(torch.uint8).cpu().numpy().tobytes()
            if _hash(data) != expected_hash:
                raise ValueError('capacity pilot adapter parameter bytes changed on reload')
        del restored_values
    with stage('adapter_inference_after_reload'):
        ids = torch.tensor([seq['prompt_ids'] + seq['chosen_ids']], device=device)
        with torch.inference_mode(), autocast_ctx():
            actual = restored(input_ids=ids, use_cache=False, logits_to_keep=1).logits.detach().float().cpu()
        if not torch.isfinite(actual).all() or not torch.allclose(expected, actual, atol=.02, rtol=0):
            raise ValueError('capacity pilot saved/reloaded adapter inference differs')
    del restored, ids
    gc.collect()
    torch.cuda.empty_cache()
    return {
        'loss': stats['loss'], 'gradient_norm': norm, 'optimizer_steps': 1,
        'optimizer_settings': optimizer_settings, 'parameter_update_verified': True,
        'changed_trainable_parameters': changed, 'frozen_base_unchanged': True,
        'frozen_reference_check': {'before': [ref_c, ref_r], 'after': [after_c, after_r], 'atol': tolerance},
        'optimizer_state_reloaded': True, 'optimizer_state_sha256': optimizer_hash,
        'adapter_save_reload_inference_matched': True, 'adapter_reload_atol': .02,
        'activation_checkpointing_enabled_for_backward': True, 'reloaded_frozen_base_matched': True,
        'loaded_quantization_config': loaded_quantization,
        'loaded_model_placement': placement, 'reloaded_model_placement': reloaded_placement,
    }


def _execute(output, report, factory, tokenizer, sequences, rows, config, torch, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report.update(schema_version=1, status='running', started_at=datetime.now(timezone.utc).isoformat(),
                  runtime=runtime, implementation_sha256=_implementation(),
                  configuration=config.model_dump(mode='json'),
                  reference_policy='frozen_base_with_adapter_disabled',
                  quantization=runtime.get('quantization', config.quantization),
                  completion_only_lm_head=(config.profile == QLORA_PROFILE),
                  ref_logps_precomputed=(config.profile == QLORA_PROFILE),
                  optimizer='torch.optim.AdamW', batch_pairs=1, use_cache=False,
                  gradient_checkpointing=True, resume_supported=False,
                  truncation_policy='complete_conversations_no_truncation_no_filtering',
                  tokenization_sha256=_digest(sequences),
                  tokenizer_chat_template_sha256=_hash(tokenizer.chat_template.encode()))
    receipt = output / 'training_qualification.json'
    _write(receipt, report)
    try:
        if not report['synthetic']:
            (output / 'training_config.yaml').write_bytes(Path(report['config_path']).read_bytes())
            (output / 'training_data_manifest.json').write_bytes((Path(report['data_dir']) / 'training_manifest.json').read_bytes())
        _write(output / 'complete_token_sequences.json', sequences)
        runner = _run_qlora_operations if config.profile == QLORA_PROFILE else _run_operations
        report['measurements'] = runner(factory, tokenizer, sequences, rows, config, output, torch, runtime)
        if _implementation() != report['implementation_sha256']:
            raise ValueError('qualification source changed during execution')
        if report.get('input_sha256'):
            root = Path(report['data_dir'])
            if any(_hash((root / name).read_bytes()) != expected for name, expected in report['input_sha256'].items()):
                raise ValueError('reviewed export changed during qualification')
        if report.get('config_path') and _hash(Path(report['config_path']).read_bytes()) != report['config_sha256']:
            raise ValueError('qualification configuration changed during execution')
        report.update(status='completed', completed_at=datetime.now(timezone.utc).isoformat(),
                      optimizer_acceptance='synthetic_api_smoke_only' if report['synthetic'] else 'measured_reviewed_cuda_probe',
                      qualified_for_project_training=not report['synthetic'],
                      adapter_quality='not_evaluated',
                      artifacts={path.relative_to(output).as_posix(): {'sha256': _hash(path.read_bytes()),
                                 'size_bytes': path.stat().st_size}
                                 for path in sorted(output.rglob('*')) if path.is_file() and path != receipt})
        _write(receipt, report)
        return report
    except BaseException as exc:
        report.update(status='failed', optimizer_acceptance='not_accepted', qualified_for_project_training=False,
                      failure={'type': type(exc).__name__, 'message': str(exc)},
                      completed_at=datetime.now(timezone.utc).isoformat())
        _write(receipt, report)
        raise


def qualify_training(data_dir, config_path, variant, output, *, tokenizer_dir=None):
    config = load_training_config(config_path)
    if config.profile not in PROFILES:
        raise ValueError('qualification requires an explicit practical profile; legacy floors are unchanged')
    if config.lora_dropout != 0:
        raise ValueError('this frozen-reference qualification profile requires lora_dropout=0')
    report, rows = check_training(data_dir, config_path, variant, output)
    # check_training refuses every synthetic export before importing any runtime.
    torch, runtime = _runtime(profile=config.profile)
    from transformers import AutoModelForCausalLM
    if tokenizer_dir is not None:
        from telemetry_reasoning.experiments import load_cpu_tokenizer
        tokenizer, lock = load_cpu_tokenizer(Path(tokenizer_dir))
        if (lock['model_id'], lock['revision']) != (config.model_id, config.revision):
            raise ValueError('tokenizer lock differs from the declared base')
    else:
        raise ValueError('genuine qualification requires the byte-locked --tokenizer-dir')
    tokenizer.pad_token = tokenizer.eos_token
    sequences, lengths = audit_complete_sequences(rows, tokenizer, config.max_length)
    report.update(synthetic=False, qualification_scope='reviewed_export_cuda_optimizer_probe',
                  profile_id=config.profile, data_dir=str(Path(data_dir).resolve()), token_lengths=lengths,
                  tokenizer_lock=lock, invocation=[sys.executable, *sys.argv],
                  config_path=str(Path(config_path).resolve()),
                  config_sha256=_hash(Path(config_path).read_bytes()))

    def factory():
        load_kwargs = dict(
            revision=config.revision, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
            device_map={'': runtime['cuda_device']},
        )
        if config.profile == QLORA_PROFILE:
            from transformers import BitsAndBytesConfig
            load_kwargs['quantization_config'] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            )
        return AutoModelForCausalLM.from_pretrained(config.model_id, **load_kwargs)
    return _execute(output, report, factory, tokenizer, sequences, rows, config, torch, runtime)


def tiny_cpu_smoke(output, *, profile=PROFILE):
    """Actual random tiny DPO/PEFT operations, always explicitly synthetic."""
    if Path(output).exists() or Path(output).is_symlink():
        raise ValueError('qualification output must be absent')
    if profile not in PROFILES:
        raise ValueError('unsupported tiny CPU engine')
    # Exercise the QLoRA loss/optimizer engine with an unquantized tiny base;
    # CPU operations can never establish NF4/CUDA compatibility or admission.
    torch, runtime = _runtime(tiny=True)
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    vocabulary = ['[UNK]', '[BOS]', '[EOS]', 'system', 'user', 'assistant', 'instructions',
                  'object', 'moved', 'failure', 'success', 'observed', 'now', 'later']
    backend = Tokenizer(WordLevel({word: index for index, word in enumerate(vocabulary)}, unk_token='[UNK]'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]', bos_token='[BOS]',
                                        eos_token='[EOS]', pad_token='[EOS]')
    tokenizer.chat_template = "{{ bos_token }}{% for m in messages %} {{ m['role'] }} {{ m['content'] }} {{ eos_token }}{% endfor %}{% if add_generation_prompt %} assistant {% endif %}"
    rows = {split: [{'prompt': [{'role': 'system', 'content': 'instructions'},
                                {'role': 'user', 'content': 'object moved ' + word}],
                      'chosen': [{'role': 'assistant', 'content': 'failure observed now'}],
                      'rejected': [{'role': 'assistant', 'content': 'success observed later'}]}
                     for word in ('now', 'later now')] for split in ('train', 'dev')}
    config = TrainingConfig(profile=profile, quantization=('bnb_nf4_bf16_v1' if profile == QLORA_PROFILE else 'none'),
                            gradient_accumulation_steps=1, learning_rate=.001,
                            lora_rank=2, lora_alpha=4, target_modules=('q_proj', 'v_proj'), max_length=1024)
    sequences, lengths = audit_complete_sequences(rows, tokenizer, config.max_length)
    model_config = LlamaConfig(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                               num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                               max_position_embeddings=1024, bos_token_id=tokenizer.bos_token_id,
                               eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    torch.set_num_threads(1)
    def factory():
        torch.manual_seed(config.seed)
        return LlamaForCausalLM(model_config).to('cpu')
    report = {'synthetic': True, 'training_acceptance': 'synthetic_api_smoke_only',
              'qualification_scope': 'random_tiny_cpu_api_smoke', 'profile_id': profile,
              'model_id': 'random_tiny_llama_no_project_weights', 'revision': None,
              'token_lengths': lengths, 'tiny_model_config': model_config.to_dict(),
              'invocation': [sys.executable, *sys.argv]}
    return _execute(output, report, factory, tokenizer, sequences, rows, config, torch, runtime)


def verify_qualification(path, *, config_path, data_dir, variant, runtime=None):
    """A synthetic/shorter/changed receipt can never admit project training."""
    path = Path(path)
    report = json.loads(path.read_text())
    report_profile = report.get('profile_id')
    if (report.get('status') != 'completed' or report.get('synthetic') is not False
            or report.get('qualified_for_project_training') is not True
            or report.get('training_acceptance') != 'reviewed_annotations_supplied'
            or report.get('optimizer_acceptance') != 'measured_reviewed_cuda_probe'
            or report_profile not in PROFILES
            or report.get('qualification_scope') != 'reviewed_export_cuda_optimizer_probe'
            or report.get('model_variant') != variant or report.get('runtime', {}).get('device') != 'cuda'):
        raise ValueError('receipt is not genuine reviewed-data CUDA optimizer qualification')
    if runtime is None:
        raise ValueError('current measured CUDA runtime is required to admit project training')
    for name in ('package_versions', 'cuda_build', 'cuda_name', 'cuda_capability', 'cuda_total_bytes',
                 'device', 'dtype', 'quantization', 'sdk_implementation_sha256'):
        if name not in runtime or report['runtime'].get(name) != runtime[name]:
            raise ValueError(f'qualification device/runtime drift: {name}')
    if report_profile == QLORA_PROFILE and (runtime.get('attention_policy') != 'sdpa_fused_only_no_math_fallback_v1'
            or report['runtime'].get('attention_policy') != runtime['attention_policy']):
        raise ValueError('qualification fused attention policy differs')
    if ('allocator' in runtime or 'allocator' in report['runtime']) and runtime.get('allocator') != report['runtime'].get('allocator'):
        raise ValueError('qualification device/runtime drift: allocator')
    expected_pins = PROFILES[report_profile]
    if report['runtime']['package_versions'] != expected_pins:
        raise ValueError('qualification runtime does not match the pinned profile')
    expected_cfg = load_training_config(config_path)
    if report_profile != expected_cfg.profile:
        raise ValueError(f'qualification profile {report_profile} differs from configured {expected_cfg.profile}')
    expected_configuration = expected_cfg.model_dump(mode='json')
    if report.get('configuration') != expected_configuration:
        raise ValueError('qualification effective configuration differs')
    actual_sources = {Path(name).name: value for name, value in _implementation().items()}
    recorded_sources = {Path(name).name: value for name, value in report.get('implementation_sha256', {}).items()}
    if recorded_sources != actual_sources:
        raise ValueError('qualification source changed')
    if report.get('config_sha256') != _hash(Path(config_path).read_bytes()):
        raise ValueError('qualification configuration changed')
    for name, expected in report['input_sha256'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name:
            raise ValueError('unsafe qualification export path')
        if _hash((Path(data_dir) / name).read_bytes()) != expected:
            raise ValueError('qualification export changed')
    for name, fingerprint in report['artifacts'].items():
        relative = Path(name)
        if (relative.is_absolute() or '..' in relative.parts or '\\' in name
                or not (path.parent / relative).resolve().is_relative_to(path.parent.resolve())
                or any(parent.is_symlink() for parent in (path.parent / relative, *(path.parent / relative).parents)
                       if parent != path.parent and path.parent in parent.parents)):
            raise ValueError('unsafe qualification artifact path')
        artifact = path.parent / relative
        if artifact.stat().st_size != fingerprint['size_bytes'] or _hash(artifact.read_bytes()) != fingerprint['sha256']:
            raise ValueError('qualification artifact changed')
    if not report['measurements'].get('adapter_save_reload_inference_matched') or not report['measurements'].get('frozen_base_unchanged'):
        raise ValueError('qualification lacks completed operation checks')
    measurements = report['measurements']
    if (type(measurements.get('optimizer_steps')) is not int or measurements['optimizer_steps'] < 1
            or not measurements.get('changed_trainable_parameters')
            or measurements.get('optimizer_state_reloaded') is not True
            or measurements.get('activation_checkpointing_enabled_for_backward') is not True
            or not measurements.get('frozen_reference_checks')
            or measurements.get('all_train_dev_rows_token_and_mask_audited') != sum(report['rows'].values())):
        raise ValueError('qualification lacks actual updates/reference/mask coverage')
    for name in ('losses', 'gradient_norms'):
        values = measurements.get(name)
        if (not isinstance(values, list) or not values
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
                or name == 'gradient_norms' and any(value <= 0 for value in values)):
            raise ValueError('qualification contains missing/nonfinite optimizer measurements')
    if not math.isfinite(measurements.get('dev_metrics', {}).get('eval_loss', float('nan'))):
        raise ValueError('qualification lacks finite dev evaluation')
    if report_profile == QLORA_PROFILE:
        arguments = measurements.get('effective_trainer_arguments', {})
        if (runtime['quantization'] != expected_cfg.quantization
                or arguments.get('completion_only_lm_head') is not True
                or arguments.get('ref_logps_precomputed') is not True
                or arguments.get('quantization') != expected_cfg.quantization
                or measurements.get('cuda_ooms') != 0
                or not 0 < measurements.get('cuda_peak_allocated_bytes', 0)
                <= measurements.get('cuda_peak_reserved_bytes', 0) <= runtime['cuda_total_bytes']):
            raise ValueError('QLoRA qualification lacks measured NF4/completion/reference/memory proof')
    return report


def probe_memory_ceilings(output, config_path, lengths, *, shape_plan=None, max_wall_seconds=2700):
    """Bounded, explicitly synthetic NF4 capacity pilot; never qualifies training.

    Stops at the first failed shape or stage. The time limit is cooperative
    between stages; the caller must use a hard process timeout for stuck CUDA
    operations. Every stage start is persisted before entering the operation.
    """
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError('probe output must be absent')
    if not lengths or len(lengths) > 4 or any(type(n) is not int or n < 512 for n in lengths):
        raise ValueError('--probe-lengths requires positive integer lengths >= 512 (one to four shapes)')
    if type(max_wall_seconds) is not int or not 1 <= max_wall_seconds <= 2700:
        raise ValueError('capacity pilot max-wall-seconds must be an integer from 1 to 2700')
    config = load_training_config(config_path)
    if config.profile != QLORA_PROFILE:
        raise ValueError('memory ceiling probe requires cuda_bnb_nf4_dpo_20261120 configuration')
    if lengths != sorted(set(lengths)) or any(n > config.max_length for n in lengths):
        raise ValueError('memory probe lengths must increase uniquely within the configured maximum length')
    plan = None
    plan_hash = None
    if shape_plan is not None:
        plan_bytes = Path(shape_plan).read_bytes()
        plan = json.loads(plan_bytes)
        if (plan.get('schema_version') != 1 or plan.get('synthetic') is not True
                or plan.get('qualified_for_project_training') is not False
                or plan.get('probe_lengths') != lengths or plan.get('completion_tokens') != 512):
            raise ValueError('capacity shape plan must bind exactly these synthetic lengths and 512 completion tokens')
        plan_hash = _hash(plan_bytes)
    output.mkdir(parents=True, exist_ok=False)
    receipt = output / 'memory_ceiling_probe.json'
    report = {
        'schema_version': 2, 'status': 'running', 'synthetic': True,
        'qualified_for_project_training': False, 'training_acceptance': 'synthetic_memory_probe_only',
        'optimizer_acceptance': 'pending', 'profile_id': config.profile,
        'configuration': config.model_dump(mode='json'), 'runtime': {},
        'implementation_sha256': _implementation(), 'config_sha256': _hash(Path(config_path).read_bytes()),
        'probe_lengths': lengths, 'completion_tokens': 512, 'maximum_optimizer_steps': len(lengths),
        'max_wall_seconds': max_wall_seconds, 'time_limit_policy': 'cooperative_between_stages_external_hard_timeout_required',
        'shape_semantics': 'arbitrary_repeated_synthetic_token_ids_no_preferences_or_diagnostic_quality',
        'failure_policy': 'stop_on_first_failed_stage_no_retry_no_shrinking',
        'invocation': [sys.executable, *sys.argv], 'probes': [], 'events': [],
        'allocator_before_runtime': _allocator_snapshot(),
        'started_at': datetime.now(timezone.utc).isoformat(),
    }
    if plan is not None:
        report['shape_plan_sha256'] = plan_hash
        report['shape_plan'] = plan
        (output / 'shape_plan.json').write_bytes(plan_bytes)
    (output / 'training_config.yaml').write_bytes(Path(config_path).read_bytes())
    _write(receipt, report)
    started = time.monotonic()
    deadline = started + max_wall_seconds
    torch = None
    active_probe = None

    @contextmanager
    def stage(name):
        if time.monotonic() >= deadline:
            report['stopped_before_stage'] = name
            raise TimeoutError(f'capacity pilot cooperative wall limit reached before {name}')
        event = {'stage': name, 'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
                 'elapsed_s_at_start': time.monotonic() - started}
        if active_probe is not None:
            event['total_tokens'] = active_probe['total_tokens']
        report['events'].append(event)
        report['active_stage'] = name
        _write(receipt, report)
        tick = time.monotonic()
        try:
            if torch is not None and hasattr(torch, 'cuda'):
                torch.cuda.synchronize()
            yield
            if torch is not None and hasattr(torch, 'cuda'):
                torch.cuda.synchronize()
            event['status'] = 'passed'
        except BaseException as exc:
            event.update(status='failed', error_type=type(exc).__name__, error_message=str(exc)[:8000])
            directory = output if active_probe is None else output / f"shape-{active_probe['total_tokens']}"
            event['failure_diagnostics'] = _capacity_failure_diagnostics(torch, directory)
            raise
        finally:
            event.update(elapsed_s=time.monotonic() - tick, **_capacity_cuda_snapshot(torch))
            _write(receipt, report)

    def persist_artifacts():
        report['artifacts'] = {
            path.relative_to(output).as_posix(): {'sha256': _hash(path.read_bytes()), 'size_bytes': path.stat().st_size}
            for path in sorted(output.rglob('*')) if path.is_file() and path not in (receipt, receipt.with_suffix('.json.tmp'))}

    try:
        with stage('runtime_validation'):
            torch, runtime = _runtime(profile=config.profile)
            report['runtime'] = runtime
            if plan is not None and 'allocator_policy' in plan:
                _validate_allocator_policy(plan['allocator_policy'], runtime.get('allocator', {}))
        with stage('runtime_imports'):
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig, set_seed
            set_seed(config.seed)

        def factory():
            return AutoModelForCausalLM.from_pretrained(
                config.model_id, revision=config.revision, local_files_only=True, trust_remote_code=False,
                use_safetensors=True, dtype=torch.bfloat16, attn_implementation='sdpa',
                device_map={'': runtime['cuda_device']},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type='nf4',
                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                ),
            )

        for total_tokens in lengths:
            completion_len = min(512, total_tokens // 4)
            prompt_len = total_tokens - completion_len
            seq = {'prompt_ids': [1000] * prompt_len,
                   'chosen_ids': [1001] * (completion_len - 1) + [128009],
                   'rejected_ids': [1002] * (completion_len - 1) + [128009]}
            active_probe = {'total_tokens': total_tokens, 'prompt_tokens': prompt_len,
                            'completion_tokens': completion_len, 'status': 'running',
                            'sequence_sha256': _digest(seq), 'operations': {}, 'operation_seconds': {}}
            report['probes'].append(active_probe)
            _write(receipt, report)
            shape_dir = output / f'shape-{total_tokens}'
            shape_dir.mkdir()
            _write(shape_dir / 'complete_token_sequences.json', seq)
            if hasattr(torch, 'cuda'):
                torch.cuda.reset_peak_memory_stats()
            tick = time.monotonic()
            active_probe['operations'] = _run_capacity_shape(
                factory, seq, config, shape_dir, torch, runtime, stage)
            active_probe['operation_seconds'] = {
                event['stage']: event['elapsed_s'] for event in report['events']
                if event.get('total_tokens') == total_tokens}
            active_probe.update(status='passed', elapsed_s=time.monotonic() - tick,
                                **_capacity_cuda_snapshot(torch))
            # A later hard timeout must not erase verifiability of completed shapes.
            persist_artifacts()
            _write(receipt, report)
        if time.monotonic() >= deadline:
            raise TimeoutError('capacity pilot cooperative wall limit reached after final stage')
        if (_implementation() != report['implementation_sha256']
                or _hash(Path(config_path).read_bytes()) != report['config_sha256']
                or shape_plan is not None and _hash(Path(shape_plan).read_bytes()) != plan_hash):
            raise ValueError('source/config/shape plan changed during memory probe')
        report.update(status='completed', optimizer_acceptance='synthetic_api_smoke_only',
                      completed_at=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic() - started)
        report.pop('active_stage', None)
        persist_artifacts()
        _write(receipt, report)
        return report
    except BaseException as exc:
        if active_probe is not None and active_probe['status'] == 'running':
            active_probe.update(status='failed', error_type=type(exc).__name__, error_message=str(exc)[:8000],
                                **_capacity_cuda_snapshot(torch))
            active_probe['operation_seconds'] = {
                event['stage']: event['elapsed_s'] for event in report['events']
                if event.get('total_tokens') == active_probe['total_tokens']}
        report.update(status='failed', failure={'type': type(exc).__name__, 'message': str(exc)[:8000]},
                      optimizer_acceptance='not_accepted', qualified_for_project_training=False,
                      completed_at=datetime.now(timezone.utc).isoformat(), elapsed_s=time.monotonic() - started)
        persist_artifacts()
        _write(receipt, report)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--config', type=Path, default=Path('configs/training-qualification-v1.yaml'))
    parser.add_argument('--variant', choices=['baseline_2', 'baseline_3', 'main'])
    parser.add_argument('--tokenizer-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', action='store_true', help='genuine reviewed-data CUDA probe')
    action.add_argument('--tiny-cpu', action='store_true', help='synthetic tiny API smoke; never GPU/project acceptance')
    action.add_argument('--tiny-qlora-cpu', action='store_true', help='unquantized tiny CPU test of the QLoRA loss engine; never NF4/CUDA acceptance')
    action.add_argument('--probe-lengths', type=int, nargs='+', help='synthetic CUDA VRAM probe lengths; never qualifies training')
    parser.add_argument('--shape-plan', type=Path, help='bind a CPU source-shape audit to the synthetic capacity pilot')
    parser.add_argument('--max-wall-seconds', type=int, default=2700,
                        help='capacity pilot cooperative limit between stages (1..2700; use an external hard timeout)')
    args = parser.parse_args(argv)
    try:
        if args.probe_lengths is None and (args.shape_plan is not None or args.max_wall_seconds != 2700):
            raise ValueError('--shape-plan and --max-wall-seconds require --probe-lengths')
        if args.tiny_cpu or args.tiny_qlora_cpu:
            if any((args.data_dir, args.variant, args.tokenizer_dir)):
                raise ValueError('--tiny-cpu cannot consume or relabel project/reviewed inputs')
            report = tiny_cpu_smoke(args.output_dir, profile=QLORA_PROFILE if args.tiny_qlora_cpu else PROFILE)
        elif args.probe_lengths is not None:
            if any((args.data_dir, args.variant, args.tokenizer_dir)):
                raise ValueError('--probe-lengths cannot consume or relabel project/reviewed inputs')
            report = probe_memory_ceilings(args.output_dir, args.config, args.probe_lengths,
                                           shape_plan=args.shape_plan, max_wall_seconds=args.max_wall_seconds)
        else:
            if args.data_dir is None or args.variant is None:
                raise ValueError('--data-dir and --variant are required')
            if args.run:
                report = qualify_training(args.data_dir, args.config, args.variant, args.output_dir,
                                           tokenizer_dir=args.tokenizer_dir)
            else:
                report, _ = check_training(args.data_dir, args.config, args.variant, args.output_dir,
                                            tokenizer_dir=args.tokenizer_dir)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f'qualification error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False))
    return 1 if report.get('status') == 'failed' else 0
