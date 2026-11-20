"""Actual DPO/LoRA qualification, separate from synthetic CPU API acceptance.

No changed resource floors admit this profile. A genuine receipt requires real
reviewed exports, exact complete tokens/masks, and all measured CUDA operations.
The tiny CPU entry point can only produce a synthetic API smoke receipt.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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

from telemetry_reasoning.models.training import (
    TrainingConfig, _canonical, _hash, check_training, load_training_config,
)

PROFILE = 'cuda_bf16_dpo_20261120'
PINS = {'torch': '2.14.1+cu130', 'transformers': '5.23.0', 'trl': '1.18.1',
        'peft': '0.21.3', 'accelerate': '1.15.0', 'datasets': '5.2.0',
        'pyarrow': '24.0.0', 'huggingface-hub': '2.4.0', 'tokenizers': '0.23.3',
        'safetensors': '0.8.0'}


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


def _runtime(*, tiny=False):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    versions = {name: metadata.version(name) for name in PINS}
    for name, expected in PINS.items():
        actual = versions[name]
        if actual != (expected.split('+')[0] if tiny and name == 'torch' else expected):
            raise ValueError(f'qualification requires {name}=={expected}, found {actual}')
    import torch
    if not tiny and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise ValueError('genuine qualification requires CUDA/BF16; CPU/MPS cannot qualify it')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise ValueError('one qualification worker only')
    runtime = {'python': platform.python_version(), 'platform': platform.platform(),
               'executable': sys.executable, 'prefix': sys.prefix, 'package_versions': versions,
               'device': 'cpu' if tiny else 'cuda', 'dtype': 'float32' if tiny else 'bfloat16',
               'quantization': 'none', 'cuda_build': torch.version.cuda,
               'package_locations': {name: str(metadata.distribution(name).locate_file('')) for name in PINS}}
    runtime['installed_distributions'] = {dist.metadata['Name']: dist.version for dist in metadata.distributions()
                                          if dist.metadata.get('Name')}
    sdk_files = [('trl', 'trl/trainer/dpo_config.py'), ('trl', 'trl/trainer/dpo_trainer.py'),
                 ('peft', 'peft/peft_model.py'), ('peft', 'peft/tuners/lora/config.py')]
    runtime['sdk_implementation_sha256'] = {
        str(path.resolve()): _hash(path.read_bytes()) for path in (
            Path(metadata.distribution(package).locate_file(name)) for package, name in sdk_files)}
    if not tiny:
        device = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(device)
        runtime.update(cuda_device=device, cuda_name=torch.cuda.get_device_name(device),
                       cuda_capability=list(torch.cuda.get_device_capability(device)),
                       cuda_total_bytes=total, cuda_free_bytes_before=free)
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
                         target_modules=list(config.target_modules), bias='none', task_type='CAUSAL_LM')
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
        model.save_pretrained(output / 'adapter', safe_serialization=True)
        tokenizer.save_pretrained(output / 'tokenizer')
        torch.save(optimizer.state_dict(), output / 'optimizer.pt')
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


def _implementation():
    return {str(path.resolve()): _hash(path.read_bytes()) for path in sorted(Path(__file__).parent.glob('*.py'))}


def _execute(output, report, factory, tokenizer, sequences, rows, config, torch, runtime):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report.update(schema_version=1, status='running', started_at=datetime.now(timezone.utc).isoformat(),
                  runtime=runtime, implementation_sha256=_implementation(),
                  configuration=config.model_dump(mode='json'),
                  reference_policy='frozen_base_with_adapter_disabled', quantization='none',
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
        report['measurements'] = _run_operations(factory, tokenizer, sequences, rows, config, output, torch, runtime)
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
    if config.profile != PROFILE:
        raise ValueError('qualification requires the explicit practical profile; legacy floors are unchanged')
    if config.lora_dropout != 0:
        raise ValueError('this frozen-reference qualification profile requires lora_dropout=0')
    report, rows = check_training(data_dir, config_path, variant, output)
    # check_training refuses every synthetic export before importing any runtime.
    torch, runtime = _runtime()
    from transformers import AutoModelForCausalLM, AutoTokenizer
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
                  profile_id=PROFILE, data_dir=str(Path(data_dir).resolve()), token_lengths=lengths,
                  tokenizer_lock=lock, invocation=[sys.executable, *sys.argv],
                  config_path=str(Path(config_path).resolve()),
                  config_sha256=_hash(Path(config_path).read_bytes()))
    def factory():
        return AutoModelForCausalLM.from_pretrained(config.model_id, revision=config.revision,
            local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.bfloat16,
            attn_implementation='sdpa', device_map={'': runtime['cuda_device']})
    return _execute(output, report, factory, tokenizer, sequences, rows, config, torch, runtime)


def tiny_cpu_smoke(output):
    """Actual random tiny DPO/PEFT operations, always explicitly synthetic."""
    if Path(output).exists() or Path(output).is_symlink():
        raise ValueError('qualification output must be absent')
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
    config = TrainingConfig(profile=PROFILE, gradient_accumulation_steps=1, learning_rate=.001,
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
              'qualification_scope': 'random_tiny_cpu_api_smoke', 'profile_id': PROFILE,
              'model_id': 'random_tiny_llama_no_project_weights', 'revision': None,
              'token_lengths': lengths, 'tiny_model_config': model_config.to_dict(),
              'invocation': [sys.executable, *sys.argv]}
    return _execute(output, report, factory, tokenizer, sequences, rows, config, torch, runtime)


def verify_qualification(path, *, config_path, data_dir, variant, runtime=None):
    """A synthetic/shorter/changed receipt can never admit project training."""
    path = Path(path)
    report = json.loads(path.read_text())
    if (report.get('status') != 'completed' or report.get('synthetic') is not False
            or report.get('qualified_for_project_training') is not True
            or report.get('training_acceptance') != 'reviewed_annotations_supplied'
            or report.get('optimizer_acceptance') != 'measured_reviewed_cuda_probe'
            or report.get('profile_id') != PROFILE
            or report.get('qualification_scope') != 'reviewed_export_cuda_optimizer_probe'
            or report.get('model_variant') != variant or report.get('runtime', {}).get('device') != 'cuda'):
        raise ValueError('receipt is not genuine reviewed-data CUDA optimizer qualification')
    if runtime is None:
        raise ValueError('current measured CUDA runtime is required to admit project training')
    for name in ('package_versions', 'cuda_build', 'cuda_name', 'cuda_capability', 'cuda_total_bytes',
                 'device', 'dtype', 'quantization', 'sdk_implementation_sha256'):
        if name not in runtime or report['runtime'].get(name) != runtime[name]:
            raise ValueError(f'qualification device/runtime drift: {name}')
    if report['runtime']['package_versions'] != PINS:
        raise ValueError('qualification runtime does not match the pinned profile')
    expected_configuration = load_training_config(config_path).model_dump(mode='json')
    if report.get('configuration') != expected_configuration:
        raise ValueError('qualification effective configuration differs')
    actual_sources = {Path(name).name: value for name, value in _implementation().items()}
    recorded_sources = {Path(name).name: value for name, value in report.get('implementation_sha256', {}).items()}
    if recorded_sources != actual_sources:
        raise ValueError('qualification source changed')
    if report.get('config_sha256') != _hash(Path(config_path).read_bytes()):
        raise ValueError('qualification configuration changed')
    if any(_hash((Path(data_dir) / name).read_bytes()) != expected for name, expected in report['input_sha256'].items()):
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
    return report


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
    args = parser.parse_args(argv)
    try:
        if args.tiny_cpu:
            if any((args.data_dir, args.variant, args.tokenizer_dir)):
                raise ValueError('--tiny-cpu cannot consume or relabel project/reviewed inputs')
            report = tiny_cpu_smoke(args.output_dir)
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
    return 0
