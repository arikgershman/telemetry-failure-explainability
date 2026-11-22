"""Inspect actual model placement without relying on optional HF dispatch metadata."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping


def _device(value):
    if type(value) is int:
        return f'cuda:{value}' if value >= 0 else f'invalid:{value}'
    kind = getattr(value, 'type', None)
    index = getattr(value, 'index', None)
    if isinstance(kind, str):
        return kind if index is None else f'{kind}:{index}'
    return str(value)


def model_placement_snapshot(model):
    """Bounded report; every parameter/buffer is inspected, even after 16 issues."""
    result = {'hf_device_map_present': hasattr(model, 'hf_device_map'),
              'hf_device_map': None, 'parameter_devices': {}, 'buffer_devices': {},
              'parameter_tensors': 0, 'buffer_tensors': 0, 'offload_hook_modules': [],
              'device_examples': {}}
    device_map = getattr(model, 'hf_device_map', None)
    if device_map is not None:
        if not isinstance(device_map, Mapping):
            result['invalid_device_map_type'] = type(device_map).__name__
        else:
            result['hf_device_map'] = {str(name): _device(value) for name, value in device_map.items()}
    for kind in ('parameter', 'buffer'):
        getter = getattr(model, f'named_{kind}s', None)
        if callable(getter):
            tensors = getter()
        else:
            fallback = getattr(model, f'{kind}s', None)
            tensors = enumerate(fallback()) if callable(fallback) else ()
        counts = Counter()
        for name, tensor in tensors:
            tag = _device(getattr(tensor, 'device', 'unknown'))
            counts[tag] += 1
            examples = result['device_examples'].setdefault(f'{kind}:{tag}', [])
            if len(examples) < 8: examples.append(str(name))
        result[f'{kind}_devices'] = dict(counts)
        result[f'{kind}_tensors'] = sum(counts.values())
    modules = getattr(model, 'named_modules', lambda: ())()
    for name, module in modules:
        pending, seen = [getattr(module, '_hf_hook', None)], set()
        while pending:
            hook = pending.pop()
            if hook is None or id(hook) in seen:
                continue
            seen.add(id(hook))
            if getattr(hook, 'offload', False) is True:
                if len(result['offload_hook_modules']) < 16:
                    result['offload_hook_modules'].append(str(name))
                break
            pending.extend(getattr(hook, 'hooks', ()) or ())
    return result


def validate_single_cuda_placement(model, expected_device, *, context='model'):
    """Require real tensors on the selected GPU; no CPU/disk/meta or hooks.

    Transformers 5.23 skips Accelerate dispatch for a single device, so
    ``hf_device_map`` may be absent. Absence supplies no evidence of offload.
    Present metadata remains an additional consistency check.
    """
    if type(expected_device) is not int or expected_device < 0:
        raise ValueError('expected CUDA device must be a nonnegative integer')
    snapshot = model_placement_snapshot(model)
    target = f'cuda:{expected_device}'
    mapping = snapshot['hf_device_map']
    if (snapshot.get('invalid_device_map_type') or snapshot['offload_hook_modules']
            or mapping is not None and any(value not in (target, 'cuda') for value in mapping.values())):
        raise ValueError(f'{context} refuses CPU/disk offload or inconsistent CUDA placement: {snapshot}')
    if (snapshot['parameter_tensors'] == 0
            or any(device != target for device in snapshot['parameter_devices'])
            or any(device != target for device in snapshot['buffer_devices'])):
        raise ValueError(f'{context} requires every model parameter and buffer on {target}: {snapshot}')
    return {**snapshot, 'expected_cuda_device': expected_device, 'validated': True,
            'validation_policy': 'actual_parameters_buffers_and_hooks_single_cuda_v1'}
