"""Optional HF metadata cannot substitute for actual CUDA tensor placement."""
from types import SimpleNamespace as NS

import pytest

from telemetry_reasoning.models.device_placement import validate_single_cuda_placement


def model(*, parameter='cuda:0', buffer='cuda:0', mapping=None, offload=False):
    def tensor(tag):
        kind, _, index = tag.partition(':')
        return NS(device=NS(type=kind, index=int(index) if index else None))
    result = NS(named_parameters=lambda: [('weight', tensor(parameter))],
                named_buffers=lambda: [('inv_freq', tensor(buffer))],
                named_modules=lambda: [('', NS(_hf_hook=NS(hooks=[NS(offload=offload)])))])
    if mapping is not None: result.hf_device_map = mapping
    return result


@pytest.mark.parametrize('mapping', [None, {}, {'': 0}, {'': 'cuda:0'}, {'': 'cuda'}])
def test_real_cuda_tensors_pass_with_or_without_dispatch_metadata(mapping):
    report = validate_single_cuda_placement(model(mapping=mapping), 0)
    assert report['validated'] is True
    assert report['parameter_devices'] == report['buffer_devices'] == {'cuda:0': 1}
    assert report['hf_device_map_present'] == (mapping is not None)


@pytest.mark.parametrize('changes', [
    {'parameter': 'cpu'}, {'parameter': 'meta'}, {'parameter': 'cuda:1'},
    {'buffer': 'cpu'}, {'buffer': 'meta'}, {'buffer': 'cuda:1'},
    {'mapping': {'': 'cpu'}}, {'mapping': {'': 'disk'}}, {'mapping': {'': 1}},
    {'mapping': {'': 'mps'}}, {'mapping': {'': True}}, {'offload': True},
])
def test_missing_or_misleading_metadata_never_admits_offload_or_wrong_gpu(changes):
    with pytest.raises(ValueError): validate_single_cuda_placement(model(**changes), 0)


def test_no_parameters_or_malformed_metadata_fails_closed():
    base = model()
    base.named_parameters = lambda: []
    with pytest.raises(ValueError, match='every model'): validate_single_cuda_placement(base, 0)
    base = model()
    base.hf_device_map = 'cuda'
    with pytest.raises(ValueError, match='inconsistent'): validate_single_cuda_placement(base, 0)


def test_pinned_transformers_single_device_load_can_omit_hf_device_map(tmp_path):
    # A real CPU load reproduces the SDK metadata behavior only. It still must
    # fail CUDA placement validation and establishes no GPU/NF4 acceptance.
    transformers = pytest.importorskip('transformers')
    config = transformers.LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path / 'tiny')
    loaded = transformers.LlamaForCausalLM.from_pretrained(tmp_path / 'tiny',
        local_files_only=True, device_map={'': 'cpu'})
    assert all(p.device.type == 'cpu' for p in loaded.parameters())
    if transformers.__version__ == '5.23.0': assert not hasattr(loaded, 'hf_device_map')
    with pytest.raises(ValueError, match='every model'): validate_single_cuda_placement(loaded, 0)
