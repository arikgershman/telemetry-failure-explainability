#!/usr/bin/env python
"""Tiny random-weight CPU PEFT save/reload probe; never project training evidence.

Run in an isolated dependency environment with HF_HUB_OFFLINE=1 and
TRANSFORMERS_OFFLINE=1. No datasets, pretrained weights, or reviewer claims are
accepted. The strict genuine-trained AdapterSpec is intentionally not produced.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import tempfile
import time


def probe(output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise ValueError("probe output must be a fresh path")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("tiny adapter probe requires explicit offline environment flags")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    from telemetry_reasoning.models.adapters import adapter_inference_context, safetensors_inventory

    started = time.perf_counter()
    torch.manual_seed(723)
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=64, bos_token_id=1, eos_token_id=2, pad_token_id=0)
    config._attn_implementation = "sdpa"
    base = LlamaForCausalLM(config).cpu().float().eval()
    base_state = copy.deepcopy(base.state_dict())
    ids = torch.tensor([[1, 7, 13, 9, 6, 3]], device="cpu")
    with torch.inference_mode():
        base_logits = base(ids).logits.clone()
    model = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, lora_dropout=0.0,
        target_modules=["q_proj"], bias="none", task_type="CAUSAL_LM", revision="a" * 40))
    chosen = {name: value.detach().clone() for name, value in model.named_parameters() if value.requires_grad}
    optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=0.01)
    model.train()
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    finite_gradients = all(torch.isfinite(value.grad).all().item() for value in model.parameters() if value.grad is not None)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    updates = sum(not torch.equal(chosen[name], value.detach()) for name, value in model.named_parameters() if name in chosen)
    if not torch.isfinite(loss).item() or not finite_gradients or updates < 1:
        raise ValueError("tiny CPU optimizer did not produce finite real parameter updates")
    model.eval()
    with torch.inference_mode():
        enabled = model(ids).logits.clone()
        with adapter_inference_context(model, enabled=False):
            disabled = model(ids).logits.clone()
    torch.testing.assert_close(disabled, base_logits, rtol=0, atol=0)
    with tempfile.TemporaryDirectory(prefix="tiny-peft-roundtrip-") as temporary:
        path = Path(temporary) / "adapter"
        model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
        header = safetensors_inventory(path / "adapter_model.safetensors")
        restored_base = LlamaForCausalLM(copy.deepcopy(config)).cpu().float().eval()
        restored_base.load_state_dict(base_state)
        restored = PeftModel.from_pretrained(restored_base, path, is_trainable=False,
            local_files_only=True, autocast_adapter_dtype=False).eval()
        with torch.inference_mode():
            reloaded = restored(ids).logits.clone()
            with adapter_inference_context(restored, enabled=False):
                reloaded_disabled = restored(ids).logits.clone()
        torch.testing.assert_close(reloaded, enabled, rtol=0, atol=0)
        torch.testing.assert_close(reloaded_disabled, base_logits, rtol=0, atol=0)
        artifact_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir() if p.is_file()}
    report = {"schema_version": 1, "test_kind": "tiny_random_weight_cpu_peft_roundtrip",
        "training_acceptance": "synthetic_runtime_probe_only", "project_training_accepted": False,
        "genuine_reviewed_preferences_used": False, "gpu_qualified": False,
        "pretrained_weights_loaded": False, "network_enabled": False,
        "packages": {name: version(name) for name in ("torch", "transformers", "peft", "safetensors")},
        "device": "cpu", "dtype": "float32", "seed": 723, "optimizer_steps": 1,
        "loss": loss.item(), "finite_gradients": finite_gradients, "updated_adapter_parameters": updates,
        "enabled_vs_disabled_max_abs_logit_delta": (enabled - disabled).abs().max().item(),
        "reload_enabled_logits_exact": torch.equal(reloaded, enabled),
        "disabled_logits_match_original_base_exact": torch.equal(disabled, base_logits),
        "reload_disabled_logits_match_original_base_exact": torch.equal(reloaded_disabled, base_logits),
        "adapter_tensor_headers": header, "temporary_adapter_artifact_sha256": artifact_hashes,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "duration_s": time.perf_counter() - started}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    result = probe(parser.parse_args().output)
    print(json.dumps({name: result[name] for name in ("test_kind", "optimizer_steps", "updated_adapter_parameters",
        "reload_enabled_logits_exact", "training_acceptance")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
