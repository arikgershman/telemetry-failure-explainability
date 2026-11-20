"""Exact completion-only sequential DPO math for memory-bounded QLoRA training.

Standard DPO trainers materialize full-sequence (batch, L, vocab_size) logits
for both chosen and rejected sequences at once, exceeding 31.34 GiB VRAM on
long robotics telemetry prompts. Evaluating ``logits_to_keep=K+1`` computes
``lm_head`` only on assistant completion tokens, and decoupling the sigmoid
DPO gradient backward across ``chosen`` then ``rejected`` limits peak activation
checkpoint storage to one single sequence graph at a time while preserving
exact gradient equivalence when ``lora_dropout == 0``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
import math
from typing import Any

QLORA_PROFILE = "cuda_bnb_nf4_dpo_20261120"
QLORA_PINS = {
    "torch": "2.14.1+cu130",
    "transformers": "5.23.0",
    "trl": "1.18.1",
    "peft": "0.21.3",
    "accelerate": "1.15.0",
    "datasets": "5.2.0",
    "pyarrow": "24.0.0",
    "huggingface-hub": "2.4.0",
    "tokenizers": "0.23.3",
    "safetensors": "0.8.0",
    "bitsandbytes": "0.50.2",
}


def completion_logp(
    model: Any,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    device: Any,
    torch_mod: Any,
) -> Any:
    """Compute exact sum of completion log-probs using ``logits_to_keep=K+1``."""
    if not prompt_ids or not completion_ids:
        raise ValueError("DPO sequence requires nonempty prompt and completion token IDs")
    k = len(completion_ids)
    full_ids = torch_mod.tensor(
        [list(prompt_ids) + list(completion_ids)],
        dtype=torch_mod.long,
        device=device,
    )
    outputs = model(input_ids=full_ids, use_cache=False, logits_to_keep=k + 1)
    logits = outputs.logits[:, :-1, :].float()
    if logits.shape[1] != k:
        raise ValueError(f"expected {k} completion prediction logits, got {logits.shape[1]}")
    labels = full_ids[:, -k:]
    return -torch_mod.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="sum",
    )


def precompute_reference_logps(
    model: Any,
    sequences: Sequence[dict[str, list[int]]],
    *,
    device: Any,
    torch_mod: Any,
    autocast_ctx_factory: Callable[[], Any] = nullcontext,
) -> list[tuple[float, float]]:
    """Precompute frozen-base reference log-probs once with adapters disabled."""
    if not callable(getattr(model, "disable_adapter", None)):
        raise ValueError("reference precomputation requires a PEFT model with disable_adapter()")
    was_training = bool(getattr(model, "training", False))
    model.eval()
    cached: list[tuple[float, float]] = []
    try:
        with model.disable_adapter(), torch_mod.inference_mode():
            for index, seq in enumerate(sequences):
                with autocast_ctx_factory():
                    ref_c = completion_logp(
                        model, seq["prompt_ids"], seq["chosen_ids"],
                        device=device, torch_mod=torch_mod,
                    )
                    ref_r = completion_logp(
                        model, seq["prompt_ids"], seq["rejected_ids"],
                        device=device, torch_mod=torch_mod,
                    )
                val_c, val_r = float(ref_c.item()), float(ref_r.item())
                if not (math.isfinite(val_c) and math.isfinite(val_r)):
                    raise ValueError(f"nonfinite reference log-probability at row {index}")
                cached.append((val_c, val_r))
    finally:
        model.train(was_training)
    return cached


def decoupled_dpo_backward_step(
    model: Any,
    seq: dict[str, list[int]],
    *,
    ref_chosen_logp: float,
    ref_rejected_logp: float,
    beta: float,
    accum_divisor: int,
    device: Any,
    torch_mod: Any,
    autocast_ctx_factory: Callable[[], Any] = nullcontext,
) -> dict[str, float]:
    """Run exact decoupled chosen-then-rejected DPO backward keeping one graph at a time."""
    if accum_divisor < 1 or beta <= 0 or not (math.isfinite(ref_chosen_logp) and math.isfinite(ref_rejected_logp)):
        raise ValueError("invalid DPO step hyperparameters or reference log-probabilities")
    with torch_mod.no_grad(), autocast_ctx_factory():
        lc_det = float(completion_logp(
            model, seq["prompt_ids"], seq["chosen_ids"],
            device=device, torch_mod=torch_mod,
        ).item())
        lr_det = float(completion_logp(
            model, seq["prompt_ids"], seq["rejected_ids"],
            device=device, torch_mod=torch_mod,
        ).item())
    if not (math.isfinite(lc_det) and math.isfinite(lr_det)):
        raise ValueError("nonfinite policy log-probability before DPO backward")
    margin = (lc_det - ref_chosen_logp) - (lr_det - ref_rejected_logp)
    delta_t = torch_mod.tensor(beta * margin, dtype=torch_mod.float64)
    loss_val = float((-torch_mod.nn.functional.logsigmoid(delta_t)).item())
    weight = float((beta * torch_mod.sigmoid(-delta_t) / accum_divisor).item())
    if not (math.isfinite(loss_val) and math.isfinite(weight)):
        raise ValueError("nonfinite DPO loss or gradient weight")

    with autocast_ctx_factory():
        lc = completion_logp(
            model, seq["prompt_ids"], seq["chosen_ids"],
            device=device, torch_mod=torch_mod,
        )
    if not torch_mod.isfinite(lc):
        raise ValueError("nonfinite chosen log-probability during backward")
    (-weight * lc).backward()
    del lc

    with autocast_ctx_factory():
        lr = completion_logp(
            model, seq["prompt_ids"], seq["rejected_ids"],
            device=device, torch_mod=torch_mod,
        )
    if not torch_mod.isfinite(lr):
        raise ValueError("nonfinite rejected log-probability during backward")
    (weight * lr).backward()
    del lr

    return {
        "loss": loss_val,
        "chosen_logp": lc_det,
        "rejected_logp": lr_det,
        "margin": margin,
    }


def evaluate_dpo_split(
    model: Any,
    sequences: Sequence[dict[str, list[int]]],
    ref_logps: Sequence[tuple[float, float]],
    *,
    beta: float,
    device: Any,
    torch_mod: Any,
    autocast_ctx_factory: Callable[[], Any] = nullcontext,
) -> dict[str, float]:
    """Evaluate exact completion-only DPO loss, margin, and reward accuracy."""
    if not sequences or len(sequences) != len(ref_logps):
        raise ValueError("evaluation requires nonempty sequences matching cached reference log-probs")
    was_training = bool(getattr(model, "training", False))
    model.eval()
    losses: list[float] = []
    margins: list[float] = []
    hits = 0
    try:
        with torch_mod.inference_mode():
            for seq, (ref_c, ref_r) in zip(sequences, ref_logps, strict=True):
                with autocast_ctx_factory():
                    lc = float(completion_logp(
                        model, seq["prompt_ids"], seq["chosen_ids"],
                        device=device, torch_mod=torch_mod,
                    ).item())
                    lr = float(completion_logp(
                        model, seq["prompt_ids"], seq["rejected_ids"],
                        device=device, torch_mod=torch_mod,
                    ).item())
                margin = (lc - ref_c) - (lr - ref_r)
                delta_t = torch_mod.tensor(beta * margin, dtype=torch_mod.float64)
                loss_val = float((-torch_mod.nn.functional.logsigmoid(delta_t)).item())
                if not (math.isfinite(loss_val) and math.isfinite(margin)):
                    raise ValueError("nonfinite DPO evaluation metric")
                losses.append(loss_val)
                margins.append(margin)
                if margin > 0:
                    hits += 1
    finally:
        model.train(was_training)
    return {
        "eval_loss": sum(losses) / len(losses),
        "eval_reward_accuracy": hits / len(losses),
        "eval_margin": sum(margins) / len(margins),
    }


def cast_trainable_lora_dtype(model: Any, target_dtype: Any) -> None:
    """Keep trainable LoRA weights in the inference dtype expected when autocast_adapter_dtype=False."""
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_" not in name:
            raise ValueError(f"unexpected trainable non-LoRA parameter: {name}")
        if param.dtype != target_dtype:
            param.data = param.data.to(target_dtype)
