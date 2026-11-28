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


def build_completion_weights(
    length: int,
    *,
    prefix_tokens: int = 0,
    prefix_weight_multiplier: float = 1.0,
) -> list[float] | None:
    """Return optional per-token weights emphasizing the leading structured prefix."""
    if type(length) is not int or length < 1:
        raise ValueError("completion length must be a positive integer")
    if type(prefix_tokens) is not int or prefix_tokens < 0:
        raise ValueError("prefix_tokens must be a non-negative integer")
    if not math.isfinite(prefix_weight_multiplier) or prefix_weight_multiplier < 1.0:
        raise ValueError("prefix_weight_multiplier must be finite and >= 1.0")
    if prefix_tokens == 0 or prefix_weight_multiplier == 1.0:
        return None
    n_prefix = min(prefix_tokens, length)
    return [float(prefix_weight_multiplier)] * n_prefix + [1.0] * (length - n_prefix)


def scheduled_learning_rate(
    base_lr: float,
    step_index: int,
    total_steps: int,
    *,
    schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float:
    """Compute exact per-step learning rate for constant or warmup+cosine schedules."""
    if not math.isfinite(base_lr) or base_lr <= 0:
        raise ValueError("base_lr must be finite and > 0")
    if type(step_index) is not int or step_index < 0:
        raise ValueError("step_index must be a non-negative integer")
    if type(total_steps) is not int or total_steps < 1 or step_index >= total_steps:
        raise ValueError("step_index must be within [0, total_steps)")
    if type(warmup_steps) is not int or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer")
    if not math.isfinite(min_lr_ratio) or not 0.0 < min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in (0, 1]")
    if schedule == "constant":
        if warmup_steps != 0:
            raise ValueError("constant schedule requires warmup_steps == 0")
        return float(base_lr)
    if schedule != "cosine":
        raise ValueError(f"unsupported lr_schedule: {schedule}")
    if warmup_steps > 0 and step_index < warmup_steps:
        return float(base_lr * (step_index + 1) / warmup_steps)
    min_lr = base_lr * min_lr_ratio
    if warmup_steps == 0:
        if total_steps <= 1:
            return float(base_lr)
        progress = step_index / (total_steps - 1)
    else:
        decay_steps = total_steps - warmup_steps
        if decay_steps <= 0:
            return float(base_lr)
        progress = (step_index - warmup_steps + 1) / decay_steps
    progress = min(1.0, max(0.0, progress))
    return float(min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress)))


def completion_logp(
    model: Any,
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    device: Any,
    torch_mod: Any,
    length_normalize: bool = False,
    prefix_tokens: int = 0,
    prefix_weight_multiplier: float = 1.0,
) -> Any:
    """Compute exact completion log-prob (sum or weighted mean) using ``logits_to_keep=K+1``."""
    if not prompt_ids or not completion_ids:
        raise ValueError("DPO sequence requires nonempty prompt and completion token IDs")
    k = len(completion_ids)
    weights = build_completion_weights(
        k, prefix_tokens=prefix_tokens, prefix_weight_multiplier=prefix_weight_multiplier,
    )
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
    if weights is None:
        return -torch_mod.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
            reduction="mean" if length_normalize else "sum",
        )
    per_token_nll = torch_mod.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        reduction="none",
    )
    weight_t = torch_mod.tensor(weights, dtype=torch_mod.float32, device=per_token_nll.device)
    weighted_logp = -(per_token_nll * weight_t).sum()
    return weighted_logp / weight_t.sum() if length_normalize else weighted_logp


def precompute_reference_logps(
    model: Any,
    sequences: Sequence[dict[str, list[int]]],
    *,
    device: Any,
    torch_mod: Any,
    autocast_ctx_factory: Callable[[], Any] = nullcontext,
    length_normalize: bool = False,
    prefix_tokens: int = 0,
    prefix_weight_multiplier: float = 1.0,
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
                        length_normalize=length_normalize,
                        prefix_tokens=prefix_tokens,
                        prefix_weight_multiplier=prefix_weight_multiplier,
                    )
                    ref_r = completion_logp(
                        model, seq["prompt_ids"], seq["rejected_ids"],
                        device=device, torch_mod=torch_mod,
                        length_normalize=length_normalize,
                        prefix_tokens=prefix_tokens,
                        prefix_weight_multiplier=prefix_weight_multiplier,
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
    sft_loss_weight: float = 0.0,
    length_normalize: bool = False,
    prefix_tokens: int = 0,
    prefix_weight_multiplier: float = 1.0,
) -> dict[str, float]:
    """Run exact decoupled chosen-then-rejected DPO/RPO backward keeping one graph at a time."""
    if (accum_divisor < 1 or beta <= 0
            or not (math.isfinite(ref_chosen_logp) and math.isfinite(ref_rejected_logp))
            or not math.isfinite(sft_loss_weight) or sft_loss_weight < 0.0):
        raise ValueError("invalid DPO step hyperparameters or reference log-probabilities")
    chosen_weights = build_completion_weights(
        len(seq["chosen_ids"]),
        prefix_tokens=prefix_tokens,
        prefix_weight_multiplier=prefix_weight_multiplier,
    )
    chosen_weight_sum = float(len(seq["chosen_ids"])) if chosen_weights is None else float(sum(chosen_weights))
    nll_scale = 1.0 if length_normalize else (1.0 / chosen_weight_sum)

    with torch_mod.no_grad(), autocast_ctx_factory():
        lc_det = float(completion_logp(
            model, seq["prompt_ids"], seq["chosen_ids"],
            device=device, torch_mod=torch_mod,
            length_normalize=length_normalize,
            prefix_tokens=prefix_tokens,
            prefix_weight_multiplier=prefix_weight_multiplier,
        ).item())
        lr_det = float(completion_logp(
            model, seq["prompt_ids"], seq["rejected_ids"],
            device=device, torch_mod=torch_mod,
            length_normalize=length_normalize,
            prefix_tokens=prefix_tokens,
            prefix_weight_multiplier=prefix_weight_multiplier,
        ).item())
    if not (math.isfinite(lc_det) and math.isfinite(lr_det)):
        raise ValueError("nonfinite policy log-probability before DPO backward")
    chosen_delta = lc_det - ref_chosen_logp
    rejected_delta = lr_det - ref_rejected_logp
    margin = chosen_delta - rejected_delta
    delta_t = torch_mod.tensor(beta * margin, dtype=torch_mod.float64)
    dpo_loss_val = float((-torch_mod.nn.functional.logsigmoid(delta_t)).item())
    dpo_weight = float((beta * torch_mod.sigmoid(-delta_t) / accum_divisor).item())
    nll_loss_val = float(-lc_det * nll_scale)
    loss_val = float(dpo_loss_val + sft_loss_weight * nll_loss_val)
    chosen_weight = float(dpo_weight + (sft_loss_weight * nll_scale / accum_divisor))
    rejected_weight = dpo_weight
    if not all(math.isfinite(v) for v in (dpo_loss_val, nll_loss_val, loss_val, chosen_weight, rejected_weight)):
        raise ValueError("nonfinite DPO loss or gradient weight")

    with autocast_ctx_factory():
        lc = completion_logp(
            model, seq["prompt_ids"], seq["chosen_ids"],
            device=device, torch_mod=torch_mod,
            length_normalize=length_normalize,
            prefix_tokens=prefix_tokens,
            prefix_weight_multiplier=prefix_weight_multiplier,
        )
    if not torch_mod.isfinite(lc):
        raise ValueError("nonfinite chosen log-probability during backward")
    (-chosen_weight * lc).backward()
    del lc

    with autocast_ctx_factory():
        lr = completion_logp(
            model, seq["prompt_ids"], seq["rejected_ids"],
            device=device, torch_mod=torch_mod,
            length_normalize=length_normalize,
            prefix_tokens=prefix_tokens,
            prefix_weight_multiplier=prefix_weight_multiplier,
        )
    if not torch_mod.isfinite(lr):
        raise ValueError("nonfinite rejected log-probability during backward")
    (rejected_weight * lr).backward()
    del lr

    return {
        "loss": loss_val,
        "dpo_loss": dpo_loss_val,
        "nll_loss": nll_loss_val,
        "chosen_logp": lc_det,
        "rejected_logp": lr_det,
        "chosen_logp_delta": chosen_delta,
        "rejected_logp_delta": rejected_delta,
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
    sft_loss_weight: float = 0.0,
    length_normalize: bool = False,
    prefix_tokens: int = 0,
    prefix_weight_multiplier: float = 1.0,
) -> dict[str, float]:
    """Evaluate exact completion-only DPO/RPO loss, margin, NLL, and log-prob deltas."""
    if not sequences or len(sequences) != len(ref_logps):
        raise ValueError("evaluation requires nonempty sequences matching cached reference log-probs")
    if not math.isfinite(sft_loss_weight) or sft_loss_weight < 0.0:
        raise ValueError("sft_loss_weight must be finite and >= 0.0")
    was_training = bool(getattr(model, "training", False))
    model.eval()
    losses: list[float] = []
    dpo_losses: list[float] = []
    nll_losses: list[float] = []
    margins: list[float] = []
    chosen_deltas: list[float] = []
    rejected_deltas: list[float] = []
    hits = 0
    try:
        with torch_mod.inference_mode():
            for seq, (ref_c, ref_r) in zip(sequences, ref_logps, strict=True):
                chosen_weights = build_completion_weights(
                    len(seq["chosen_ids"]),
                    prefix_tokens=prefix_tokens,
                    prefix_weight_multiplier=prefix_weight_multiplier,
                )
                chosen_weight_sum = float(len(seq["chosen_ids"])) if chosen_weights is None else float(sum(chosen_weights))
                nll_scale = 1.0 if length_normalize else (1.0 / chosen_weight_sum)
                with autocast_ctx_factory():
                    lc = float(completion_logp(
                        model, seq["prompt_ids"], seq["chosen_ids"],
                        device=device, torch_mod=torch_mod,
                        length_normalize=length_normalize,
                        prefix_tokens=prefix_tokens,
                        prefix_weight_multiplier=prefix_weight_multiplier,
                    ).item())
                    lr = float(completion_logp(
                        model, seq["prompt_ids"], seq["rejected_ids"],
                        device=device, torch_mod=torch_mod,
                        length_normalize=length_normalize,
                        prefix_tokens=prefix_tokens,
                        prefix_weight_multiplier=prefix_weight_multiplier,
                    ).item())
                chosen_delta = lc - ref_c
                rejected_delta = lr - ref_r
                margin = chosen_delta - rejected_delta
                delta_t = torch_mod.tensor(beta * margin, dtype=torch_mod.float64)
                dpo_loss_val = float((-torch_mod.nn.functional.logsigmoid(delta_t)).item())
                nll_loss_val = float(-lc * nll_scale)
                loss_val = float(dpo_loss_val + sft_loss_weight * nll_loss_val)
                if not all(math.isfinite(v) for v in (dpo_loss_val, nll_loss_val, loss_val, margin)):
                    raise ValueError("nonfinite DPO evaluation metric")
                losses.append(loss_val)
                dpo_losses.append(dpo_loss_val)
                nll_losses.append(nll_loss_val)
                margins.append(margin)
                chosen_deltas.append(chosen_delta)
                rejected_deltas.append(rejected_delta)
                if margin > 0:
                    hits += 1
    finally:
        model.train(was_training)
    n = len(losses)
    return {
        "eval_loss": sum(losses) / n,
        "eval_dpo_loss": sum(dpo_losses) / n,
        "eval_nll_loss": sum(nll_losses) / n,
        "eval_reward_accuracy": hits / n,
        "eval_margin": sum(margins) / n,
        "eval_chosen_logp_delta": sum(chosen_deltas) / n,
        "eval_rejected_logp_delta": sum(rejected_deltas) / n,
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
