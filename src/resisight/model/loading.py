"""Load the frozen Qwen3.5 backbone and attach the trainable decoder LoRA.

The vision tower, projector, base decoder and tokenizer stay frozen. Only the
LoRA adapter on decoder projections receives gradients.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _training_stack() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    except ImportError as error:
        raise RuntimeError("Install the training dependencies: pip install -e .") from error
    return torch, LoraConfig, get_peft_model, AutoProcessor, Qwen3_5ForConditionalGeneration


def load_processor(config: dict[str, Any]) -> Any:
    _, _, _, AutoProcessor, _ = _training_stack()
    model = config["model"]
    preprocessing = config.get("preprocessing", {})
    return AutoProcessor.from_pretrained(
        model["id"],
        revision=model.get("revision"),
        min_pixels=preprocessing.get("min_pixels"),
        max_pixels=preprocessing.get("max_pixels"),
    )


def load_model(config: dict[str, Any], *, for_training: bool = False) -> Any:
    torch, _, _, _, Qwen3_5ForConditionalGeneration = _training_stack()
    settings = config["model"]
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        settings["id"],
        revision=settings.get("revision"),
        dtype=getattr(torch, str(settings.get("dtype", "bfloat16"))),
        attn_implementation=settings.get("attention", "sdpa"),
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = not for_training
    if for_training and settings.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def freeze_all_parameters(model: Any) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)


def attach_decoder_lora(model: Any, lora: dict[str, Any]) -> Any:
    _, LoraConfig, get_peft_model, _, _ = _training_stack()
    peft_model = get_peft_model(model, LoraConfig(
        r=int(lora["rank"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora.get("dropout", 0.0)),
        target_modules=list(lora["target_modules"]),
        bias=str(lora.get("bias", "none")),
        task_type="CAUSAL_LM",
    ))
    trainable = [name for name, parameter in peft_model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("LoRA matched no decoder modules")
    if any("visual" in name for name in trainable):
        raise RuntimeError("LoRA must not attach to the frozen vision tower")
    return peft_model


def unwrap_model(model: Any) -> Any:
    """Remove DDP-style ``.module`` wrappers while keeping the PEFT model."""

    seen: set[int] = set()
    while hasattr(model, "module") and id(model) not in seen:
        seen.add(id(model))
        candidate = model.module
        if candidate is model:
            break
        model = candidate
    return model


def trainable_parameter_summary(model: Any) -> dict[str, int | float]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_fraction": trainable / max(total, 1)}


def save_adapter(model: Any, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unwrap_model(model).save_pretrained(output_dir, safe_serialization=True)
