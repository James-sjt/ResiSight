"""Qwen3.5 loading, decoder LoRA and compressed-sequence reconstruction."""

from .loading import (
    attach_decoder_lora,
    freeze_all_parameters,
    load_model,
    load_processor,
    save_adapter,
    trainable_parameter_summary,
    unwrap_model,
)
from .sequence import (
    QwenCompressedModel,
    QwenSequenceBuilder,
    ShortenedQwenInputs,
    VisualSpan,
    append_response_tokens,
    collate_shortened,
    resolve_budget,
)

__all__ = [
    "QwenCompressedModel",
    "QwenSequenceBuilder",
    "ShortenedQwenInputs",
    "VisualSpan",
    "append_response_tokens",
    "attach_decoder_lora",
    "collate_shortened",
    "freeze_all_parameters",
    "load_model",
    "load_processor",
    "resolve_budget",
    "save_adapter",
    "trainable_parameter_summary",
    "unwrap_model",
]
