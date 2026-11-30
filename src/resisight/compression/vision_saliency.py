"""Frozen Qwen vision-attention saliency for visual-token ranking.

Qwen3.5's public vision forward returns merged projected tokens but not attention
probabilities. This module observes selected frozen vision blocks with forward-pre
hooks and reconstructs the exact Q/K softmax used by each block. For a visual
patch ``j`` the score is the mean incoming attention
``mean_{layer, head, query} A[layer, head, query, j]``; scores are then averaged
over the spatial-merge cells that form one projected decoder token. The model's
outputs are unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - runtime dependency
        raise RuntimeError("Vision-attention saliency requires torch") from error
    return torch


def _rotate_half(values: Any) -> Any:
    first, second = values[..., : values.shape[-1] // 2], values[..., values.shape[-1] // 2 :]
    return _require_torch().cat((-second, first), dim=-1)


def _apply_vision_rope(query: Any, key: Any, *, cosine: Any, sine: Any) -> tuple[Any, Any]:
    """Match Qwen3.5's vision rotary transform."""

    query_dtype, key_dtype = query.dtype, key.dtype
    cosine = cosine.unsqueeze(-2).float()
    sine = sine.unsqueeze(-2).float()
    query = query.float()
    key = key.float()
    return (
        ((query * cosine) + (_rotate_half(query) * sine)).to(dtype=query_dtype),
        ((key * cosine) + (_rotate_half(key) * sine)).to(dtype=key_dtype),
    )


def vision_model_from_qwen(model: Any) -> Any:
    """Resolve the frozen Qwen vision tower from common model wrappers."""

    candidates = (
        getattr(model, "visual", None),
        getattr(getattr(model, "model", None), "visual", None),
        getattr(getattr(getattr(model, "base_model", None), "model", None), "visual", None),
    )
    for candidate in candidates:
        if candidate is not None and hasattr(candidate, "blocks"):
            return candidate
    raise RuntimeError("Qwen model does not expose a vision tower with attention blocks")


class VisionAttentionSaliencyCollector:
    """Capture selected frozen-Qwen vision self-attention layers.

    ``query_block_size`` bounds the temporary ``[heads, block, image_tokens]`` score
    matrix. Attention is segmented by Qwen's cumulative vision sequence lengths, so
    images never attend across one another.
    """

    def __init__(
        self,
        vision_model: Any,
        *,
        query_block_size: int = 128,
        layer_indices: Sequence[int] | None = None,
    ) -> None:
        if int(query_block_size) <= 0:
            raise ValueError("query_block_size must be positive")
        self.vision_model = vision_model
        self.query_block_size = int(query_block_size)
        self._requested_layer_indices = (
            None if layer_indices is None else tuple(int(value) for value in layer_indices)
        )
        self._selected_layer_indices: tuple[int, ...] = ()
        self._handles: list[Any] = []
        self._layer_totals: dict[int, Any] = {}

    def __enter__(self) -> VisionAttentionSaliencyCollector:
        blocks = list(getattr(self.vision_model, "blocks", ()))
        if not blocks:
            raise RuntimeError("Qwen vision tower has no attention blocks")
        if self._requested_layer_indices is None:
            selected = tuple(range(len(blocks)))
        else:
            selected = tuple(sorted(set(self._requested_layer_indices)))
            if not selected:
                raise ValueError("layer_indices must not be empty")
            invalid = [index for index in selected if not 0 <= index < len(blocks)]
            if invalid:
                raise ValueError(f"Vision layer indices {invalid} are outside [0, {len(blocks) - 1}]")
        for index in selected:
            attention = getattr(blocks[index], "attn", None)
            if attention is None or not hasattr(attention, "qkv"):
                raise RuntimeError(f"Qwen vision block {index} has no compatible self-attention")
            self._handles.append(
                attention.register_forward_pre_hook(self._capture_for_layer(index), with_kwargs=True)
            )
        self._selected_layer_indices = selected
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _capture_for_layer(self, layer_index: int) -> Any:
        def capture(module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            self._capture(layer_index, module, args, kwargs)

        return capture

    def _capture(self, layer_index: int, module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        torch = _require_torch()
        if not args:
            raise RuntimeError("Qwen vision attention hook received no hidden states")
        hidden_states = args[0]
        cu_seqlens = kwargs.get("cu_seqlens", args[1] if len(args) > 1 else None)
        position_embeddings = kwargs.get("position_embeddings", args[2] if len(args) > 2 else None)
        if cu_seqlens is None or position_embeddings is None:
            raise RuntimeError("Qwen vision attention hook is missing positions or sequence boundaries")
        if not isinstance(position_embeddings, tuple) or len(position_embeddings) != 2:
            raise RuntimeError("Qwen vision attention hook received invalid rotary embeddings")
        if getattr(hidden_states, "ndim", None) != 2:
            raise RuntimeError("Qwen vision attention hidden states must be [tokens, hidden_size]")

        token_count = int(hidden_states.shape[0])
        heads = int(module.num_heads)
        qkv = module.qkv(hidden_states).reshape(token_count, 3, heads, -1)
        query, key, _value = qkv.permute(1, 0, 2, 3).unbind(0)
        query, key = _apply_vision_rope(
            query, key, cosine=position_embeddings[0], sine=position_embeddings[1]
        )
        score = torch.zeros(token_count, dtype=torch.float32, device=hidden_states.device)
        boundaries = [int(value) for value in cu_seqlens.detach().cpu().tolist()]
        if len(boundaries) < 2 or boundaries[0] != 0 or boundaries[-1] != token_count:
            raise RuntimeError("Qwen vision attention boundaries do not cover its token sequence")
        scale = float(getattr(module, "scaling", query.shape[-1] ** -0.5))
        for start, end in zip(boundaries, boundaries[1:]):
            length = end - start
            if length <= 0:
                raise RuntimeError("Qwen vision attention has an empty image segment")
            segment_key = key[start:end].float()
            received = torch.zeros(length, dtype=torch.float32, device=hidden_states.device)
            for query_start in range(start, end, self.query_block_size):
                query_end = min(query_start + self.query_block_size, end)
                logits = torch.einsum(
                    "qhd,khd->hqk", query[query_start:query_end].float(), segment_key
                ) * scale
                probabilities = torch.softmax(logits, dim=-1, dtype=torch.float32)
                received += probabilities.sum(dim=(0, 1))
            score[start:end] = received / float(length * heads)
        previous = self._layer_totals.get(layer_index)
        if previous is None:
            self._layer_totals[layer_index] = score
        elif tuple(previous.shape) != tuple(score.shape):
            raise RuntimeError("Vision attention blocks disagree on token count")
        else:
            previous.add_(score)

    def merged_scores(
        self,
        *,
        spatial_merge_size: int,
        expected_tokens: int,
        layer_weights: Sequence[float] | Mapping[int, float] | None = None,
    ) -> Any:
        """Return the weighted mean incoming attention per merged decoder token."""

        torch = _require_torch()
        if not self._layer_totals or not self._selected_layer_indices:
            raise RuntimeError("No Qwen vision attention scores were captured")
        if spatial_merge_size <= 0:
            raise ValueError("spatial_merge_size must be positive")
        indices = self._selected_layer_indices
        if layer_weights is None:
            weights = [1.0] * len(indices)
        elif isinstance(layer_weights, Mapping):
            weights = [float(layer_weights.get(index, 0.0)) for index in indices]
        else:
            weights = [float(value) for value in layer_weights]
            if len(weights) != len(indices):
                raise ValueError("layer_weights must match the selected layer count")
        if any(not math.isfinite(value) or value < 0 for value in weights) or sum(weights) <= 0:
            raise ValueError("layer_weights must be finite, non-negative, and sum to a positive value")
        values = torch.zeros_like(self._layer_totals[indices[0]])
        for index, weight in zip(indices, weights, strict=True):
            values.add_(self._layer_totals[index], alpha=weight)
        values /= sum(weights)
        merge_unit = spatial_merge_size**2
        if int(values.numel()) != int(expected_tokens) * merge_unit:
            raise RuntimeError(
                "Unmerged vision attention count does not match projected merged-token count: "
                f"{int(values.numel())} != {expected_tokens} * {merge_unit}"
            )
        return values.reshape(expected_tokens, merge_unit).mean(dim=-1)


__all__ = ["VisionAttentionSaliencyCollector", "vision_model_from_qwen"]
