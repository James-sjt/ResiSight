"""Qwen3.5 sequence reconstruction from cached projected visual features.

Qwen3.5 accepts ``inputs_embeds`` and explicit four-row position IDs, so
compression never reruns the vision tower: unselected image-placeholder positions
are removed, the shortened token sequence is embedded, and the selected cached
projected features are inserted. Only Qwen3.5's causal row (row 0) is compacted.
Rows 1-3 keep the *original* temporal/height/width M-RoPE coordinates of every
retained visual token and of the following text, so selection never synthesizes
new visual coordinates. Text and multimodal boundary tokens are never removed,
and retained visual tokens keep their original sequence order.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - minimal environment
        raise RuntimeError("Qwen sequence construction requires torch") from error
    return torch


@dataclass(frozen=True, order=True)
class VisualSpan:
    """An end-exclusive visual-placeholder span in the original token sequence."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("VisualSpan must satisfy 0 <= start < end")

    @property
    def length(self) -> int:
        return self.end - self.start


def _coerce_spans(spans: Sequence[Any] | None) -> tuple[VisualSpan, ...]:
    if spans is None:
        return ()
    result: list[VisualSpan] = []
    for value in spans:
        if isinstance(value, VisualSpan):
            span = value
        elif isinstance(value, Mapping):
            span = VisualSpan(int(value["start"]), int(value["end"]))
        elif hasattr(value, "start") and hasattr(value, "end"):
            span = VisualSpan(int(value.start), int(value.end))
        else:
            span = VisualSpan(int(value[0]), int(value[1]))
        if result and span.start < result[-1].end:
            raise ValueError("visual_spans must be sorted and disjoint")
        result.append(span)
    return tuple(result)


def spans_from_indices(indices: Any) -> tuple[VisualSpan, ...]:
    """Convert sorted sequence positions into maximal contiguous spans."""

    torch = _require_torch()
    values = torch.as_tensor(indices, dtype=torch.long).reshape(-1).tolist()
    if not values:
        return ()
    if values != sorted(set(values)):
        raise ValueError("visual_token_indices must be sorted and unique")
    spans: list[VisualSpan] = []
    start = previous = int(values[0])
    for value in values[1:]:
        value = int(value)
        if value != previous + 1:
            spans.append(VisualSpan(start, previous + 1))
            start = value
        previous = value
    spans.append(VisualSpan(start, previous + 1))
    return tuple(spans)


def _span_positions(spans: Sequence[VisualSpan], *, device: Any) -> Any:
    torch = _require_torch()
    if not spans:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.cat(
        [torch.arange(span.start, span.end, dtype=torch.long, device=device) for span in spans]
    )


def _feature_chunks(visual_features: Any, spans: Sequence[VisualSpan]) -> tuple[Any, ...]:
    torch = _require_torch()
    if isinstance(visual_features, (list, tuple)):
        chunks = tuple(torch.as_tensor(value) for value in visual_features)
        if len(chunks) != len(spans):
            raise ValueError("visual_features must contain one tensor per visual span")
    else:
        features = torch.as_tensor(visual_features)
        if features.ndim == 3:
            if int(features.shape[0]) != len(spans):
                raise ValueError("A rank-3 visual feature tensor must be [num_spans,N,D]")
            chunks = tuple(features[index] for index in range(int(features.shape[0])))
        elif features.ndim == 2:
            lengths = [span.length for span in spans]
            if sum(lengths) != int(features.shape[0]):
                raise ValueError("Concatenated visual feature count does not match visual spans")
            chunks = tuple(torch.split(features, lengths, dim=0))
        else:
            raise ValueError("visual_features must be [N,D], [S,N,D], or a sequence of [N_i,D]")
    if not chunks and spans:
        raise ValueError("visual_features cannot be empty when visual spans exist")
    hidden_size: int | None = None
    for span, chunk in zip(spans, chunks, strict=True):
        if chunk.ndim != 2 or int(chunk.shape[0]) != span.length:
            raise ValueError("Each visual feature tensor must be [span_length, hidden_size]")
        if hidden_size is None:
            hidden_size = int(chunk.shape[1])
        elif int(chunk.shape[1]) != hidden_size:
            raise ValueError("All visual feature chunks must share hidden_size")
    return chunks


def resolve_budget(
    count: int,
    *,
    budget: int | None,
    retention_ratio: float | None,
    minimum_tokens: int,
    rounding_multiple: int,
) -> int:
    """Map a requested retention ratio to the realized number of retained tokens.

    ``K = min(N, round_up(max(minimum_tokens, ceil(N * r)), rounding_multiple))``.
    The realized ratio ``K / N`` can therefore differ from the requested ``r``.
    """

    if budget is not None and retention_ratio is not None:
        raise ValueError("Set budget or retention_ratio, not both")
    if minimum_tokens < 0:
        raise ValueError("minimum_tokens must be non-negative")
    if rounding_multiple <= 0:
        raise ValueError("rounding_multiple must be positive")
    if count == 0:
        if budget not in (None, 0) or retention_ratio not in (None, 1, 1.0):
            raise ValueError("A text-only sequence has a zero visual-token budget")
        return 0
    if retention_ratio is not None:
        ratio = float(retention_ratio)
        if not math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError("retention_ratio must be in (0, 1]")
        budget = max(minimum_tokens, math.ceil(count * ratio))
        budget = min(count, math.ceil(budget / rounding_multiple) * rounding_multiple)
    elif budget is None:
        budget = count
    budget = int(budget)
    if not 0 <= budget <= count:
        raise ValueError(f"budget must be in [0, {count}]")
    if budget < min(minimum_tokens, count):
        raise ValueError(f"budget must retain at least {min(minimum_tokens, count)} tokens")
    return budget


@dataclass(frozen=True)
class ShortenedQwenInputs:
    """One unpadded shortened example and its original-index bookkeeping."""

    inputs_embeds: Any
    input_ids: Any
    position_ids: Any
    attention_mask: Any
    labels: Any | None
    mm_token_type_ids: Any | None
    selected_visual_indices: Any
    ranked_visual_indices: Any
    keep_indices: Any
    visual_position_indices: Any
    visual_spans: tuple[VisualSpan, ...]
    original_visual_spans: tuple[VisualSpan, ...]
    original_length: int
    original_visual_count: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def sequence_length(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def budget(self) -> int:
        return int(self.selected_visual_indices.numel())

    @property
    def retention_ratio(self) -> float:
        if self.original_visual_count == 0:
            return 1.0
        return self.budget / self.original_visual_count

    def as_model_kwargs(
        self,
        *,
        include_labels: bool = True,
        include_mm_token_type_ids: bool = True,
        use_cache: bool | None = None,
    ) -> dict[str, Any]:
        """Return batch-size-one keyword arguments accepted by Qwen3.5 forward."""

        result: dict[str, Any] = {
            "inputs_embeds": self.inputs_embeds.unsqueeze(0),
            "attention_mask": self.attention_mask.unsqueeze(0),
            # Qwen3.5 expects [4, batch, sequence] for explicit M-RoPE.
            "position_ids": self.position_ids.unsqueeze(1),
        }
        if include_labels and self.labels is not None:
            result["labels"] = self.labels.unsqueeze(0)
        if include_mm_token_type_ids and self.mm_token_type_ids is not None:
            result["mm_token_type_ids"] = self.mm_token_type_ids.unsqueeze(0)
        if use_cache is not None:
            result["use_cache"] = use_cache
        return result


@dataclass(frozen=True)
class BatchedQwenInputs:
    """Right-padded batch of shortened examples."""

    inputs_embeds: Any
    input_ids: Any
    position_ids: Any
    attention_mask: Any
    labels: Any | None
    mm_token_type_ids: Any | None
    items: tuple[ShortenedQwenInputs, ...]

    def as_model_kwargs(
        self,
        *,
        include_labels: bool = True,
        include_mm_token_type_ids: bool = True,
        use_cache: bool | None = None,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "inputs_embeds": self.inputs_embeds,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
        }
        if include_labels and self.labels is not None:
            result["labels"] = self.labels
        if include_mm_token_type_ids and self.mm_token_type_ids is not None:
            result["mm_token_type_ids"] = self.mm_token_type_ids
        if use_cache is not None:
            result["use_cache"] = use_cache
        return result


def collate_shortened(
    items: Sequence[ShortenedQwenInputs],
    *,
    pad_token_id: int = 0,
    label_pad_id: int = -100,
) -> BatchedQwenInputs:
    """Right-pad variable-budget examples without changing retained coordinates."""

    _require_torch()
    if not items:
        raise ValueError("Cannot collate an empty sequence")
    items = tuple(items)
    batch_size = len(items)
    maximum = max(item.sequence_length for item in items)
    hidden_size = int(items[0].inputs_embeds.shape[-1])
    embeds = items[0].inputs_embeds.new_zeros((batch_size, maximum, hidden_size))
    input_ids = items[0].input_ids.new_full((batch_size, maximum), int(pad_token_id))
    attention_mask = items[0].attention_mask.new_zeros((batch_size, maximum))
    position_ids = items[0].position_ids.new_zeros((4, batch_size, maximum))
    have_labels = any(item.labels is not None for item in items)
    have_mm = any(item.mm_token_type_ids is not None for item in items)
    if have_labels and not all(item.labels is not None for item in items):
        raise ValueError("Either every item must have labels or none may have labels")
    if have_mm and not all(item.mm_token_type_ids is not None for item in items):
        raise ValueError("Either every item must have mm_token_type_ids or none may have them")
    labels = (
        items[0].labels.new_full((batch_size, maximum), int(label_pad_id)) if have_labels else None
    )
    mm_token_type_ids = (
        items[0].mm_token_type_ids.new_zeros((batch_size, maximum)) if have_mm else None
    )
    for batch_index, item in enumerate(items):
        length = item.sequence_length
        if int(item.inputs_embeds.shape[-1]) != hidden_size:
            raise ValueError("All examples must share hidden_size")
        embeds[batch_index, :length] = item.inputs_embeds
        input_ids[batch_index, :length] = item.input_ids
        attention_mask[batch_index, :length] = item.attention_mask
        position_ids[:, batch_index, :length] = item.position_ids
        if labels is not None:
            labels[batch_index, :length] = item.labels
        if mm_token_type_ids is not None:
            mm_token_type_ids[batch_index, :length] = item.mm_token_type_ids
    return BatchedQwenInputs(
        inputs_embeds=embeds,
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attention_mask,
        labels=labels,
        mm_token_type_ids=mm_token_type_ids,
        items=items,
    )


def append_response_tokens(
    prompt: ShortenedQwenInputs,
    response_ids: Any,
    *,
    response_mask: Any | None = None,
    embedding: Callable[[Any], Any],
) -> ShortenedQwenInputs:
    """Append response tokens while continuing the prompt's explicit M-RoPE.

    Logits predicting response token zero begin at ``prompt.sequence_length - 1``.
    """

    torch = _require_torch()
    if prompt.sequence_length <= 0 or not bool(prompt.attention_mask[-1]):
        raise ValueError("The unpadded prompt must end in an attended token")
    response_ids = torch.as_tensor(
        response_ids, dtype=prompt.input_ids.dtype, device=prompt.input_ids.device
    ).reshape(-1)
    response_length = int(response_ids.numel())
    if response_length == 0:
        raise ValueError("response_ids cannot be empty")
    if response_mask is None:
        response_mask = prompt.attention_mask.new_ones(response_length)
    else:
        response_mask = torch.as_tensor(
            response_mask,
            dtype=prompt.attention_mask.dtype,
            device=prompt.attention_mask.device,
        ).reshape(-1)
        if int(response_mask.numel()) != response_length:
            raise ValueError("response_mask length must match response_ids")
        mask_values = response_mask.to(dtype=torch.bool).tolist()
        if mask_values != sorted(mask_values, reverse=True):
            raise ValueError("response_mask must be a contiguous valid prefix followed by padding")
    response_embeds = embedding(response_ids)
    if response_embeds.ndim == 3 and int(response_embeds.shape[0]) == 1:
        response_embeds = response_embeds.squeeze(0)
    if tuple(response_embeds.shape) != (response_length, int(prompt.inputs_embeds.shape[-1])):
        raise ValueError("embedding(response_ids) returned an incompatible shape")
    steps = torch.arange(
        1,
        response_length + 1,
        dtype=prompt.position_ids.dtype,
        device=prompt.position_ids.device,
    )
    response_positions = prompt.position_ids[:, -1:] + steps.unsqueeze(0)
    response_mm = None
    if prompt.mm_token_type_ids is not None:
        response_mm = prompt.mm_token_type_ids.new_zeros(response_length)
    return ShortenedQwenInputs(
        inputs_embeds=torch.cat(
            [
                prompt.inputs_embeds,
                response_embeds.to(
                    device=prompt.inputs_embeds.device, dtype=prompt.inputs_embeds.dtype
                ),
            ],
            dim=0,
        ),
        input_ids=torch.cat([prompt.input_ids, response_ids], dim=0),
        position_ids=torch.cat([prompt.position_ids, response_positions], dim=-1),
        attention_mask=torch.cat([prompt.attention_mask, response_mask], dim=0),
        labels=None,
        mm_token_type_ids=(
            torch.cat([prompt.mm_token_type_ids, response_mm], dim=0)
            if response_mm is not None
            else None
        ),
        selected_visual_indices=prompt.selected_visual_indices,
        ranked_visual_indices=prompt.ranked_visual_indices,
        keep_indices=prompt.keep_indices,
        visual_position_indices=prompt.visual_position_indices,
        visual_spans=prompt.visual_spans,
        original_visual_spans=prompt.original_visual_spans,
        original_length=prompt.original_length,
        original_visual_count=prompt.original_visual_count,
        metadata={
            **prompt.metadata,
            "prompt_sequence_length": prompt.sequence_length,
            "response_length": response_length,
        },
    )


class QwenSequenceBuilder:
    """Build shortened Qwen3.5 embedding streams from cached tensors."""

    def __init__(
        self,
        embedding: Callable[[Any], Any],
        *,
        minimum_tokens: int = 1,
        rounding_multiple: int = 1,
    ) -> None:
        if not callable(embedding):
            raise TypeError("embedding must be callable")
        if minimum_tokens < 0:
            raise ValueError("minimum_tokens must be non-negative")
        if rounding_multiple <= 0:
            raise ValueError("rounding_multiple must be positive")
        self.embedding = embedding
        self.minimum_tokens = int(minimum_tokens)
        self.rounding_multiple = int(rounding_multiple)

    def build(
        self,
        *,
        input_ids: Any,
        position_ids: Any,
        visual_features: Any,
        text_embeddings: Any | None = None,
        visual_spans: Sequence[Any] | None = None,
        visual_token_indices: Any | None = None,
        rank_order: Any | None = None,
        selected_indices: Any | None = None,
        budget: int | None = None,
        retention_ratio: float | None = None,
        labels: Any | None = None,
        attention_mask: Any | None = None,
        mm_token_type_ids: Any | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ShortenedQwenInputs:
        """Keep a rank-order prefix (or explicit ``selected_indices``) of visual tokens."""

        torch = _require_torch()
        input_ids = torch.as_tensor(input_ids)
        if input_ids.ndim != 1:
            raise ValueError("input_ids must be an unbatched [L] tensor")
        device = input_ids.device
        length = int(input_ids.shape[0])
        position_ids = torch.as_tensor(position_ids, device=device)
        if tuple(position_ids.shape) != (4, length):
            raise ValueError(f"position_ids must have shape [4,{length}]")
        source_attention = (
            torch.ones(length, dtype=torch.long, device=device)
            if attention_mask is None
            else torch.as_tensor(attention_mask, device=device)
        )
        if tuple(source_attention.shape) != (length,):
            raise ValueError("attention_mask must be [L]")
        expected_causal = source_attention.to(dtype=torch.long).cumsum(dim=0) - 1
        expected_causal = expected_causal.masked_fill(source_attention == 0, 0)
        if not torch.equal(position_ids[0], expected_causal.to(dtype=position_ids.dtype)):
            raise ValueError(
                "position_ids row 0 must equal attention_mask.cumsum(-1)-1 (padding positions 0)"
            )

        spans = _coerce_spans(visual_spans)
        if not spans:
            if visual_token_indices is None:
                raise ValueError("Set visual_spans or visual_token_indices")
            spans = spans_from_indices(visual_token_indices)
        if spans and spans[-1].end > length:
            raise ValueError("A visual span extends beyond input_ids")
        visual_positions = _span_positions(spans, device=device)
        if visual_token_indices is not None:
            explicit_positions = torch.as_tensor(
                visual_token_indices, dtype=torch.long, device=device
            ).reshape(-1)
            if not torch.equal(explicit_positions, visual_positions):
                raise ValueError("visual_token_indices and visual_spans disagree")

        chunks = _feature_chunks(visual_features, spans)
        if chunks:
            full_features = torch.cat([chunk.to(device=device) for chunk in chunks], dim=0)
        else:
            source = torch.as_tensor(visual_features, device=device)
            if source.ndim != 2 or int(source.shape[0]) != 0:
                raise ValueError("Text-only visual_features must be [0, hidden_size]")
            full_features = source
        visual_count = int(full_features.shape[0])
        if visual_count != int(visual_positions.numel()):
            raise ValueError("Visual feature count does not match placeholder positions")

        if selected_indices is not None:
            if budget is not None or retention_ratio is not None:
                raise ValueError("selected_indices cannot be combined with budget/retention_ratio")
            ranked_selected = torch.as_tensor(
                selected_indices, dtype=torch.long, device=device
            ).reshape(-1)
            if int(ranked_selected.numel()) < min(self.minimum_tokens, visual_count):
                raise ValueError("selected_indices violates minimum_tokens")
        else:
            selected_budget = resolve_budget(
                visual_count,
                budget=budget,
                retention_ratio=retention_ratio,
                minimum_tokens=self.minimum_tokens,
                rounding_multiple=self.rounding_multiple,
            )
            if rank_order is None:
                order = torch.arange(visual_count, dtype=torch.long, device=device)
            else:
                order = torch.as_tensor(rank_order, dtype=torch.long, device=device).reshape(-1)
                if int(order.numel()) != visual_count or sorted(order.tolist()) != list(
                    range(visual_count)
                ):
                    raise ValueError("rank_order must be a permutation of visual-token indices")
            ranked_selected = order[:selected_budget]
        if int(ranked_selected.numel()) and (
            int(ranked_selected.amin()) < 0
            or int(ranked_selected.amax()) >= visual_count
            or int(torch.unique(ranked_selected).numel()) != int(ranked_selected.numel())
        ):
            raise ValueError("selected_indices must be unique values in [0, N)")
        # Retained visual tokens return to their original sequence order.
        selected = torch.sort(ranked_selected).values

        keep_mask = torch.ones(length, dtype=torch.bool, device=device)
        keep_mask[visual_positions] = False
        if int(selected.numel()):
            kept_visual_original_positions = visual_positions.index_select(0, selected)
            keep_mask[kept_visual_original_positions] = True
        else:
            kept_visual_original_positions = visual_positions[:0]
        keep_indices = torch.nonzero(keep_mask, as_tuple=False).flatten()
        shortened_ids = input_ids.index_select(0, keep_indices)
        shortened_positions = position_ids.index_select(-1, keep_indices).clone()

        shortened_attention = source_attention.index_select(0, keep_indices)
        # Row 0 is the causal position used to build attention masks and follows the
        # physical shortened stream. Rows 1:4 feed M-RoPE and keep the gathered
        # original T/H/W values, including offsets of text after a visual span.
        causal_positions = shortened_attention.to(dtype=torch.long).cumsum(dim=0) - 1
        causal_positions = causal_positions.masked_fill(shortened_attention == 0, 0)
        shortened_positions[0] = causal_positions.to(dtype=shortened_positions.dtype)

        def shorten_optional(value: Any | None, name: str) -> Any | None:
            if value is None:
                return None
            tensor = torch.as_tensor(value, device=device)
            if tuple(tensor.shape) != (length,):
                raise ValueError(f"{name} must be [L]")
            return tensor.index_select(0, keep_indices)

        shortened_labels = shorten_optional(labels, "labels")
        shortened_mm = shorten_optional(mm_token_type_ids, "mm_token_type_ids")

        inverse_positions = torch.full((length,), -1, dtype=torch.long, device=device)
        inverse_positions[keep_indices] = torch.arange(
            int(keep_indices.numel()), dtype=torch.long, device=device
        )
        text_mask = torch.ones(length, dtype=torch.bool, device=device)
        text_mask[visual_positions] = False
        text_positions = torch.nonzero(text_mask, as_tuple=False).flatten()
        if text_embeddings is None:
            embeds = self.embedding(shortened_ids)
            if embeds.ndim == 3 and int(embeds.shape[0]) == 1:
                embeds = embeds.squeeze(0)
            if embeds.ndim != 2 or int(embeds.shape[0]) != int(shortened_ids.numel()):
                raise ValueError("embedding(input_ids) must return [L, hidden_size]")
        else:
            cached_text = torch.as_tensor(text_embeddings, device=device)
            expected_shape = (int(text_positions.numel()), int(full_features.shape[1]))
            if tuple(cached_text.shape) != expected_shape:
                raise ValueError(
                    "text_embeddings must contain every non-visual token in original order "
                    f"with shape {expected_shape}"
                )
            output_text_positions = inverse_positions.index_select(0, text_positions)
            if bool((output_text_positions < 0).any()):
                raise RuntimeError("Compression unexpectedly removed a non-visual token")
            embeds = cached_text.new_empty(
                (int(shortened_ids.numel()), int(cached_text.shape[1]))
            )
            embeds.index_copy_(0, output_text_positions, cached_text)
        if int(full_features.shape[1]) != int(embeds.shape[1]):
            raise ValueError(
                "Cached projected visual hidden size does not match decoder token embeddings"
            )

        output_visual_positions = inverse_positions.index_select(0, kept_visual_original_positions)
        if int(selected.numel()):
            selected_features = full_features.index_select(0, selected).to(
                device=embeds.device, dtype=embeds.dtype
            )
            embeds = embeds.index_copy(
                0, output_visual_positions.to(device=embeds.device), selected_features
            )

        shortened_spans: list[VisualSpan] = []
        global_offset = 0
        for span in spans:
            local_mask = (selected >= global_offset) & (selected < global_offset + span.length)
            selected_in_span = selected[local_mask]
            if int(selected_in_span.numel()):
                original_start = visual_positions[int(selected_in_span[0])]
                new_start = int(inverse_positions[original_start].item())
                shortened_spans.append(VisualSpan(new_start, new_start + int(selected_in_span.numel())))
            global_offset += span.length

        return ShortenedQwenInputs(
            inputs_embeds=embeds,
            input_ids=shortened_ids,
            position_ids=shortened_positions,
            attention_mask=shortened_attention,
            labels=shortened_labels,
            mm_token_type_ids=shortened_mm,
            selected_visual_indices=selected,
            ranked_visual_indices=ranked_selected,
            keep_indices=keep_indices,
            visual_position_indices=output_visual_positions,
            visual_spans=tuple(shortened_spans),
            original_visual_spans=spans,
            original_length=length,
            original_visual_count=visual_count,
            metadata=dict(metadata or {}),
        )


def _record_value(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


_SEQUENCE_FIELDS = (
    "input_ids",
    "position_ids",
    "visual_spans",
    "text_embeddings",
    "visual_token_indices",
    "rank_order",
    "labels",
    "attention_mask",
    "mm_token_type_ids",
    "metadata",
)


class QwenCompressedModel:
    """Parameter-free wrapper that scores full, compressed and degraded evidence views.

    The wrapped Hugging Face/PEFT/DDP model remains the trainable object. Visual
    selection uses the cached nested rank order, so every budget retains a prefix of
    the same ordering.
    """

    def __init__(
        self,
        model: Any,
        *,
        minimum_tokens: int = 1,
        rounding_multiple: int = 1,
        degraded_feature_resolver: Mapping[str, Any] | Callable[[str], Any] | None = None,
    ) -> None:
        self.model = model
        parameter_owner = getattr(model, "module", model)
        try:
            embedding = parameter_owner.get_input_embeddings()
        except AttributeError as error:
            raise TypeError("model must expose get_input_embeddings()") from error
        self.sequence_builder = QwenSequenceBuilder(
            embedding, minimum_tokens=minimum_tokens, rounding_multiple=rounding_multiple
        )
        self.degraded_feature_resolver = degraded_feature_resolver

    @property
    def embedding(self) -> Callable[[Any], Any]:
        return self.sequence_builder.embedding

    def _degraded_features(self, record: Any) -> Any:
        key = _record_value(record, "degraded_feature_key")
        if key is None:
            raise KeyError("Record has no degraded_feature_key")
        resolver = self.degraded_feature_resolver
        if resolver is None:
            raise KeyError(f"No resolver configured for degraded feature key {key!r}")
        return resolver(key) if callable(resolver) else resolver[key]

    def build(
        self,
        record: Any,
        *,
        degraded: bool = False,
        budget: int | None = None,
        retention_ratio: float | None = None,
        selected_indices: Any | None = None,
    ) -> ShortenedQwenInputs:
        """Build one shortened prompt from a cache record.

        ``degraded=True`` swaps in the content-neutral visual features of the same
        image grid while keeping every token, index and position unchanged.
        """

        tensors = {name: _record_value(record, name) for name in _SEQUENCE_FIELDS}
        visual_features = (
            self._degraded_features(record) if degraded else _record_value(record, "visual_features")
        )
        if visual_features is None:
            raise ValueError("visual_features are required")
        missing = [name for name in ("input_ids", "position_ids") if tensors.get(name) is None]
        if missing:
            raise ValueError(f"Missing required sequence tensors: {missing}")
        accepted = {
            name: value
            for name, value in tensors.items()
            if value is not None or name in {"visual_spans", "visual_token_indices"}
        }
        return self.sequence_builder.build(
            **accepted,
            visual_features=visual_features,
            budget=budget,
            retention_ratio=retention_ratio,
            selected_indices=selected_indices,
        )

    def response_logits(
        self,
        records: Sequence[Any],
        response_ids: Any,
        response_mask: Any,
        *,
        selected_indices: Sequence[Any] | None = None,
        degraded: bool = False,
    ) -> Any:
        """Return ``[B, T, V]`` logits predicting each response token.

        ``selected_indices=None`` scores the full-evidence view; otherwise each example
        keeps exactly the given original visual indices (the student's retained set).
        """

        torch = _require_torch()
        response_ids = torch.as_tensor(response_ids)
        response_mask = torch.as_tensor(response_mask)
        if response_ids.ndim != 2 or response_mask.shape != response_ids.shape:
            raise ValueError("response_ids/response_mask must be matching [B,T] tensors")
        if int(response_ids.shape[0]) != len(records):
            raise ValueError("Response batch size does not match records")
        if selected_indices is not None and len(selected_indices) != len(records):
            raise ValueError("selected_indices must contain one entry per record")
        prompts: list[ShortenedQwenInputs] = []
        conditioned: list[ShortenedQwenInputs] = []
        for index, record in enumerate(records):
            chosen = None if selected_indices is None else selected_indices[index]
            prompt = self.build(
                record,
                degraded=degraded,
                selected_indices=chosen,
                retention_ratio=None if chosen is not None else 1.0,
            )
            prompts.append(prompt)
            conditioned.append(
                append_response_tokens(
                    prompt,
                    response_ids[index],
                    response_mask=response_mask[index],
                    embedding=self.embedding,
                )
            )
        padded = collate_shortened(conditioned)
        response_length = int(response_ids.shape[1])
        forward_kwargs: dict[str, Any] = {}
        if len(conditioned) == 1:
            # Project only response positions through the large vocabulary head.
            forward_kwargs["logits_to_keep"] = response_length + 1
        outputs = self.model(
            **padded.as_model_kwargs(include_labels=False, use_cache=False), **forward_kwargs
        )
        logits = outputs["logits"] if isinstance(outputs, Mapping) else getattr(outputs, "logits")
        if logits is None or logits.ndim != 3:
            raise TypeError("Wrapped model output does not expose [B,L,V] logits")
        if len(conditioned) == 1 and int(logits.shape[1]) == response_length + 1:
            aligned = [logits[0, :response_length]]
        else:
            aligned = [
                logits[index, prompt.sequence_length - 1 : prompt.sequence_length - 1 + response_length]
                for index, prompt in enumerate(prompts)
            ]
        return torch.stack(aligned, dim=0)


__all__ = [
    "BatchedQwenInputs",
    "QwenCompressedModel",
    "QwenSequenceBuilder",
    "ShortenedQwenInputs",
    "VisualSpan",
    "append_response_tokens",
    "collate_shortened",
    "resolve_budget",
    "spans_from_indices",
]
