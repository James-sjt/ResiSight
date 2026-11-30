"""Question-to-image relevance read from frozen Qwen3.5 full-attention layers.

The relevance prompt contains only the question, optional context and answer
choices (no instructions or answers). One frozen forward pass renders it after the
image; forward-pre hooks on selected full-attention decoder blocks reconstruct the
attention that visually grounded query words pay to each visual token. Visual keys
of one image share a single RoPE rotation ("equi-position" scoring) so the score
does not favour tokens that sit close to the text. An entropy-based confidence
scales the min-max normalized relevance, so flat relevance contributes little to
the ranking.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

_STOPWORDS = frozenset(
    """
    a an and are as at be been being but by can could did do does doing for from had has
    have having he her hers herself him himself his i if in into is it its itself may me
    might mine more most must my myself no nor not of on once only or other ought our ours
    ourselves out own same she should so some such than that the their theirs them themselves
    then there these they this those through to too up us very was we were what whatever when
    whenever where wherever whether which while who whoever whom whose why will with would you
    your yours yourself yourselves s t
    """.split()
)
_GENERIC_QUESTION_WORDS = frozenset(
    """
    according answer answers best choose choice choices describe described describing determine
    displayed explain figure following identify image images indicate likely look looking option
    options photo photograph picture pictures please scene select shown showing statement statements
    tell visible
    """.split()
)
_ABSTRACT_WORDS = frozenset(
    """
    cause causes concept concepts conclusion conclusions effect effects idea ideas importance
    important inference inferences intention intentions likelihood meaning meanings matter matters
    possibility possibilities probability probabilities purpose purposes reason reasons reasoning
    significance significant value values
    """.split()
)
_GENERIC_ACTION_WORDS = frozenset(
    """
    appear appears appeared appearing happen happens happened happening use uses used using
    """.split()
)
_VISUAL_RELATION_WORDS = frozenset(
    "above across around behind below beneath beside between inside left near next outside over "
    "right under underneath".split()
)
_WORD_PATTERN = re.compile(r"[A-Za-z0-9]+(?:[-'’][A-Za-z0-9]+)*")


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - runtime dependency
        raise RuntimeError("Prompt-relevance scoring requires torch") from error
    return torch


# --------------------------------------------------------------------------- text side


def relevance_text(question: Any, context: Any, choices: Sequence[Any]) -> str:
    """Return question + optional context + choices, one per line, and nothing else."""

    question = str(question or "").strip()
    if not question:
        raise ValueError("Prompt relevance requires a question")
    context = str(context or "").strip()
    rendered_choices = [str(choice).strip() for choice in choices or () if str(choice).strip()]
    if not rendered_choices:
        raise ValueError("Prompt relevance requires answer choices")
    return "\n".join((question, *((context,) if context else ()), *rendered_choices))


def visually_grounded_word_spans(text: str) -> tuple[tuple[str, int, int], ...]:
    """Select image-localizable content words with their character spans."""

    selected: list[tuple[str, int, int]] = []
    excluded = _STOPWORDS | _GENERIC_QUESTION_WORDS | _ABSTRACT_WORDS | _GENERIC_ACTION_WORDS
    for match in _WORD_PATTERN.finditer(text):
        word = match.group(0)
        start, end = match.span()
        normalized = word.casefold()
        if normalized.endswith(("'s", "’s")) and len(normalized) > 2:
            word = word[:-2]
            normalized = normalized[:-2]
            end -= 2
        if normalized in _VISUAL_RELATION_WORDS or normalized not in excluded:
            selected.append((word, start, end))
    return tuple(selected)


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=False)
    values = encoded["input_ids"]
    if hasattr(values, "tolist"):
        values = values.tolist()
    if values and isinstance(values[0], (list, tuple)):
        if len(values) != 1:
            raise ValueError("Expected one tokenized relevance prompt")
        values = values[0]
    result = [int(value) for value in values]
    if not result:
        raise ValueError("The relevance prompt tokenized to an empty sequence")
    return result


def relevance_prompt_positions(
    tokenizer: Any, text: str, batch: Mapping[str, Any], *, visual_positions: Sequence[int]
) -> tuple[int, ...]:
    """Locate the relevance text inside Qwen's rendered multimodal sequence."""

    prompt_ids = _token_ids(tokenizer, text)
    input_ids, attention_mask, mm_types = (
        batch["input_ids"], batch["attention_mask"], batch["mm_token_type_ids"]
    )
    if getattr(input_ids, "ndim", None) != 2 or int(input_ids.shape[0]) != 1:
        raise ValueError("Prompt relevance requires processor input_ids shape [1,L]")
    sequence = [int(value) for value in input_ids[0].detach().cpu().tolist()]
    attended = [bool(value) for value in attention_mask[0].detach().cpu().tolist()]
    modalities = [int(value) for value in mm_types[0].detach().cpu().tolist()]
    last_visual = max(int(value) for value in visual_positions)
    width = len(prompt_ids)
    candidates: list[tuple[int, ...]] = []
    for start in range(0, len(sequence) - width + 1):
        end = start + width
        if start <= last_visual or sequence[start:end] != prompt_ids:
            continue
        if all(attended[position] and modalities[position] == 0 for position in range(start, end)):
            candidates.append(tuple(range(start, end)))
    if len(candidates) != 1:
        raise RuntimeError(
            "Could not uniquely align the relevance prompt after the visual tokens; "
            f"found {len(candidates)} matches"
        )
    return candidates[0]


def grounded_query_positions(
    tokenizer: Any, text: str, *, aligned_prompt_positions: Sequence[int]
) -> tuple[int, ...]:
    """Map visually grounded words to the Qwen token positions that query the image."""

    word_spans = visually_grounded_word_spans(text)
    encoded = tokenizer(
        text, add_special_tokens=False, return_attention_mask=False, return_offsets_mapping=True
    )
    if "offset_mapping" not in encoded:
        raise RuntimeError("Prompt relevance requires tokenizer character-offset mappings")
    token_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    if hasattr(offsets, "tolist"):
        offsets = offsets.tolist()
    if token_ids and isinstance(token_ids[0], (list, tuple)):
        token_ids, offsets = token_ids[0], offsets[0]
    offsets = [(int(start), int(end)) for start, end in offsets]
    if len(token_ids) != len(offsets) or len(token_ids) != len(aligned_prompt_positions):
        raise RuntimeError("Relevance token IDs, offsets and aligned positions disagree")
    local_indices = tuple(
        index
        for index, (start, end) in enumerate(offsets)
        if end > start
        and any(start < word_end and end > word_start for _, word_start, word_end in word_spans)
    )
    if len(local_indices) < 2:
        raise ValueError("Prompt relevance requires at least two visually grounded query tokens")
    return tuple(int(aligned_prompt_positions[index]) for index in local_indices)


# ------------------------------------------------------------------- attention side


def language_model_from_qwen(model: Any) -> Any:
    """Resolve the decoder stack through native, PEFT or DDP wrappers."""

    pending = deque([model])
    visited: set[int] = set()
    while pending:
        current = pending.popleft()
        if current is None or id(current) in visited:
            continue
        visited.add(id(current))
        candidate = getattr(current, "language_model", None)
        if candidate is not None and hasattr(candidate, "layers"):
            return candidate
        for name in ("module", "base_model", "model"):
            wrapped = getattr(current, name, None)
            if wrapped is not None and id(wrapped) not in visited:
                pending.append(wrapped)
    raise RuntimeError("Qwen model does not expose a language model with decoder layers")


def multimodal_model_from_qwen(model: Any) -> Any:
    """Return Qwen's multimodal base model (no vocabulary head)."""

    for candidate in (
        getattr(model, "model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        model,
    ):
        if candidate is not None and hasattr(candidate, "language_model") and hasattr(
            candidate, "get_image_features"
        ):
            return candidate
    raise RuntimeError("Qwen model does not expose a compatible multimodal base model")


def full_attention_layer_indices(language_model: Any) -> tuple[int, ...]:
    """Indices of Qwen3.5 decoder blocks with softmax (not linear) attention."""

    indices = tuple(
        index
        for index, layer in enumerate(getattr(language_model, "layers", ()))
        if getattr(layer, "block_type", None) == "full_attention"
        and hasattr(getattr(layer, "self_attn", None), "q_proj")
    )
    if not indices:
        raise RuntimeError("Qwen language model has no compatible full-attention layers")
    return indices


def _rotate_half(values: Any) -> Any:
    first, second = values[..., : values.shape[-1] // 2], values[..., values.shape[-1] // 2 :]
    return _require_torch().cat((-second, first), dim=-1)


def _apply_text_rope(query: Any, key: Any, *, cosine: Any, sine: Any) -> tuple[Any, Any]:
    """Mirror Qwen3.5's partial text RoPE for ``[batch, heads, length, dim]``."""

    torch = _require_torch()
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    rotary_dim = int(cosine.shape[-1])
    query_rot, query_pass = query[..., :rotary_dim], query[..., rotary_dim:]
    key_rot, key_pass = key[..., :rotary_dim], key[..., rotary_dim:]
    return (
        torch.cat(((query_rot * cosine) + (_rotate_half(query_rot) * sine), query_pass), dim=-1),
        torch.cat(((key_rot * cosine) + (_rotate_half(key_rot) * sine), key_pass), dim=-1),
    )


def _apply_text_rope_to_values(values: Any, *, cosine: Any, sine: Any) -> Any:
    torch = _require_torch()
    cosine = cosine.unsqueeze(1)
    sine = sine.unsqueeze(1)
    rotary_dim = int(cosine.shape[-1])
    rotated, passthrough = values[..., :rotary_dim], values[..., rotary_dim:]
    return torch.cat(((rotated * cosine) + (_rotate_half(rotated) * sine), passthrough), dim=-1)


def _repeat_kv(key: Any, groups: int) -> Any:
    if groups <= 0:
        raise ValueError("Qwen full-attention key/value group count must be positive")
    return key if groups == 1 else key.repeat_interleave(groups, dim=1)


def _contiguous_position_groups(positions: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Split ordered visual positions into contiguous image groups."""

    values = tuple(int(value) for value in positions)
    if not values:
        return ()
    if any(right <= left for left, right in zip(values, values[1:])):
        raise ValueError("visual_positions must be strictly increasing and unique")
    groups: list[list[int]] = [[values[0]]]
    for value in values[1:]:
        if value != groups[-1][-1] + 1:
            groups.append([])
        groups[-1].append(value)
    return tuple(tuple(group) for group in groups)


class FullAttentionPromptRelevanceCollector:
    """Capture mean prompt-query attention received by visual keys at chosen layers.

    For layer ``l`` the native score of visual token ``i`` is
    ``mean_{head, query} A_l[head, query, i]``. The equi-position score recomputes
    the visual-key logits with every key of one image rotated at the position of
    that image's last visual token, leaving queries, hidden states and the causal
    mask untouched. Scores are averaged over the selected layers.
    """

    def __init__(
        self,
        language_model: Any,
        *,
        prompt_positions: Sequence[int],
        visual_positions: Sequence[int],
        layer_indices: Sequence[int],
    ) -> None:
        self.language_model = language_model
        self.prompt_positions = tuple(int(value) for value in prompt_positions)
        self.visual_positions = tuple(int(value) for value in visual_positions)
        self.layer_indices = tuple(sorted(set(int(value) for value in layer_indices)))
        if not self.prompt_positions or not self.visual_positions or not self.layer_indices:
            raise ValueError("Prompt positions, visual positions and layers must be non-empty")
        self.visual_position_groups = _contiguous_position_groups(self.visual_positions)
        self._handles: list[Any] = []
        self._native_layer_scores: dict[int, Any] = {}
        self._equi_layer_scores: dict[int, Any] = {}

    def __enter__(self) -> FullAttentionPromptRelevanceCollector:
        available = set(full_attention_layer_indices(self.language_model))
        invalid = [index for index in self.layer_indices if index not in available]
        if invalid:
            raise ValueError(
                f"Prompt relevance requires full-attention layers; invalid {invalid}, "
                f"available {sorted(available)}"
            )
        layers = list(self.language_model.layers)
        for index in self.layer_indices:
            self._handles.append(
                layers[index].self_attn.register_forward_pre_hook(
                    self._capture_for_layer(index), with_kwargs=True
                )
            )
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
        hidden_states = kwargs.get("hidden_states", args[0] if args else None)
        if hidden_states is None:
            raise RuntimeError("Qwen full-attention hook received no hidden states")
        position_embeddings = kwargs.get("position_embeddings")
        if not isinstance(position_embeddings, tuple) or len(position_embeddings) != 2:
            raise RuntimeError("Qwen full-attention hook is missing rotary position embeddings")
        if getattr(hidden_states, "ndim", None) != 3 or int(hidden_states.shape[0]) != 1:
            raise RuntimeError("Prompt relevance requires one unpadded Qwen example")
        sequence_length = int(hidden_states.shape[1])
        if any(not 0 <= position < sequence_length
               for position in (*self.prompt_positions, *self.visual_positions)):
            raise RuntimeError("Prompt/visual positions fall outside the sequence")
        if min(self.prompt_positions) <= max(self.visual_positions):
            raise RuntimeError("Prompt queries must follow all visual keys")

        input_shape = hidden_states.shape[:-1]
        head_dim = int(module.head_dim)
        hidden_shape = (*input_shape, -1, head_dim)
        query_states, _gate = torch.chunk(
            module.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2), 2, dim=-1
        )
        query_unrotated = module.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_unrotated = module.k_norm(module.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        query_states, key_states = _apply_text_rope(
            query_unrotated, key_unrotated, cosine=position_embeddings[0], sine=position_embeddings[1]
        )
        key_states = _repeat_kv(key_states, int(module.num_key_value_groups))

        prompt = torch.tensor(self.prompt_positions, device=hidden_states.device, dtype=torch.long)
        visual = torch.tensor(self.visual_positions, device=hidden_states.device, dtype=torch.long)
        prompt_queries = query_states.index_select(2, prompt).float()
        scale = float(getattr(module, "scaling", head_dim**-0.5))
        native_logits = torch.matmul(prompt_queries, key_states.float().transpose(2, 3)) * scale

        equi_logits = native_logits.clone()
        cosine, sine = position_embeddings
        for group in self.visual_position_groups:
            group_positions = torch.tensor(group, device=hidden_states.device, dtype=torch.long)
            anchor = torch.tensor([group[-1]], device=hidden_states.device, dtype=torch.long)
            group_keys = key_unrotated.index_select(2, group_positions)
            equi_keys = _apply_text_rope_to_values(
                group_keys,
                cosine=cosine.index_select(1, anchor).expand(-1, len(group), -1),
                sine=sine.index_select(1, anchor).expand(-1, len(group), -1),
            )
            equi_keys = _repeat_kv(equi_keys, int(module.num_key_value_groups))
            group_logits = torch.matmul(prompt_queries, equi_keys.float().transpose(2, 3)) * scale
            equi_logits.index_copy_(-1, group_positions, group_logits)

        mask = kwargs.get("attention_mask")
        native_logits = self._apply_causal_mask(native_logits, mask, prompt, sequence_length)
        equi_logits = self._apply_causal_mask(equi_logits, mask, prompt, sequence_length)
        native_probabilities = torch.softmax(native_logits, dim=-1, dtype=torch.float32)
        equi_probabilities = torch.softmax(equi_logits, dim=-1, dtype=torch.float32)
        if layer_index in self._native_layer_scores:
            raise RuntimeError("A full-attention layer was captured more than once")
        self._native_layer_scores[layer_index] = native_probabilities.index_select(-1, visual).mean(
            dim=(0, 1, 2)
        ).detach()
        self._equi_layer_scores[layer_index] = equi_probabilities.index_select(-1, visual).mean(
            dim=(0, 1, 2)
        ).detach()

    @staticmethod
    def _apply_causal_mask(logits: Any, attention_mask: Any | None, prompt_positions: Any,
                           sequence_length: int) -> Any:
        torch = _require_torch()
        if attention_mask is not None and getattr(attention_mask, "ndim", None) == 4:
            if int(attention_mask.shape[0]) != 1 or int(attention_mask.shape[-1]) != sequence_length:
                raise RuntimeError("Qwen full-attention mask has an incompatible sequence shape")
            selected = attention_mask.index_select(2, prompt_positions)
            if selected.dtype == torch.bool:
                return logits.masked_fill(~selected, -torch.inf)
            return logits + selected.to(dtype=logits.dtype)
        key_positions = torch.arange(sequence_length, device=logits.device)
        causal = key_positions.unsqueeze(0) <= prompt_positions.unsqueeze(1)
        if attention_mask is not None:
            if getattr(attention_mask, "ndim", None) != 2 or int(attention_mask.shape[0]) != 1:
                raise RuntimeError("Qwen attention mask must be [1,L] or materialized [1,1,L,L]")
            causal = causal & attention_mask[0].to(dtype=torch.bool).unsqueeze(0)
        return logits.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -torch.inf)

    def _mean_scores(self, values_by_layer: dict[int, Any]) -> Any:
        missing = [index for index in self.layer_indices if index not in values_by_layer]
        if missing:
            raise RuntimeError(f"Selected Qwen full-attention layers were not captured: {missing}")
        values = [values_by_layer[index] for index in self.layer_indices]
        return sum(values) / float(len(values))

    def native_scores(self) -> Any:
        return self._mean_scores(self._native_layer_scores)

    def equi_position_scores(self) -> Any:
        return self._mean_scores(self._equi_layer_scores)


# ---------------------------------------------------------------------- normalization


@dataclass(frozen=True)
class PromptRelevanceScores:
    raw: Any
    probabilities: Any
    normalized_entropy: Any
    confidence: Any
    normalized: Any
    effective: Any


def entropy_confidence(raw: Any, *, temperature: float, eps: float = 1e-12) -> tuple[Any, Any, Any]:
    """Return softmax probabilities, normalized entropy and ``1 - H / log N``."""

    torch = _require_torch()
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("relevance_temperature must be finite and positive")
    values = torch.as_tensor(raw).detach().float().reshape(-1)
    if int(values.numel()) == 0 or not bool(torch.isfinite(values).all()):
        raise ValueError("Raw relevance must be finite and non-empty")
    probabilities = torch.softmax((values - values.amax()) / float(temperature), dim=0,
                                  dtype=torch.float32)
    if int(values.numel()) == 1:
        normalized_entropy = probabilities.new_zeros(())
    else:
        entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum()
        normalized_entropy = (entropy / math.log(int(values.numel()))).clamp(0.0, 1.0)
    confidence = (1.0 - normalized_entropy).clamp(0.0, 1.0)
    return probabilities, normalized_entropy, confidence


def normalize_minmax(values: Any, *, epsilon: float) -> Any:
    """``(x - min) / (max - min + eps)``; a flat vector maps to zero."""

    torch = _require_torch()
    values = values.detach().float()
    if values.ndim != 1 or int(values.numel()) == 0 or not bool(torch.isfinite(values).all()):
        raise ValueError("Prompt-relevance scores must be a finite non-empty vector")
    lower = values.amin()
    width = values.amax() - lower
    if bool(width <= epsilon):
        return torch.zeros_like(values)
    return (values - lower) / (width + epsilon)


def compute_prompt_relevance(
    model: Any,
    tokenizer: Any,
    batch: Mapping[str, Any],
    *,
    text: str,
    visual_positions: Sequence[int],
    layers: Sequence[int],
    native_position_bias_weight: float,
    relevance_temperature: float,
    normalization_epsilon: float,
) -> PromptRelevanceScores:
    """Score every visual token against the relevance prompt rendered in ``batch``."""

    torch = _require_torch()
    if not 0.0 <= native_position_bias_weight <= 1.0:
        raise ValueError("native_position_bias_weight must be in [0, 1]")
    aligned = relevance_prompt_positions(tokenizer, text, batch, visual_positions=visual_positions)
    queries = grounded_query_positions(tokenizer, text, aligned_prompt_positions=aligned)
    language_model = language_model_from_qwen(model)
    available = full_attention_layer_indices(language_model)
    selected = tuple(sorted(set(int(value) for value in layers)))
    if not selected or any(index not in available for index in selected):
        raise ValueError(f"Relevance layers {list(selected)} must be full-attention layers {list(available)}")
    with FullAttentionPromptRelevanceCollector(
        language_model, prompt_positions=queries, visual_positions=visual_positions,
        layer_indices=selected,
    ) as collector:
        with torch.inference_mode():
            multimodal_model_from_qwen(model)(**batch, use_cache=False)
    native, equi = collector.native_scores(), collector.equi_position_scores()
    if native_position_bias_weight == 0.0:
        raw = equi
    elif native_position_bias_weight == 1.0:
        raw = native
    else:
        raw = native_position_bias_weight * native + (1.0 - native_position_bias_weight) * equi
    probabilities, normalized_entropy, confidence = entropy_confidence(
        raw, temperature=relevance_temperature
    )
    normalized = normalize_minmax(raw, epsilon=normalization_epsilon)
    return PromptRelevanceScores(
        raw=raw,
        probabilities=probabilities,
        normalized_entropy=normalized_entropy,
        confidence=confidence,
        normalized=normalized,
        effective=confidence * normalized,
    )


__all__ = [
    "FullAttentionPromptRelevanceCollector",
    "PromptRelevanceScores",
    "compute_prompt_relevance",
    "entropy_confidence",
    "language_model_from_qwen",
    "multimodal_model_from_qwen",
    "normalize_minmax",
    "relevance_text",
    "visually_grounded_word_spans",
]
