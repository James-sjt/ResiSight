"""On-policy student rollout from a compressed prompt.

Decoding runs manually from ``inputs_embeds`` with explicit M-RoPE positions:
``generate`` would rebuild multimodal placeholders after the visual stream has been
shortened. Each step reuses the decoder KV cache. The rollout is greedy, stops at
the assistant-end token (which is kept) or at the response cap, and never inserts
tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from ..model.sequence import ShortenedQwenInputs, append_response_tokens


def greedy_response(
    model: Any,
    prompt: ShortenedQwenInputs,
    *,
    max_new_tokens: int,
    eos_token_ids: Sequence[int],
    use_cache: bool = True,
) -> Any:
    """Return the generated token IDs ``[T]`` for one shortened prompt."""

    if max_new_tokens <= 0 or not eos_token_ids:
        raise ValueError("max_new_tokens must be positive and eos_token_ids non-empty")
    eos = set(int(value) for value in eos_token_ids)
    kwargs = prompt.as_model_kwargs(include_labels=False, use_cache=use_cache)
    kwargs["logits_to_keep"] = 1
    output = model(**kwargs)
    next_logits = output.logits[0, -1]
    past = getattr(output, "past_key_values", None) if use_cache else None
    cache_enabled = use_cache and past is not None
    attention_mask = kwargs["attention_mask"]
    embedding = model.get_input_embeddings()
    generated: list[Any] = []
    for step in range(max_new_tokens):
        token = next_logits.float().argmax(dim=-1).to(dtype=prompt.input_ids.dtype)
        generated.append(token)
        if int(token.item()) in eos or step + 1 >= max_new_tokens:
            break
        if cache_enabled:
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, 1))], dim=-1)
            call_kwargs: dict[str, Any] = {
                "inputs_embeds": embedding(token.reshape(1, 1)),
                "attention_mask": attention_mask,
                "position_ids": (prompt.position_ids[:, -1:] + (step + 1)).unsqueeze(1),
                "past_key_values": past,
                "use_cache": True,
                "logits_to_keep": 1,
            }
            if prompt.mm_token_type_ids is not None:
                call_kwargs["mm_token_type_ids"] = prompt.mm_token_type_ids.new_zeros((1, 1))
            output = model(**call_kwargs)
            next_logits = output.logits[0, -1]
            updated = getattr(output, "past_key_values", None)
            if updated is None:
                cache_enabled = False
            else:
                past = updated
        if not cache_enabled:
            conditioned = append_response_tokens(prompt, torch.stack(generated), embedding=embedding)
            output = model(**conditioned.as_model_kwargs(include_labels=False, use_cache=False),
                           logits_to_keep=1)
            next_logits = output.logits[0, -1]
    return torch.stack(generated)


__all__ = ["greedy_response"]
