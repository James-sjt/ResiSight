"""Paired Hellinger Rescue (PHR) scores.

For each response position ``t`` and view ``B`` (full or retained visual tokens):

* ``p^I_t`` / ``p~I_t``: answer-free EMA next-token distributions with intact or
  content-neutral degraded visual evidence (the student prompt, no reference);
* a prefix mask ``M_m`` replaces the embeddings of selected earlier response tokens
  with a neutral vector, identically in both views;
* ``E^I_t,m = H(p^I_t, p^{I,M_m}_t)`` and ``E~I_t,m = H(p~I_t, p~{I,M_m}_t)``;
* ``S_t = mean_m (E~I_t,m - E^I_t,m) / (E~I_t,m + E^I_t,m + eps)``.

``M`` masks each cover a fixed fraction of response positions and always include
the first response token. Positive ``S_t`` means intact visual evidence buffers the
prefix perturbation. The first prediction has no response prefix and gets
``S_1 = 0``. All scores are detached.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from ..model.sequence import ShortenedQwenInputs, append_response_tokens
from ..utils import stable_hash

_MASK_KEY_VERSION = "forced-first-repeated-uniform-response-mask-v1"


def phr_mask_indices(
    token_count: int,
    *,
    sample_id: str,
    requested_ratio: float,
    token_ids: Sequence[int],
    mask_ratio: float,
    repeat_index: int,
) -> tuple[int, ...]:
    """Deterministic response positions masked by repeat ``repeat_index``.

    Each mask covers ``round(mask_ratio * T)`` positions (at least one), always
    including position 0. The positions depend only on the example, its requested
    retention, its response tokens and the repeat index.
    """

    if token_count <= 0 or repeat_index < 0:
        raise ValueError("token_count must be positive and repeat_index non-negative")
    count = min(token_count, max(1, int(math.floor(mask_ratio * token_count + 0.5))))
    payload: dict[str, Any] = {
        "version": _MASK_KEY_VERSION,
        "sample_id": str(sample_id),
        "requested_ratio": float(requested_ratio),
        "token_ids": [int(value) for value in token_ids],
        "mask_ratio": float(mask_ratio),
        "force_first_token_masked": True,
    }
    if repeat_index:
        payload["repeat_index"] = int(repeat_index)
    generator = random.Random(int(stable_hash(payload)[:16], 16))
    return (0,) + tuple(sorted(generator.sample(range(1, token_count), count - 1)))


def hellinger_distance(first_logits: Any, second_logits: Any, chunk_size: int) -> Any:
    """``||sqrt(p) - sqrt(q)||_2 / sqrt(2)`` per position, computed in fp64 chunks."""

    if first_logits.shape != second_logits.shape or first_logits.ndim != 3:
        raise ValueError("Hellinger inputs must be equal [batch, tokens, vocabulary] logits")
    chunks = []
    for start in range(0, int(first_logits.shape[1]), int(chunk_size)):
        stop = min(start + int(chunk_size), int(first_logits.shape[1]))
        first_log = torch.log_softmax(first_logits[:, start:stop].double(), dim=-1)
        second_log = torch.log_softmax(second_logits[:, start:stop].double(), dim=-1)
        upper = torch.maximum(first_log, second_log)
        half_log_gap = -0.5 * torch.abs(first_log - second_log)
        root_difference = torch.exp(0.5 * upper) * (-torch.expm1(half_log_gap))
        chunks.append(torch.sqrt(0.5 * root_difference.square().sum(dim=-1)).clamp(0.0, 1.0))
    return torch.cat(chunks, dim=1)


@dataclass(frozen=True)
class PHRSettings:
    num_masks: int = 4
    mask_ratio: float = 0.2
    epsilon: float = 1e-8
    chunk_size: int = 16

    @classmethod
    def from_config(cls, phr: dict[str, Any]) -> PHRSettings:
        return cls(num_masks=int(phr["num_masks"]), mask_ratio=float(phr["mask_ratio"]),
                   epsilon=float(phr["epsilon"]), chunk_size=int(phr.get("chunk_size", 16)))


def _response_logits(model: Any, conditioned: ShortenedQwenInputs, *, prompt_length: int,
                     response_length: int) -> Any:
    output = model(**conditioned.as_model_kwargs(include_labels=False, use_cache=False),
                   logits_to_keep=response_length + 1)
    logits = output.logits
    if int(logits.shape[1]) == response_length + 1:
        return logits[:, :-1].contiguous()
    start = int(prompt_length) - 1
    return logits[:, start:start + response_length].contiguous()


def _prefix_masked_logits(model: Any, embedding: Callable[[Any], Any], prompt: ShortenedQwenInputs,
                          response_ids: Any, masked: Sequence[int], neutral_embedding: Any) -> Any:
    conditioned = append_response_tokens(prompt, response_ids, embedding=embedding)
    if masked:
        positions = torch.tensor([prompt.sequence_length + int(index) for index in masked],
                                 device=conditioned.inputs_embeds.device, dtype=torch.long)
        inputs_embeds = conditioned.inputs_embeds.clone()
        inputs_embeds[..., positions, :] = neutral_embedding.to(
            device=inputs_embeds.device, dtype=inputs_embeds.dtype
        ).detach()
        conditioned = replace(conditioned, inputs_embeds=inputs_embeds)
    return _response_logits(model, conditioned, prompt_length=prompt.sequence_length,
                            response_length=int(response_ids.numel()))


def paired_hellinger_rescue(
    model: Any,
    embedding: Callable[[Any], Any],
    intact_prompt: ShortenedQwenInputs,
    degraded_prompt: ShortenedQwenInputs,
    response_ids: Any,
    neutral_embedding: Any,
    *,
    sample_id: str,
    requested_ratio: float,
    settings: PHRSettings,
) -> Any:
    """Signed PHR score ``S_t`` for every position of one response (shape ``[T]``)."""

    if intact_prompt.sequence_length != degraded_prompt.sequence_length or not torch.equal(
        intact_prompt.input_ids, degraded_prompt.input_ids
    ):
        raise ValueError("Intact and degraded prompts must share one token layout")
    intact = _prefix_masked_logits(model, embedding, intact_prompt, response_ids, (), neutral_embedding)
    degraded = _prefix_masked_logits(model, embedding, degraded_prompt, response_ids, (), neutral_embedding)
    token_ids = [int(value) for value in response_ids.detach().cpu().tolist()]
    repeats = []
    for repeat_index in range(settings.num_masks):
        masked = phr_mask_indices(len(token_ids), sample_id=sample_id, requested_ratio=requested_ratio,
                                  token_ids=token_ids, mask_ratio=settings.mask_ratio,
                                  repeat_index=repeat_index)
        intact_effect = hellinger_distance(
            intact,
            _prefix_masked_logits(model, embedding, intact_prompt, response_ids, masked, neutral_embedding),
            settings.chunk_size,
        )
        degraded_effect = hellinger_distance(
            degraded,
            _prefix_masked_logits(model, embedding, degraded_prompt, response_ids, masked, neutral_embedding),
            settings.chunk_size,
        )
        signed = (degraded_effect - intact_effect) / (degraded_effect + intact_effect + settings.epsilon)
        signed[:, 0] = 0.0  # no response token precedes the first prediction
        repeats.append(signed)
    return torch.stack(repeats, dim=0).mean(dim=0)[0].float()


__all__ = ["PHRSettings", "hellinger_distance", "paired_hellinger_rescue", "phr_mask_indices"]
