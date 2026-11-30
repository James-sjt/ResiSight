"""Build the gold-reference teacher layout from a cached student record.

The image tokens precede the text in the Qwen chat template, so the teacher prompt
changes only the text tail: the student prompt's token IDs are replaced by the
teacher prompt's token IDs and the text positions continue linearly. Visual tokens,
their positions and their projected features are shared with the student record,
so both teacher views see exactly the student's visual evidence.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from .cache import CacheRecord


def _token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(str(text), add_special_tokens=False, return_attention_mask=False)
    raw = encoded["input_ids"]
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if raw and isinstance(raw[0], Sequence) and not isinstance(raw[0], (str, bytes)):
        if len(raw) != 1:
            raise ValueError("Tokenizer unexpectedly returned batched input_ids")
        raw = raw[0]
    return [int(value) for value in raw]


def _unique_subsequence(sequence: Sequence[int], subsequence: Sequence[int]) -> int:
    hits = [
        index
        for index in range(len(sequence) - len(subsequence) + 1)
        if list(sequence[index : index + len(subsequence)]) == list(subsequence)
    ]
    if not subsequence or len(hits) != 1:
        raise ValueError(f"The student prompt must occur exactly once in the cached sequence; found {len(hits)}")
    return hits[0]


def splice_prompt(record: CacheRecord, *, old_prompt_ids: Sequence[int],
                  new_prompt_ids: Sequence[int]) -> tuple[Any, Any, Any, Any]:
    """Replace ``old_prompt_ids`` with ``new_prompt_ids`` and rebuild the text positions."""

    import torch

    input_ids = torch.as_tensor(record.input_ids, device="cpu", dtype=torch.long)
    attention = torch.as_tensor(record.attention_mask, device="cpu", dtype=torch.long)
    mm_types = torch.as_tensor(record.mm_token_type_ids, device="cpu", dtype=torch.long)
    positions = torch.as_tensor(record.position_ids, device="cpu", dtype=torch.long)
    start = _unique_subsequence(input_ids.tolist(), list(old_prompt_ids))
    end = start + len(old_prompt_ids)
    if not record.spans or start <= record.spans[-1][1] - 1:
        raise ValueError("The prompt splice must start after every visual token")
    if not bool((attention[start:end] == 1).all()) or not bool((mm_types[start:end] == 0).all()):
        raise ValueError("The prompt splice intersects padding or multimodal tokens")
    tail = int(input_ids.numel()) - start
    expected_tail = positions[1:, start : start + 1] + torch.arange(tail, dtype=positions.dtype).unsqueeze(0)
    if not torch.equal(positions[1:, start:], expected_tail):
        raise ValueError("The cached text tail does not have linear M-RoPE positions")

    replacement = torch.tensor(list(new_prompt_ids), dtype=input_ids.dtype)
    new_input_ids = torch.cat((input_ids[:start], replacement, input_ids[end:]))
    new_attention = torch.cat((attention[:start], attention.new_ones(len(replacement)), attention[end:]))
    new_mm_types = torch.cat((mm_types[:start], mm_types.new_zeros(len(replacement)), mm_types[end:]))
    causal = (new_attention.cumsum(0) - 1).masked_fill(new_attention == 0, 0)
    new_tail = int(new_input_ids.numel()) - start
    modality_tail = positions[1:, start : start + 1] + torch.arange(new_tail, dtype=positions.dtype).unsqueeze(0)
    new_positions = torch.cat(
        (causal.unsqueeze(0), torch.cat((positions[1:, :start], modality_tail), dim=1)), dim=0
    )
    return new_input_ids, new_positions, new_attention, new_mm_types


def teacher_record(record: CacheRecord, *, tokenizer: Any, student_prompt_text: str,
                   teacher_prompt_text: str) -> CacheRecord:
    """Return a CPU record that shares the student's visual inputs under the teacher prompt."""

    import torch

    old_ids = _token_ids(tokenizer, student_prompt_text)
    identity = splice_prompt(record, old_prompt_ids=old_ids, new_prompt_ids=old_ids)
    for expected, observed in zip(
        (record.input_ids, record.position_ids, record.attention_mask, record.mm_token_type_ids),
        identity,
        strict=True,
    ):
        if not torch.equal(torch.as_tensor(expected, device="cpu"), observed):
            raise AssertionError("An identity prompt splice changed the cached sequence")
    input_ids, position_ids, attention_mask, mm_token_type_ids = splice_prompt(
        record, old_prompt_ids=old_ids, new_prompt_ids=_token_ids(tokenizer, teacher_prompt_text)
    )
    result = replace(
        record,
        input_ids=input_ids,
        position_ids=position_ids,
        text_embeddings=None,  # teacher text is embedded by the frozen input table on the fly
        attention_mask=attention_mask,
        mm_token_type_ids=mm_token_type_ids,
        metadata={**record.metadata, "prompt": teacher_prompt_text},
    )
    result.validate()
    return result


__all__ = ["splice_prompt", "teacher_record"]
