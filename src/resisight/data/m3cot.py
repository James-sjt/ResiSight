"""Convert M3CoT rows into training records.

Each record holds the image path, the public student prompt and a ``metadata``
mapping with the question, context, choices, gold option and gold rationale. The
rationale and gold option are used only by the teacher reference block and the
answer/end target; they never enter the student prompt.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .prompts import student_prompt

DATASET_NAME = "LightChen2333/M3CoT"
DATASET_REVISION = "48cf35001d595a6b0290c82c897a4b4563390821"
DATASET_SPLIT = "train"


def sample_id(source_id: Any) -> str:
    value = str(source_id).strip()
    if not value:
        raise ValueError("M3CoT source ID cannot be empty")
    return f"m3cot-{value}"


def _choice_label(index: int) -> str:
    result = ""
    value = index
    while True:
        result = chr(ord("A") + value % 26) + result
        value = value // 26 - 1
        if value < 0:
            return result


def _choice_index(label: str) -> int:
    if not re.fullmatch(r"[A-Z]+", label):
        raise ValueError(f"Invalid choice label {label!r}")
    result = 0
    for character in label:
        result = result * 26 + ord(character) - ord("A") + 1
    return result - 1


def _source_choices(row: Mapping[str, Any]) -> list[str]:
    values = row.get("choices")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise TypeError("M3CoT choices must be a sequence")
    result = [str(value).strip() for value in values]
    if len(result) < 2 or any(not value for value in result):
        raise ValueError("M3CoT examples require at least two non-empty choices")
    return result


def _answer_letter(answer: Any) -> str | None:
    if isinstance(answer, int):
        return None
    raw = str(answer).strip()
    if re.fullmatch(r"[A-Za-z]", raw):
        return raw.upper()
    labeled = re.fullmatch(r"\(?([A-Za-z])\)?(?:[.:]\s*.*)?", raw)
    return None if labeled is None else labeled.group(1).upper()


def choices_with_placeholders(row: Mapping[str, Any]) -> tuple[list[str], tuple[str, ...]]:
    """Return the choices, padding labels that the gold answer references but the source omits."""

    choices = _source_choices(row)
    answer_label = _answer_letter(row.get("answer"))
    if answer_label is None:
        return choices, ()
    answer_index = _choice_index(answer_label)
    if answer_index < len(choices):
        return choices, ()
    missing = tuple(_choice_label(index) for index in range(len(choices), answer_index + 1))
    return choices + [f"[Source option {label} text unavailable]" for label in missing], missing


def gold_option(answer: Any, choices: Sequence[str]) -> tuple[str, int]:
    labels = [_choice_label(index) for index in range(len(choices))]
    if isinstance(answer, int):
        if 0 <= answer < len(choices):
            return labels[answer], answer
        raise ValueError(f"M3CoT answer index {answer} is outside the choices")
    raw = str(answer).strip()
    if raw.upper() in labels:
        return raw.upper(), labels.index(raw.upper())
    labeled = re.fullmatch(r"\(?([A-Za-z]+)\)?(?:[.:]\s*.*)?", raw)
    if labeled and labeled.group(1).upper() in labels:
        label = labeled.group(1).upper()
        return label, labels.index(label)
    if raw.isdecimal() and 0 <= int(raw) < len(choices):
        return labels[int(raw)], int(raw)
    matches = [index for index, choice in enumerate(choices) if choice.casefold() == raw.casefold()]
    if len(matches) == 1:
        return labels[matches[0]], matches[0]
    raise ValueError(f"Cannot map M3CoT answer {answer!r} to its choices")


def image_path(images_root: Path, identifier: str) -> Path:
    return images_root / (hashlib.sha256(identifier.encode("utf-8")).hexdigest() + ".png")


def materialize_image(image: Any, path: Path) -> bool:
    """Save the row image as RGB PNG; return True when a placeholder was written.

    Rows without an image receive a 1x1 neutral gray placeholder so every record has
    exactly one image.
    """

    if path.is_file():
        return image is None
    from io import BytesIO

    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.tmp")
    if image is None:
        rendered = Image.new("RGB", (1, 1), (127, 127, 127))
    elif hasattr(image, "convert"):
        rendered = image.convert("RGB")
    elif isinstance(image, Mapping) and image.get("bytes"):
        rendered = Image.open(BytesIO(image["bytes"])).convert("RGB")
    else:
        raise TypeError("M3CoT image must be a decoded PIL image or a bytes mapping")
    try:
        rendered.save(temporary, format="PNG")
        temporary.replace(path)
    finally:
        rendered.close()
        if temporary.exists():
            temporary.unlink()
    return image is None


def training_record(row: Mapping[str, Any], *, image_file: Path, placeholder: bool) -> dict[str, Any]:
    """Build one training record from an M3CoT row."""

    source_id = str(row.get("id") or "").strip()
    choices, missing_labels = choices_with_placeholders(row)
    rationale = str(row.get("rationale") or "").strip()
    if not rationale:
        raise ValueError(f"M3CoT row {source_id!r} has no rationale")
    label, answer_index = gold_option(row.get("answer"), choices)
    metadata = {
        "dataset": "M3CoT",
        "dataset_revision": DATASET_REVISION,
        "m3cot_id": source_id,
        "domain": row.get("domain"),
        "topic": row.get("topic"),
        "category": row.get("category"),
        "image_id": row.get("image_id"),
        "image_available": not placeholder,
        "question": row.get("question"),
        "context": row.get("context"),
        "choices": choices,
        "source_choices": _source_choices(row),
        "missing_choice_text_labels": list(missing_labels),
        "answer": row.get("answer"),
        "answer_index": answer_index,
        "gold_option": label,
        "rationale": row.get("rationale"),
    }
    return {
        "id": sample_id(source_id),
        "image": str(image_file.resolve()),
        "prompt": student_prompt(metadata),
        "metadata": metadata,
    }


__all__ = [
    "DATASET_NAME",
    "DATASET_REVISION",
    "DATASET_SPLIT",
    "choices_with_placeholders",
    "gold_option",
    "image_path",
    "materialize_image",
    "sample_id",
    "training_record",
]
