"""Training prompts.

* The student prompt contains only public inputs (question, optional context and
  choices). It is used for the student rollout, the student's gradient forward and
  the answer-free PHR measurements.
* The teacher prompt appends a training-only reference block with the gold
  reasoning and gold answer text. Both EMA teacher views (full and retained visual
  tokens) use it.
* The answer/end target is the gold choice text followed by the assistant-end token,
  supervised after the student's own reasoning and the ``Final answer:`` delimiter.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

FINAL_ANSWER_DELIMITER = "\nFinal answer:"
DELIMITER_TEXTS = ("\nFinal answer:", "Final answer:", "Final Answer:")
ASSISTANT_END_TOKEN = "<|im_end|>"
OPTION_LABELS = ("A", "B", "C", "D", "E")
UNAVAILABLE_ANSWER = "Unavailable in the source record."
OUTPUT_FORMAT = (
    "Reasoning: <concise, sufficient reasoning>\n"
    "Final answer: <selected choice text, or concise answer text when no choices exist>"
)
_PLACEHOLDER_CHOICE = re.compile(r"\[Source option [A-E] text unavailable\]", flags=re.IGNORECASE)


def _choices(source: Mapping[str, Any]) -> Sequence[Any]:
    return source.get("choices", source.get("options", ())) or ()


def student_prompt(source: Mapping[str, Any]) -> str:
    """Render the public student prompt from question, context and choices."""

    fields = [
        "Answer the question using the provided image and any accompanying context.",
        "Provide concise reasoning sufficient to determine the answer.\n"
        "Avoid repetition, unnecessary elaboration, and repeated discussion of alternatives.",
        "If answer choices are provided, select exactly one choice.\n"
        "On the Final answer line, copy that choice's complete text verbatim.\n"
        'Do not include its option-label prefix, such as "A." or "B.", and do not paraphrase it.',
        "If no answer choices are provided, give a concise answer to the question\n"
        "on the Final answer line.",
        "Do not add explanations or other text after the final answer.",
    ]
    context = str(source.get("context") or source.get("hint") or "").strip()
    if context:
        fields.append(f"Context:\n{context}")
    question = str(source.get("question") or "").strip()
    if not question:
        raise ValueError("The student prompt requires a question")
    fields.append(f"Question:\n{question}")
    choices = _choices(source)
    if choices:
        if isinstance(choices, (str, bytes, Mapping)) or not 2 <= len(choices) <= 26:
            raise ValueError("The student prompt requires 2-26 ordered choices")
        fields.append("Choices:\n" + "\n".join(
            f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices)))
    fields.append("Respond in exactly this format:\n" + OUTPUT_FORMAT)
    return "\n\n".join(fields)


def gold_option_label(source: Mapping[str, Any]) -> str:
    """Return the gold option label (A-E) of a multiple-choice example."""

    raw = source.get("gold_option")
    choices = _choices(source)
    count = len(choices) if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) else 0
    if count and not 1 <= count <= len(OPTION_LABELS):
        raise ValueError(f"Unsupported number of choices: {count}")
    valid = OPTION_LABELS[:count] if count else OPTION_LABELS
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < len(OPTION_LABELS):
        return OPTION_LABELS[raw]
    match = re.search(r"[A-E]", str(raw or "").upper())
    if match is None or match.group(0) not in valid:
        raise ValueError(f"Missing or invalid gold option {raw!r}")
    return match.group(0)


def gold_answer_text(source: Mapping[str, Any]) -> str | None:
    """Literal gold answer text, or ``None`` when the source lacks the choice text."""

    choices = _choices(source)
    if not choices:
        answer = str(source.get("answer") or "").strip()
        if not answer:
            raise ValueError("An open-ended example requires answer text")
        return answer
    label = gold_option_label(source)
    missing = source.get("missing_choice_text_labels", ())
    if isinstance(missing, Sequence) and not isinstance(missing, (str, bytes)) and label in {
        str(value).upper() for value in missing
    }:
        return None
    index = ord(label) - ord("A")
    if not 0 <= index < len(choices):
        raise ValueError(f"Gold option {label!r} has no choice text")
    text = str(choices[index]).strip()
    if not text or _PLACEHOLDER_CHOICE.fullmatch(text):
        return None
    return text


def teacher_prompt(source: Mapping[str, Any], tokenizer: Any, *, max_prompt_tokens: int) -> str:
    """Append the training-only gold reference block to the student prompt."""

    prompt = student_prompt(source)
    reasoning = str(source.get("rationale") or source.get("solution") or "").strip()
    if not reasoning:
        raise ValueError("The teacher prompt requires gold reasoning")
    answer = gold_answer_text(source)
    reference = answer if answer is not None else UNAVAILABLE_ANSWER
    prompt += (
        "\n\nReference information for guiding the response:\n\n"
        f"Gold reasoning:\n{reasoning}\n\nGold answer text:\n{reference}\n\n"
        "Use the reference to guide a correct, concise continuation.\n"
        "If an assistant reasoning prefix is supplied, continue from that prefix\n"
        "rather than restarting the response.\n"
        "If the existing reasoning contains an error, correct it briefly before answering.\n\n"
        "Preserve the requested response format.\n"
    )
    if answer is not None:
        prompt += ("On the Final answer line, output the Gold answer text.\n"
                   "When choices exist, reproduce the correct choice's complete text verbatim,\n"
                   "without its option-label prefix.\n\n")
    else:
        prompt += ("The source does not provide the correct choice text; use its reasoning\n"
                   "and the image to answer. The unavailability notice is not an answer.\n\n")
    prompt += ("Do not mention the reference block as a source.\n"
               "Do not add explanations or other text after the final answer.")
    if len(tokenizer.encode(prompt, add_special_tokens=False)) > max_prompt_tokens:
        raise ValueError("The teacher prompt exceeds max_prompt_tokens")
    return prompt


__all__ = [
    "ASSISTANT_END_TOKEN",
    "DELIMITER_TEXTS",
    "FINAL_ANSWER_DELIMITER",
    "UNAVAILABLE_ANSWER",
    "gold_answer_text",
    "gold_option_label",
    "student_prompt",
    "teacher_prompt",
]
