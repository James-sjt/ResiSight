"""Startup check that cached full-retention inputs reproduce the native model.

At ``K = N`` the compressed wrapper must match Qwen3.5 run natively on the raw
image and prompt: identical prompt token IDs and image grid, and next-token logits
within a small tolerance. A failure means the cache, processor or model revision
disagree, so training should not start.
"""

from __future__ import annotations

from typing import Any


def processor_inputs(processor: Any, images: list[Any], prompt: str, *, enable_thinking: bool) -> dict[str, Any]:
    """Render one user turn (images then text) with the Qwen chat template."""

    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    result = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )
    required = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"}
    missing = required - set(result)
    if missing:
        raise ValueError(f"Qwen processor output is missing {sorted(missing)}")
    return dict(result)


def check_native_identity(
    model: Any,
    processor: Any,
    compressed_model: Any,
    record: Any,
    *,
    enable_thinking: bool,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    """Compare native and cached full-retention last-token logits for one record."""

    import torch
    from PIL import Image, ImageOps

    images = []
    for path in record.metadata["images"]:
        with Image.open(path) as image:
            image.load()
            images.append(ImageOps.exif_transpose(image).convert("RGB").copy())
    batch = processor_inputs(processor, images, record.metadata["prompt"], enable_thinking=enable_thinking)
    device = record.input_ids.device
    batch = {key: value.to(device) for key, value in batch.items()}
    if not torch.equal(batch["input_ids"].reshape(-1), record.input_ids.reshape(-1)):
        raise ValueError("Native and cached prompt token IDs differ")
    if not torch.equal(batch["image_grid_thw"].cpu(), torch.as_tensor(record.image_grid_thw).cpu()):
        raise ValueError("Native and cached image grids differ")
    prompt = compressed_model.build(record, retention_ratio=1.0)
    with torch.inference_mode():
        native = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        cached = model(**prompt.as_model_kwargs(include_labels=False, use_cache=False),
                       logits_to_keep=1).logits[:, -1].float()
    torch.testing.assert_close(cached, native, rtol=rtol, atol=atol)
    return {
        "passed": True,
        "sample_id": record.sample_id,
        "max_absolute_error": float((cached - native).abs().max()),
        "top1_equal": bool(torch.equal(cached.argmax(-1), native.argmax(-1))),
        "rtol": rtol,
        "atol": atol,
    }
