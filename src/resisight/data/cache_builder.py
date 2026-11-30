"""Extract the frozen-feature cache used for training.

For every training record this runs the frozen Qwen3.5 once and stores:

* the chat-template token layout of the student prompt and its four-row M-RoPE
  positions (computed by Qwen itself);
* the projected visual features that enter the decoder, and frozen text embeddings;
* one nested visual-token rank order from the training-free compressor (vision
  attention saliency + question/context/choice relevance + spatial/MMR coverage);
* a reference to a content-neutral gray template of the same image grid, which
  supplies the degraded evidence for PHR.

Run with ``torchrun``; each rank extracts a contiguous chunk of the manifest and
rank zero publishes the merged cache.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from ..compression.prompt_relevance import compute_prompt_relevance, relevance_text
from ..compression.ranking import NestedVisualTokenRanker
from ..compression.vision_saliency import VisionAttentionSaliencyCollector, vision_model_from_qwen
from ..distributed import initialize_distributed
from ..model.identity import processor_inputs
from ..model.loading import load_model, load_processor
from ..utils import atomic_json_dump, read_jsonl, stable_hash
from .cache import (
    DEGRADED_MANIFEST_NAME,
    MANIFEST_NAME,
    CacheCorruptionError,
    CacheManifest,
    CacheRecord,
    DegradedFeatureStoreWriter,
    ShardedTensorCacheReader,
    ShardedTensorCacheWriter,
    cache_fingerprint,
    degraded_feature_key,
    load_manifest,
)
from .prompts import student_prompt


def compatibility_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Configuration values that change cached tensors; training re-checks them."""

    model = config["model"]
    preprocessing = config["preprocessing"]
    return {
        "model": {key: model.get(key) for key in ("id", "revision", "dtype", "enable_thinking")},
        "preprocessing": {
            key: preprocessing.get(key)
            for key in ("min_pixels", "max_pixels", "max_prompt_tokens", "degraded_image")
        },
        "compression": dict(config["compression"]),
        "cache_dtype": str(config["data"]["cache"].get("dtype", "bfloat16")),
    }


def _package_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _fingerprint_components(config: Mapping[str, Any], processor: Any, model: Any) -> dict[str, Any]:
    tokenizer = processor.tokenizer
    return {
        "settings": compatibility_settings(config),
        "runtime": {
            "transformers_version": _package_version("transformers"),
            "torch_version": _package_version("torch"),
            "chat_template_sha256": stable_hash(getattr(processor, "chat_template", None) or ""),
            "image_processor_sha256": stable_hash(processor.image_processor.to_dict()),
            "tokenizer_vocab_sha256": stable_hash(tokenizer.get_vocab()),
            "model_config_sha256": stable_hash(model.config.to_dict()),
        },
    }


def _visual_layout(mm_token_type_ids: Any, image_grid_thw: Any, *, spatial_merge_size: int) -> tuple[Any, tuple[tuple[int, int], ...]]:
    """Validate the processor's image-token runs against the merged grid sizes."""

    import torch

    mm_types = torch.as_tensor(mm_token_type_ids)
    grid = torch.as_tensor(image_grid_thw)
    if mm_types.ndim != 1 or grid.ndim != 2 or int(grid.shape[1]) != 3 or int(grid.shape[0]) == 0:
        raise ValueError("Unexpected processor layout tensors")
    expected = [int(value) for value in (grid.prod(dim=-1) // spatial_merge_size**2).tolist()]
    positions = torch.nonzero(mm_types == 1, as_tuple=False).flatten()
    values = [int(value) for value in positions.tolist()]
    if not values:
        raise ValueError("The processor output contains no image placeholders")
    spans: list[tuple[int, int]] = []
    start = previous = values[0]
    for value in values[1:]:
        if value != previous + 1:
            spans.append((start, previous + 1))
            start = value
        previous = value
    spans.append((start, previous + 1))
    if [end - begin for begin, end in spans] != expected:
        raise ValueError("Processor image-token runs do not match image_grid_thw")
    return positions, tuple(spans)


def _image_features(model: Any, batch: Mapping[str, Any]) -> Any:
    """Projected (merged) visual tokens exactly as they enter the decoder."""

    import torch

    merge = int(model.config.vision_config.spatial_merge_size)
    expected = [int(value) for value in (batch["image_grid_thw"].prod(dim=-1) // merge**2).tolist()]
    with torch.inference_mode():
        output = model.get_image_features(pixel_values=batch["pixel_values"],
                                          image_grid_thw=batch["image_grid_thw"], return_dict=True)
    value = getattr(output, "pooler_output", output)
    if isinstance(value, (tuple, list)):
        chunks = tuple(item.detach() for item in value)
    elif value.ndim == 3:
        chunks = tuple(value[index].detach() for index in range(int(value.shape[0])))
    else:
        chunks = tuple(torch.split(value.detach(), expected, dim=0))
    if [int(chunk.shape[0]) for chunk in chunks] != expected:
        raise ValueError("Qwen image features do not match the expected merged-token counts")
    return torch.cat(chunks, dim=0)


def _rope_positions(model: Any, batch: Mapping[str, Any]) -> Any:
    """Explicit ``[4, L]`` positions (causal row + Qwen's T/H/W M-RoPE rows)."""

    import torch

    attention_mask = batch["attention_mask"]
    rope = model.model.get_rope_index(
        input_ids=batch["input_ids"],
        image_grid_thw=batch.get("image_grid_thw"),
        video_grid_thw=batch.get("video_grid_thw"),
        attention_mask=attention_mask,
        mm_token_type_ids=batch["mm_token_type_ids"],
    )
    rope = rope[0] if isinstance(rope, tuple) else rope
    causal = attention_mask.long().cumsum(-1).sub(1).masked_fill(attention_mask == 0, 0)
    if int(rope.shape[0]) == 3:
        rope = torch.cat((causal.unsqueeze(0), rope), dim=0)
    elif int(rope.shape[0]) == 4:
        rope = rope.clone()
        rope[0] = causal
    else:
        raise ValueError("Unexpected Qwen M-RoPE tensor shape")
    return rope[:, 0]


def _neutral_images(paths: Sequence[str], rgb: Sequence[int]) -> list[Any]:
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as source:
            size = source.size
        images.append(Image.new("RGB", size, tuple(int(value) for value in rgb)))
    return images


def extract_record(
    row: Mapping[str, Any],
    *,
    model: Any,
    processor: Any,
    ranker: NestedVisualTokenRanker,
    config: Mapping[str, Any],
    fingerprint: str,
    degraded_store: DegradedFeatureStoreWriter,
) -> CacheRecord:
    """Extract one cache record from a training row."""

    import torch

    device = str(next(model.parameters()).device)
    enable_thinking = bool(config["model"].get("enable_thinking", False))
    preprocessing = config["preprocessing"]
    compression = config["compression"]
    cache_dtype = getattr(torch, str(config["data"]["cache"].get("dtype", "bfloat16")))
    source = row["metadata"]
    prompt = str(row["prompt"])
    if prompt != student_prompt(source):
        raise ValueError(f"Record {row['id']!r} does not carry the student prompt")
    tokenizer = processor.tokenizer
    if len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) > int(preprocessing["max_prompt_tokens"]):
        raise ValueError(f"Record {row['id']!r} exceeds max_prompt_tokens")
    paths = [row["image"]] if isinstance(row["image"], str) else list(row["image"])

    def render(text: str, images: Sequence[Any]) -> dict[str, Any]:
        batch = processor_inputs(processor, list(images), text, enable_thinking=enable_thinking)
        return {key: value.to(device=device, non_blocking=True) if hasattr(value, "to") else value
                for key, value in batch.items()}

    batch = render(prompt, paths)
    input_ids = batch["input_ids"][0]
    attention_mask = batch["attention_mask"][0]
    mm_types = batch["mm_token_type_ids"][0]
    merge = int(model.config.vision_config.spatial_merge_size)
    visual_positions, spans = _visual_layout(mm_types, batch["image_grid_thw"], spatial_merge_size=merge)

    # Projected visual features plus vision-attention saliency from the selected layers.
    with VisionAttentionSaliencyCollector(
        vision_model_from_qwen(model),
        query_block_size=int(compression.get("attention_saliency_query_block_size", 128)),
        layer_indices=compression.get("attention_saliency_layers"),
    ) as collector:
        positive = _image_features(model, batch)
    saliency = collector.merged_scores(spatial_merge_size=merge, expected_tokens=int(positive.shape[0]))
    if int(positive.shape[0]) != int(visual_positions.numel()):
        raise ValueError("Vision merger output does not match the image placeholders")

    with torch.inference_mode():
        embeddings = model.get_input_embeddings()(input_ids)
    text_mask = torch.ones(int(input_ids.numel()), dtype=torch.bool, device=input_ids.device)
    text_mask[visual_positions] = False
    text_embeddings = embeddings[text_mask]

    # Question/context/choice relevance, rendered after the same image.
    text = relevance_text(source.get("question"), source.get("context"), source.get("choices") or ())
    relevance_batch = render(text, paths)
    relevance_positions, _ = _visual_layout(relevance_batch["mm_token_type_ids"][0],
                                            relevance_batch["image_grid_thw"], spatial_merge_size=merge)
    if not torch.equal(relevance_batch["image_grid_thw"], batch["image_grid_thw"]) or int(
        relevance_positions.numel()
    ) != int(positive.shape[0]):
        raise RuntimeError("The relevance prompt changed the image preprocessing")
    relevance = compute_prompt_relevance(
        model,
        tokenizer,
        relevance_batch,
        text=text,
        visual_positions=relevance_positions.detach().cpu().tolist(),
        layers=compression["prompt_relevance_layers"],
        native_position_bias_weight=float(compression.get("native_position_bias_weight", 0.0)),
        relevance_temperature=float(compression["relevance_temperature"]),
        normalization_epsilon=float(compression.get("prompt_relevance_normalization_epsilon", 1e-6)),
    )
    ranking = ranker.rank(positive, prompt_relevance=relevance, attention_saliency=saliency,
                          image_grid_thw=batch["image_grid_thw"], spatial_merge_size=merge)

    # Content-neutral gray image of the same size: same grid, same token layout.
    degradation = dict(preprocessing["degraded_image"])
    if degradation.get("method") != "content_neutral_gray":
        raise ValueError("Only content_neutral_gray degradation is supported")
    key = degraded_feature_key(batch["image_grid_thw"], degradation, feature_space_fingerprint=fingerprint)
    if key not in degraded_store:
        neutral_batch = render(prompt, _neutral_images(paths, degradation.get("rgb", [127, 127, 127])))
        for name in ("input_ids", "attention_mask", "mm_token_type_ids", "image_grid_thw"):
            if not torch.equal(neutral_batch[name], batch[name]):
                raise RuntimeError(f"Neutral evidence changed processor field {name}")
        degraded = _image_features(model, neutral_batch)
        if tuple(degraded.shape) != tuple(positive.shape):
            raise RuntimeError("Neutral evidence changed the projected feature shape")
        degraded_store.append(key, degraded.to(dtype=cache_dtype))

    return CacheRecord(
        sample_id=str(row["id"]),
        input_ids=input_ids.detach().cpu().long(),
        position_ids=_rope_positions(model, batch).detach().cpu().long(),
        visual_features=positive.detach().to(device="cpu", dtype=cache_dtype).contiguous(),
        text_embeddings=text_embeddings.detach().to(device="cpu", dtype=cache_dtype).contiguous(),
        attention_mask=attention_mask.detach().cpu().long(),
        mm_token_type_ids=mm_types.detach().cpu().long(),
        visual_token_indices=visual_positions.detach().cpu().long(),
        visual_spans=spans,
        image_grid_thw=batch["image_grid_thw"].detach().cpu().long(),
        rank_order=ranking.order.detach().cpu().long(),
        degraded_feature_key=key,
        metadata={
            "prompt": prompt,
            "images": [str(Path(path).resolve()) for path in paths],
            "source_metadata": dict(source),
            "relevance_confidence": float(relevance.confidence.item()),
        },
    )


def _merge_parts(root: Path, world_size: int, expected_ids: Sequence[str]) -> CacheManifest:
    """Publish the per-rank parts as one manifest (shards and templates are linked, not copied)."""

    manifests = [(root / "parts" / f"rank-{rank:05d}", None) for rank in range(world_size)]
    manifests = [(part, load_manifest(part)) for part, _ in manifests]
    fingerprints = {manifest.fingerprint for _, manifest in manifests}
    if len(fingerprints) != 1:
        raise RuntimeError("Cache parts were built with different configurations")
    shards = []
    identifiers: list[str] = []
    for part, manifest in manifests:
        with ShardedTensorCacheReader(part, verify_checksums=True) as reader:
            identifiers.extend(reader.sample_ids)
        relative = part.relative_to(root)
        for shard in manifest.shards:
            shards.append(type(shard)(
                tensor_file=str(relative / shard.tensor_file),
                index_file=str(relative / shard.index_file),
                count=shard.count,
                tensor_sha256=shard.tensor_sha256,
                index_sha256=shard.index_sha256,
                tensor_bytes=shard.tensor_bytes,
            ))
    if identifiers != list(expected_ids):
        raise CacheCorruptionError("Merged cache records do not match the manifest order")
    fingerprint = manifests[0][1].fingerprint
    entries: dict[str, dict[str, Any]] = {}
    templates = root / "degraded"
    templates.mkdir(parents=True, exist_ok=True)
    import json

    for part, _ in manifests:
        value = json.loads((part / "degraded" / DEGRADED_MANIFEST_NAME).read_text(encoding="utf-8"))
        if value["fingerprint"] != fingerprint:
            raise CacheCorruptionError("A degraded template part has a different fingerprint")
        for key, entry in value["entries"].items():
            if key in entries:
                continue
            target = templates / entry["file"]
            if not target.exists():
                os.link(part / "degraded" / entry["file"], target)
            entries[key] = dict(entry)
    atomic_json_dump({"schema_version": 1, "fingerprint": fingerprint, "entries": entries},
                     templates / DEGRADED_MANIFEST_NAME)
    return CacheManifest(fingerprint=fingerprint, fingerprint_components=manifests[0][1].fingerprint_components,
                         shards=tuple(shards), num_records=len(identifiers))


def build_cache(config: dict[str, Any]) -> dict[str, Any]:
    """Extract the cache for ``data.train_manifest`` (run under torchrun)."""

    import torch

    cache_config = config["data"]["cache"]
    root = Path(cache_config["root"])
    context = initialize_distributed(backend="gloo", tf32=bool(config["training"]["distributed"].get("tf32", True)))
    try:
        rows = list(read_jsonl(config["data"]["train_manifest"]))
        identifiers = [str(row["id"]) for row in rows]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("The training manifest contains duplicate IDs")
        chunk = -(-len(rows) // context.world_size)
        local_rows = rows[context.rank * chunk:(context.rank + 1) * chunk]

        processor = load_processor(config)
        model = load_model(config, for_training=False).eval().to(context.device)
        components = _fingerprint_components(config, processor, model)
        fingerprint = cache_fingerprint(components)
        ranker = NestedVisualTokenRanker(config["compression"])
        part = root / "parts" / f"rank-{context.rank:05d}"
        writer = ShardedTensorCacheWriter(part, fingerprint_components=components,
                                          max_records_per_shard=int(cache_config.get("samples_per_shard", 128)))
        done = writer.sample_ids
        progress = tqdm(total=len(local_rows), initial=len(done), position=context.rank,
                        desc=f"Cache rank {context.rank + 1}/{context.world_size}", unit="example")
        try:
            with DegradedFeatureStoreWriter(part / "degraded", fingerprint=fingerprint) as degraded, \
                    torch.inference_mode():
                for row in local_rows:
                    if str(row["id"]) in done:
                        continue
                    writer.append(extract_record(row, model=model, processor=processor, ranker=ranker,
                                                 config=config, fingerprint=fingerprint,
                                                 degraded_store=degraded))
                    progress.update(1)
        finally:
            progress.close()
            writer.close()
        context.barrier()
        result: dict[str, Any] = {"rank": context.rank, "records": len(local_rows)}
        if context.is_main:
            manifest = _merge_parts(root, context.world_size, identifiers)
            atomic_json_dump(manifest.to_dict(), root / MANIFEST_NAME)
            result.update(root=str(root.resolve()), total_records=manifest.num_records,
                          fingerprint=manifest.fingerprint)
        context.barrier()
        return result
    finally:
        context.close()


__all__ = ["build_cache", "compatibility_settings", "extract_record"]
