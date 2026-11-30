"""Deterministic, training-free nested visual-token ranking.

The ranker combines prompt relevance and vision-attention saliency with two
coverage mechanisms. A mandatory prefix holds spatial anchors (spread over each
image) followed by query-relevant, feature-novel tokens; an incremental MMR pass
then orders the rest by semantic score, feature novelty and spatial novelty. One
global order is produced, so every budget is a prefix of the same order and the
retained sets are nested by construction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .prompt_relevance import PromptRelevanceScores


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as error:  # pragma: no cover - minimal environment
        raise RuntimeError("Visual-token ranking requires torch") from error
    return torch


@dataclass(frozen=True)
class RankingConfig:
    """Weights and numerical controls for :class:`NestedVisualTokenRanker`."""

    coarse_tokens: int = 16
    spatial_prefix_tokens: int = 8
    prompt_weight: float = 1.0
    attention_weight: float = 1.0
    novelty_weight: float = 0.2
    spatial_weight: float = 0.15
    normalization: str = "rank"
    mmr_feature_dim: int = 128
    eps: float = 1e-6

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> RankingConfig:
        aliases = {
            "prompt_relevance_weight": "prompt_weight",
            "attention_saliency_weight": "attention_weight",
            "spatial_coverage_weight": "spatial_weight",
        }
        known = set(cls.__dataclass_fields__)
        result: dict[str, Any] = {}
        for key, item in value.items():
            target = aliases.get(key, key)
            if target in known:
                result[target] = item
        return cls(**result)

    def validate(self) -> None:
        if self.coarse_tokens < 0 or self.spatial_prefix_tokens < 0:
            raise ValueError("coarse_tokens and spatial_prefix_tokens must be non-negative")
        weights = (self.prompt_weight, self.attention_weight, self.novelty_weight, self.spatial_weight)
        if any(not math.isfinite(value) or value < 0 for value in weights) or sum(weights) <= 0:
            raise ValueError("Ranking weights must be finite, non-negative and not all zero")
        if self.normalization not in {"minmax", "rank", "none"}:
            raise ValueError("normalization must be 'minmax', 'rank', or 'none'")
        if self.mmr_feature_dim <= 0 or self.eps <= 0:
            raise ValueError("mmr_feature_dim and eps must be positive")


@dataclass(frozen=True)
class RankingResult:
    """A complete permutation plus the component scores that produced it."""

    order: Any
    prompt_relevance: Any
    attention_saliency: Any
    base_scores: Any
    selection_scores: Any


def _minmax(values: Any, eps: float) -> Any:
    minimum = values.amin()
    width = values.amax() - minimum
    return (values - minimum) / width.clamp_min(eps) if bool(width > eps) else values * 0


def _normalize_score(values: Any, method: str, eps: float) -> Any:
    torch = _require_torch()
    if method == "none":
        return values
    if method == "minmax":
        return _minmax(values, eps)
    unique = torch.unique(values, sorted=True)
    if int(unique.numel()) <= 1:
        return values * 0
    return torch.searchsorted(unique, values).to(dtype=torch.float32) / (int(unique.numel()) - 1)


def _feature_hash_sketch(features: Any, output_width: int, eps: float) -> Any:
    """Deterministic signed feature hashing for the quadratic MMR inner loop."""

    torch = _require_torch()
    input_width = int(features.shape[1])
    if input_width <= output_width:
        return torch.nn.functional.normalize(features, dim=-1, eps=eps)
    indices = torch.arange(input_width, dtype=torch.long, device=features.device)
    hashed = (indices * 1_103_515_245 + 12_345) & 0x7FFFFFFF
    signs = ((hashed // output_width).remainder(2) * 2 - 1).to(dtype=features.dtype)
    signed = features * signs.unsqueeze(0)
    groups = math.ceil(input_width / output_width)
    padding = groups * output_width - input_width
    if padding:
        signed = torch.nn.functional.pad(signed, (0, padding))
    # Bucket by ``dimension % output_width`` with a reshape (no atomic scatter-add).
    sketch = signed.reshape(int(features.shape[0]), groups, output_width).sum(dim=1)
    return torch.nn.functional.normalize(sketch, dim=-1, eps=eps)


def _lexicographic_argmax(primary: Any, secondary: Any, indices: Any) -> int:
    """Maximum primary, then secondary, then smallest original index."""

    torch = _require_torch()
    candidates = torch.nonzero(primary == primary.amax(), as_tuple=False).flatten()
    if int(candidates.numel()) > 1:
        secondary_values = secondary.index_select(0, candidates)
        candidates = candidates[secondary_values == secondary_values.amax()]
    if int(candidates.numel()) > 1:
        original = indices.index_select(0, candidates)
        candidates = candidates[original == original.amin()]
    return int(candidates[0].item())


def grid_coordinates(height: int, width: int, *, temporal: int = 1, device: Any = None) -> Any:
    """Create normalized ``[temporal * height * width, 3]`` coordinates."""

    torch = _require_torch()
    if height <= 0 or width <= 0 or temporal <= 0:
        raise ValueError("Grid dimensions must be positive")
    t = torch.linspace(0.0, 1.0, temporal, device=device) if temporal > 1 else torch.zeros(1, device=device)
    h = torch.linspace(0.0, 1.0, height, device=device) if height > 1 else torch.zeros(1, device=device)
    w = torch.linspace(0.0, 1.0, width, device=device) if width > 1 else torch.zeros(1, device=device)
    mesh = torch.meshgrid(t, h, w, indexing="ij")
    return torch.stack(mesh, dim=-1).reshape(-1, 3)


def coordinates_from_grid_thw(
    image_grid_thw: Any, *, spatial_merge_size: int = 2, expected_tokens: int | None = None
) -> tuple[Any, Any]:
    """Coordinates and image-group IDs for Qwen image grids after spatial merging."""

    torch = _require_torch()
    grid = torch.as_tensor(image_grid_thw, dtype=torch.long)
    if grid.ndim == 1:
        grid = grid.unsqueeze(0)
    if grid.ndim != 2 or int(grid.shape[1]) != 3:
        raise ValueError("image_grid_thw must be [num_images, 3]")
    coordinates: list[Any] = []
    groups: list[Any] = []
    for group, row in enumerate(grid.tolist()):
        temporal, height, width = (int(value) for value in row)
        if height % spatial_merge_size or width % spatial_merge_size:
            raise ValueError("Qwen grid height/width must be divisible by spatial_merge_size")
        item = grid_coordinates(height // spatial_merge_size, width // spatial_merge_size,
                                temporal=temporal, device=grid.device)
        coordinates.append(item)
        groups.append(torch.full((item.shape[0],), group, dtype=torch.long, device=grid.device))
    result_coordinates = torch.cat(coordinates, dim=0)
    result_groups = torch.cat(groups, dim=0)
    if expected_tokens is not None and int(result_coordinates.shape[0]) != int(expected_tokens):
        raise ValueError("Merged image_grid_thw token count does not match the visual features")
    return result_coordinates, result_groups


def _normalize_coordinates(coordinates: Any, group_ids: Any, eps: float) -> Any:
    torch = _require_torch()
    result = coordinates.to(dtype=torch.float32).clone()
    for group in torch.unique(group_ids, sorted=True):
        mask = group_ids == group
        values = result[mask]
        lower = values.amin(dim=0)
        width = values.amax(dim=0) - lower
        result[mask] = (values - lower) / width.clamp_min(eps)
    return result


def _allocate_group_quotas(group_ids: Any, count: int) -> dict[int, int]:
    torch = _require_torch()
    groups, sizes = torch.unique(group_ids, sorted=True, return_counts=True)
    pairs = [(int(group.item()), int(size.item())) for group, size in zip(groups, sizes, strict=True)]
    quotas = {group: 0 for group, _ in pairs}
    if count <= 0:
        return quotas
    # Every image receives one anchor first (largest images first if anchors are scarce).
    initial = sorted(pairs, key=lambda item: (-item[1], item[0]))[: min(count, len(pairs))]
    for group, _ in initial:
        quotas[group] = 1
    remaining = count - len(initial)
    sizes_by_group = dict(pairs)
    while remaining:
        eligible = [group for group, size in pairs if quotas[group] < size]
        if not eligible:
            break
        group = min(eligible, key=lambda value: (quotas[value] / sizes_by_group[value], value))
        quotas[group] += 1
        remaining -= 1
    return quotas


def _coarse_spatial_prefix(base_scores: Any, coordinates: Any, group_ids: Any, count: int) -> list[int]:
    """Farthest-point spatial anchors per image, starting from the most central token."""

    torch = _require_torch()
    if count <= 0:
        return []
    quotas = _allocate_group_quotas(group_ids, count)
    per_group: dict[int, list[int]] = {}
    for group in sorted(quotas):
        quota = quotas[group]
        if quota <= 0:
            continue
        global_indices = torch.nonzero(group_ids == group, as_tuple=False).flatten()
        local_coordinates = coordinates.index_select(0, global_indices)
        local_base = base_scores.index_select(0, global_indices)
        centroid = local_coordinates.mean(dim=0)
        center_distance = ((local_coordinates - centroid) ** 2).sum(dim=-1)
        first_local = _lexicographic_argmax(-center_distance, local_base, global_indices)
        selected_local = [first_local]
        minimum_distance = ((local_coordinates - local_coordinates[first_local]) ** 2).sum(dim=-1)
        minimum_distance[first_local] = -1
        while len(selected_local) < quota:
            local = _lexicographic_argmax(minimum_distance, local_base, global_indices)
            selected_local.append(local)
            distance = ((local_coordinates - local_coordinates[local]) ** 2).sum(dim=-1)
            minimum_distance = torch.minimum(minimum_distance, distance)
            minimum_distance[selected_local] = -1
        per_group[group] = [int(global_indices[local].item()) for local in selected_local]

    # Interleave images so a small prefix does not contain only the first image.
    prefix: list[int] = []
    round_index = 0
    while len(prefix) < count:
        added = False
        for group in sorted(per_group):
            values = per_group[group]
            if round_index < len(values):
                prefix.append(values[round_index])
                added = True
        if not added:
            break
        round_index += 1
    return prefix[:count]


class NestedVisualTokenRanker:
    """Forward-only prompt-aware spatial/MMR ranker."""

    def __init__(self, config: RankingConfig | Mapping[str, Any] | None = None) -> None:
        self.config = (
            RankingConfig.from_mapping(config) if isinstance(config, Mapping) else config or RankingConfig()
        )
        self.config.validate()

    def rank(
        self,
        visual_features: Any,
        *,
        prompt_relevance: PromptRelevanceScores,
        attention_saliency: Any,
        image_grid_thw: Any,
        spatial_merge_size: int = 2,
    ) -> RankingResult:
        """Rank ``[N, D]`` projected visual tokens into one nested order."""

        torch = _require_torch()
        cfg = self.config
        features = torch.as_tensor(visual_features).detach()
        if features.ndim != 2 or int(features.shape[0]) == 0:
            raise ValueError("visual_features must be a non-empty [N, hidden_size] tensor")
        count = int(features.shape[0])
        device = features.device
        scoring_features = features.to(dtype=torch.float32)
        scoring_features = scoring_features - scoring_features.mean(dim=-1, keepdim=True)
        mmr_features = _feature_hash_sketch(scoring_features, cfg.mmr_feature_dim, cfg.eps)

        raw_prompt = torch.as_tensor(prompt_relevance.raw, device=device, dtype=torch.float32).reshape(-1)
        prompt_scores = torch.as_tensor(
            prompt_relevance.effective, device=device, dtype=torch.float32
        ).reshape(-1)
        raw_attention = torch.as_tensor(attention_saliency, device=device, dtype=torch.float32).reshape(-1)
        for name, value in (("prompt relevance", prompt_scores), ("attention saliency", raw_attention)):
            if int(value.numel()) != count or not bool(torch.isfinite(value).all()):
                raise ValueError(f"{name} must contain one finite score per visual token")
        if not bool(torch.isfinite(features).all()):
            raise ValueError("visual_features must be finite")
        attention_scores = _normalize_score(raw_attention, cfg.normalization, cfg.eps)

        coordinates, group_ids = coordinates_from_grid_thw(
            image_grid_thw, spatial_merge_size=spatial_merge_size, expected_tokens=count
        )
        coordinates = coordinates.to(device=device, dtype=torch.float32)
        group_ids = group_ids.to(device=device)
        coordinates = _normalize_coordinates(coordinates, group_ids, cfg.eps)
        base = cfg.prompt_weight * prompt_scores + cfg.attention_weight * attention_scores

        requested_coarse = min(cfg.coarse_tokens, count)
        spatial_prefix_count = min(requested_coarse, cfg.spatial_prefix_tokens)
        prefix = _coarse_spatial_prefix(base, coordinates, group_ids, spatial_prefix_count)
        selected = torch.zeros(count, dtype=torch.bool, device=device)
        selection_scores = torch.full((count,), float("nan"), dtype=torch.float32, device=device)
        maximum_similarity = torch.full((count,), -1.0, dtype=torch.float32, device=device)
        nearest_spatial = torch.full((count,), float("inf"), dtype=torch.float32, device=device)
        coordinate_dimensions = max(1, int(coordinates.shape[1]))
        order: list[Any] = []

        def add(index: Any, score: Any) -> None:
            nonlocal maximum_similarity, nearest_spatial
            index_tensor = torch.as_tensor(index, dtype=torch.long, device=device)
            order.append(index_tensor)
            selected[index_tensor] = True
            selection_scores[index_tensor] = score
            maximum_similarity = torch.maximum(maximum_similarity, mmr_features @ mmr_features[index_tensor])
            spatial_distance = ((coordinates - coordinates[index_tensor]) ** 2).sum(dim=-1)
            nearest_spatial = torch.minimum(nearest_spatial, spatial_distance)

        # 1) Spatial anchors (a hard coverage constraint).
        for index in prefix:
            add(index, base[index] + cfg.spatial_weight)

        # 2) Query-relevant, feature-novel tokens complete the mandatory prefix.
        while len(order) < requested_coarse:
            feature_novelty = ((1.0 - maximum_similarity) * 0.5).clamp(0.0, 1.0)
            if not order:
                feature_novelty = torch.ones_like(feature_novelty)
            score = (prompt_scores + cfg.novelty_weight * feature_novelty).masked_fill(selected, -torch.inf)
            index = torch.argmax(score)
            add(index, score[index])

        # 3) MMR tail over semantic score, feature novelty and spatial novelty.
        while len(order) < count:
            feature_novelty = ((1.0 - maximum_similarity) * 0.5).clamp(0.0, 1.0)
            spatial_novelty = (nearest_spatial / coordinate_dimensions).clamp(0.0, 1.0)
            if not order:
                feature_novelty = torch.ones_like(feature_novelty)
                spatial_novelty = torch.ones_like(spatial_novelty)
            score = base + cfg.novelty_weight * feature_novelty + cfg.spatial_weight * spatial_novelty
            score = score.masked_fill(selected, -torch.inf)
            # torch.argmax returns the first index of an exact tie.
            index = torch.argmax(score)
            add(index, score[index])

        order_tensor = torch.stack(order).to(dtype=torch.long)
        if sorted(order_tensor.tolist()) != list(range(count)):
            raise RuntimeError("Ranker failed to produce a permutation")
        return RankingResult(
            order=order_tensor,
            prompt_relevance=raw_prompt,
            attention_saliency=raw_attention,
            base_scores=base,
            selection_scores=selection_scores,
        )


__all__ = [
    "NestedVisualTokenRanker",
    "RankingConfig",
    "RankingResult",
    "coordinates_from_grid_thw",
    "grid_coordinates",
]
