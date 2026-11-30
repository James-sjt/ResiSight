"""YAML configuration with ``defaults`` inheritance and dotted command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration is internally inconsistent."""


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _set_dotted(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    cursor = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        child = cursor.setdefault(part, {})
        if not isinstance(child, dict):
            raise ConfigError(f"Cannot set {dotted_key}: {part} is not a mapping")
        cursor = child
    cursor[parts[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    """Load a YAML file, merge its ``defaults`` and apply ``key.sub=value`` overrides."""

    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Top-level config must be a mapping: {path}")
    merged: dict[str, Any] = {}
    for default in raw.pop("defaults", []):
        merged = _deep_merge(merged, load_config(path.parent / default))
    merged = _deep_merge(merged, raw)
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        _set_dotted(merged, key, yaml.safe_load(value))
    return merged


def validate_training_config(config: dict[str, Any]) -> None:
    """Check the fields whose inconsistency would otherwise surface mid-training."""

    for section in ("model", "preprocessing", "compression", "data", "lora", "ema",
                    "rollout", "objective", "optimization", "training", "budgets"):
        if not isinstance(config.get(section), dict):
            raise ConfigError(f"Missing configuration section: {section}")
    budgets = config["budgets"]
    mode = budgets.get("mode")
    if mode == "schedule":
        ratios = [float(value) for value in budgets["retention_ratios"]]
        if ratios != sorted(set(ratios), reverse=True) or ratios[0] != 1.0 or ratios[-1] <= 0:
            raise ConfigError("budgets.retention_ratios must be unique, start at 1.0 and decrease")
        schedule = budgets["schedule"]
        for name in ("probabilities", "warmup_probabilities"):
            values = [float(value) for value in schedule[name]]
            if len(values) != len(ratios) or abs(sum(values) - 1.0) > 1e-6 or min(values) < 0:
                raise ConfigError(f"budgets.schedule.{name} must be a distribution over the ratios")
    elif mode == "fixed":
        ratio = float(budgets["retention_ratio"])
        if not 0 < ratio < 1:
            raise ConfigError("budgets.retention_ratio must be in (0, 1) for fixed-budget training")
    else:
        raise ConfigError("budgets.mode must be 'schedule' or 'fixed'")
    if int(budgets["minimum_tokens"]) < 1 or int(budgets["rounding_multiple"]) < 1:
        raise ConfigError("budgets.minimum_tokens and budgets.rounding_multiple must be positive")

    objective = config["objective"]
    if float(objective["lambda_retained"]) < 0 or float(objective["lambda_answer"]) < 0:
        raise ConfigError("Objective coefficients must be non-negative")
    cbcg = objective["cbcg"]
    if not 0 < float(cbcg["gamma_min"]) < 1 or float(cbcg["tau"]) <= 0:
        raise ConfigError("CBCG requires 0 < gamma_min < 1 and tau > 0")
    phr = objective["phr"]
    if not 0 < float(phr["weight_floor"]) <= 1 or float(phr["saturation"]) <= 0:
        raise ConfigError("PHR requires 0 < weight_floor <= 1 and saturation > 0")
    if int(phr["num_masks"]) <= 0 or not 0 < float(phr["mask_ratio"]) <= 1:
        raise ConfigError("PHR requires num_masks > 0 and mask_ratio in (0, 1]")

    training = config["training"]
    if int(training["max_steps"]) <= 0:
        raise ConfigError("training.max_steps must be positive")
    horizon = int(training.get("learning_rate_horizon_steps") or training["max_steps"])
    if horizon < int(training["max_steps"]):
        raise ConfigError("training.learning_rate_horizon_steps cannot be below max_steps")
    for name in ("effective_global_batch_size", "micro_batch_size_per_gpu"):
        if int(training[name]) <= 0:
            raise ConfigError(f"training.{name} must be positive")
    wandb = training.get("tracking", {}).get("wandb", {})
    if {"api_key", "key", "token"} & {str(name).lower() for name in wandb}:
        raise ConfigError("Tracker credentials belong in the environment, not in configuration")


def save_resolved_config(config: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    temporary.replace(path)
