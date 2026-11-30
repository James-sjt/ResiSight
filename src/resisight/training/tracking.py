"""Optional Weights & Biases logging on global rank zero.

Credentials come from ``WANDB_API_KEY`` or the local W&B login, never from the
configuration. Local ``metrics.jsonl`` remains the durable training record.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


class WandbLogger:
    def __init__(self, run: Any) -> None:
        self.run = run

    def log(self, step: int, metrics: Mapping[str, float]) -> None:
        self.run.log({"trainer/global_step": int(step), **{key: float(value) for key, value in metrics.items()}})

    def finish(self, *, exit_code: int) -> None:
        self.run.finish(exit_code=int(exit_code))


def init_wandb(config: Mapping[str, Any], *, output_dir: Path, resumed: bool) -> WandbLogger | None:
    settings = config["training"].get("tracking", {}).get("wandb", {})
    if not settings.get("enabled", False):
        return None
    try:
        import wandb
    except ImportError as error:  # pragma: no cover - optional dependency
        raise RuntimeError("W&B logging is enabled but wandb is not installed") from error
    (output_dir / "wandb").mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=settings.get("project"),
        entity=settings.get("entity"),
        name=settings.get("name"),
        group=settings.get("group"),
        mode=settings.get("mode", "online"),
        dir=str(output_dir),
        id=settings.get("run_id"),
        resume="allow" if resumed else None,
        config=dict(config),
    )
    run.define_metric("trainer/global_step")
    run.define_metric("*", step_metric="trainer/global_step")
    return WandbLogger(run)


__all__ = ["WandbLogger", "init_wandb"]
