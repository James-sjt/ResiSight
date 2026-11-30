"""Exponential moving average of the trainable (LoRA) parameters.

Only parameters with ``requires_grad`` are tracked, so the frozen 9B base is never
duplicated. :meth:`AdapterEMA.average_parameters` temporarily installs the EMA
weights for the stop-gradient teacher passes and always restores the current ones.
The EMA is updated only after a successful optimizer step.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import torch


class AdapterEMA:
    def __init__(self, model: Any, *, decay: float, storage_dtype: Any = torch.float32) -> None:
        if not 0.0 <= decay < 1.0 or not math.isfinite(decay):
            raise ValueError("EMA decay must be finite and in [0, 1)")
        self.decay = float(decay)
        self.storage_dtype = storage_dtype
        self.num_updates = 0
        self._active = False
        self.shadow: dict[str, Any] = {
            name: parameter.detach().to(dtype=storage_dtype, copy=True)
            for name, parameter in self._selected_parameters(model)
        }
        if not self.shadow:
            raise ValueError("AdapterEMA found no trainable parameters")

    @staticmethod
    def _selected_parameters(model: Any) -> list[tuple[str, Any]]:
        return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]

    def _parameters(self, model: Any) -> dict[str, Any]:
        parameters = dict(self._selected_parameters(model))
        if set(parameters) != set(self.shadow):
            raise ValueError("EMA and model trainable parameters disagree")
        return parameters

    def update(self, model: Any) -> None:
        if self._active:
            raise RuntimeError("Cannot update the EMA while its parameters are installed")
        parameters = self._parameters(model)
        self.num_updates += 1
        with torch.no_grad():
            for name, shadow in self.shadow.items():
                current = parameters[name].detach().to(device=shadow.device, dtype=shadow.dtype,
                                                       non_blocking=True)
                shadow.mul_(self.decay).add_(current, alpha=1.0 - self.decay)

    @contextmanager
    def average_parameters(self, model: Any) -> Iterator[None]:
        """Temporarily expose the EMA adapter through ``model``."""

        if self._active:
            raise RuntimeError("AdapterEMA contexts cannot be nested")
        parameters = self._parameters(model)
        swapped: list[str] = []
        backups: dict[str, Any] = {}
        self._active = True
        try:
            with torch.no_grad():
                for name, shadow in self.shadow.items():
                    parameter = parameters[name]
                    if parameter.device == shadow.device and parameter.dtype == shadow.dtype:
                        parameter.data, self.shadow[name] = shadow, parameter.data
                        swapped.append(name)
                    else:
                        backups[name] = parameter.detach().clone()
                        parameter.copy_(shadow.to(device=parameter.device, dtype=parameter.dtype))
            yield
        finally:
            with torch.no_grad():
                for name in reversed(tuple(self.shadow)):
                    parameter = parameters[name]
                    if name in swapped:
                        parameter.data, self.shadow[name] = self.shadow[name], parameter.data
                    elif name in backups:
                        parameter.copy_(backups[name])
            self._active = False

    def current_state_dict(self, model: Any) -> dict[str, Any]:
        """CPU copy of the live trainable tensors."""

        return {name: value.detach().cpu().clone() for name, value in self._parameters(model).items()}

    def load_current_state_dict(self, model: Any, state: Mapping[str, Any]) -> None:
        parameters = self._parameters(model)
        if set(state) != set(parameters):
            raise ValueError("Adapter state does not match the model's trainable parameters")
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {name: value.detach().cpu().clone() for name, value in self.shadow.items()},
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        incoming = state["shadow"]
        if set(incoming) != set(self.shadow):
            raise ValueError("EMA checkpoint does not match the model's trainable parameters")
        with torch.no_grad():
            for name, destination in self.shadow.items():
                destination.copy_(incoming[name].to(device=destination.device, dtype=destination.dtype))
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])


__all__ = ["AdapterEMA"]
