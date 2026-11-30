"""torchrun process-group helpers (one process per GPU)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    device: str = "cpu"
    backend: str = "nccl"

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def collective_device(self) -> str:
        return "cpu" if self.backend == "gloo" else self.device

    def barrier(self) -> None:
        if not self.enabled:
            return
        import torch.distributed as dist

        if self.backend == "nccl" and self.device.startswith("cuda:"):
            dist.barrier(device_ids=[self.local_rank])
        else:
            dist.barrier()

    def broadcast_int(self, value: int, source: int = 0) -> int:
        if not self.enabled:
            return int(value)
        import torch
        import torch.distributed as dist

        tensor = torch.tensor([value], dtype=torch.long, device=self.collective_device)
        dist.broadcast(tensor, src=source)
        return int(tensor.item())

    def close(self) -> None:
        if not self.enabled:
            return
        import torch.distributed as dist

        if dist.is_initialized():
            dist.destroy_process_group()


def initialize_distributed(backend: str = "nccl", tf32: bool = True) -> DistributedContext:
    """Bind this process to ``LOCAL_RANK`` and join the torchrun process group."""

    import torch
    import torch.distributed as dist

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    else:
        device = "cpu"
        if backend == "nccl" and world_size > 1:
            raise RuntimeError("NCCL was requested but CUDA is unavailable")
        backend = "gloo"
    if world_size > 1 and not dist.is_initialized():
        kwargs = {"backend": backend, "init_method": "env://"}
        if backend == "nccl":
            kwargs["device_id"] = torch.device(device)
        dist.init_process_group(**kwargs)
    return DistributedContext(rank=rank, local_rank=local_rank, world_size=world_size,
                              device=device, backend=backend)


def seed_everything(seed: int, rank: int = 0) -> None:
    import random

    import numpy as np
    import torch

    combined = int(seed) + int(rank)
    random.seed(combined)
    np.random.seed(combined)
    torch.manual_seed(combined)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(combined)
