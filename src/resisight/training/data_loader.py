"""Cache-backed training data with length-bucketed, rank-sliced global batches."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

from ..data.cache import CacheRecord, ShardedTensorCacheReader
from ..utils import deterministic_shuffle


class CachedRecords:
    """Map-style dataset of cache records, in cache (= manifest) order."""

    def __init__(self, reader: ShardedTensorCacheReader, sample_ids: Sequence[str]) -> None:
        self.reader = reader
        self.sample_ids = tuple(sample_ids)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> CacheRecord:
        return self.reader[self.sample_ids[index]]


def length_bucketed_batches(lengths: Sequence[int], batch_size: int, key: int,
                            bucket_size_multiplier: int = 32) -> Iterator[list[int]]:
    """Shuffle contiguous buckets, sort each by length, and emit shuffled fixed-size batches.

    Buckets are contiguous in cache order, so a bucket touches few cache shards.
    """

    indices = list(range(len(lengths)))
    paired = list(zip(indices, lengths, strict=True))
    bucket_size = max(batch_size, batch_size * bucket_size_multiplier)
    buckets = [paired[start:start + bucket_size] for start in range(0, len(paired), bucket_size)]
    for bucket_index, raw in enumerate(deterministic_shuffle(buckets, key)):
        bucket = sorted(raw, key=lambda item: item[1], reverse=True)
        batches = [[item[0] for item in bucket[index:index + batch_size]]
                   for index in range(0, len(bucket), batch_size)]
        yield from deterministic_shuffle(batches, key + 1 + bucket_index)


class DistributedLengthBucketBatchSampler:
    """Build complete global batches, then give each rank its slice.

    Every rank therefore sees the same number of microbatches per epoch, and the
    examples processed together at one step have similar visual lengths. Incomplete
    global batches are dropped.
    """

    def __init__(self, lengths: Sequence[int], *, per_rank_batch_size: int, rank: int,
                 world_size: int, key: int, bucket_size_multiplier: int = 32) -> None:
        if not lengths or per_rank_batch_size <= 0 or not 0 <= rank < world_size:
            raise ValueError("Invalid length-bucket sampler configuration")
        self.lengths = tuple(int(value) for value in lengths)
        self.per_rank_batch_size = int(per_rank_batch_size)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.key = int(key)
        self.bucket_size_multiplier = int(bucket_size_multiplier)
        self.epoch = 0
        self._global_batch_size = self.per_rank_batch_size * self.world_size

    def __len__(self) -> int:
        return len(self.lengths) // self._global_batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[list[int]]:
        for global_batch in length_bucketed_batches(self.lengths, self._global_batch_size,
                                                    self.key + self.epoch, self.bucket_size_multiplier):
            if len(global_batch) != self._global_batch_size:
                continue
            start = self.rank * self.per_rank_batch_size
            yield global_batch[start:start + self.per_rank_batch_size]


def _identity_collate(records: Sequence[CacheRecord]) -> list[CacheRecord]:
    return list(records)


def training_loader(reader: ShardedTensorCacheReader, sample_ids: Sequence[str], *, config: dict[str, Any],
                    rank: int, world_size: int) -> Any:
    from torch.utils.data import DataLoader

    data, training = config["data"], config["training"]
    sampler = DistributedLengthBucketBatchSampler(
        [reader.visual_token_count(identifier) for identifier in sample_ids],
        per_rank_batch_size=int(training["micro_batch_size_per_gpu"]),
        rank=rank,
        world_size=world_size,
        key=int(training["seed"]),
        bucket_size_multiplier=int(data.get("bucket_size_multiplier", 32)),
    )
    if len(sampler) == 0:
        raise ValueError("The training data has fewer examples than one global batch")
    workers = max(0, int(data.get("dataloader_workers", 2)))
    return DataLoader(
        CachedRecords(reader, sample_ids),
        batch_sampler=sampler,
        collate_fn=_identity_collate,
        num_workers=workers,
        pin_memory=bool(data.get("pin_memory", True)),
        persistent_workers=workers > 0,
    )


__all__ = ["CachedRecords", "DistributedLengthBucketBatchSampler", "length_bucketed_batches", "training_loader"]
