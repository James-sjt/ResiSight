"""Sharded, checksummed cache of frozen multimodal inputs.

The cache stores *projected* visual features that are ready to be inserted into the
decoder embedding stream, so training never runs the frozen vision tower. Per
example it also stores the prompt token layout, explicit four-row M-RoPE positions,
frozen text embeddings and the nested visual-token rank order. One content-neutral
"degraded" visual template is stored per image grid and referenced by key.

Tensors live in safetensors shards and all other structure in JSON sidecars. A
fingerprint of the tensor-affecting configuration guards against mixing caches.
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..utils import atomic_json_dump, file_sha256, stable_hash

CACHE_SCHEMA_VERSION = 1
MANIFEST_NAME = "manifest.json"
DEGRADED_MANIFEST_NAME = "degraded_manifest.json"


class CacheError(RuntimeError):
    """Base error for a feature-cache failure."""


class CacheCompatibilityError(CacheError):
    """Raised when a cache was produced by incompatible preprocessing."""


class CacheCorruptionError(CacheError):
    """Raised when committed cache data is missing or internally inconsistent."""


def _runtime() -> tuple[Any, Any, Any]:
    try:
        import torch
        from safetensors.torch import load_file, save_file
    except ImportError as error:  # pragma: no cover - minimal installs
        raise RuntimeError("Feature caching requires torch and safetensors") from error
    return torch, load_file, save_file


def cache_fingerprint(components: Mapping[str, Any]) -> str:
    return stable_hash({"schema_version": CACHE_SCHEMA_VERSION, "components": components})


def _jsonable(value: Any, *, name: str) -> Any:
    try:
        json.dumps(value, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must contain only JSON-serializable values") from error
    return value


def _as_spans(value: Sequence[Any] | None) -> tuple[tuple[int, int], ...]:
    if value is None:
        return ()
    result: list[tuple[int, int]] = []
    for span in value:
        if hasattr(span, "start") and hasattr(span, "end"):
            result.append((int(span.start), int(span.end)))
        elif isinstance(span, Mapping):
            result.append((int(span["start"]), int(span["end"])))
        else:
            result.append((int(span[0]), int(span[1])))
    return tuple(result)


@dataclass
class CacheRecord:
    """One cached image/prompt example (unbatched tensors).

    ``position_ids`` is ``[4, L]``: Qwen3.5 uses row 0 for causal positions and rows
    1-3 for temporal/height/width RoPE coordinates. ``text_embeddings`` holds the
    frozen input-table embeddings of all ``L - N`` non-visual tokens in sequence
    order. ``visual_token_indices`` are positions in the original length-``L``
    sequence and ``rank_order`` is a permutation of the ``N`` visual tokens.
    """

    sample_id: str
    input_ids: Any
    position_ids: Any
    visual_features: Any
    text_embeddings: Any | None = None
    attention_mask: Any | None = None
    mm_token_type_ids: Any | None = None
    visual_token_indices: Any | None = None
    visual_spans: Sequence[Any] = field(default_factory=tuple)
    image_grid_thw: Any | None = None
    rank_order: Any | None = None
    degraded_feature_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def spans(self) -> tuple[tuple[int, int], ...]:
        return _as_spans(self.visual_spans)

    @property
    def sequence_length(self) -> int:
        return int(self.input_ids.shape[-1])

    @property
    def num_visual_tokens(self) -> int:
        features = self.visual_features
        if isinstance(features, (list, tuple)):
            return sum(int(item.shape[0]) for item in features)
        if getattr(features, "ndim", None) == 3:
            return int(features.shape[0]) * int(features.shape[1])
        return int(features.shape[0])

    def validate(self) -> None:
        torch, _, _ = _runtime()
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("sample_id must be a non-empty string")
        input_ids = torch.as_tensor(self.input_ids)
        if input_ids.ndim != 1:
            raise ValueError(f"input_ids must be [L], got {tuple(input_ids.shape)}")
        length = int(input_ids.shape[0])
        position_ids = torch.as_tensor(self.position_ids)
        if tuple(position_ids.shape) != (4, length):
            raise ValueError(f"position_ids must be [4, {length}], got {tuple(position_ids.shape)}")
        for name in ("attention_mask", "mm_token_type_ids"):
            value = getattr(self, name)
            if value is not None and tuple(torch.as_tensor(value).shape) != (length,):
                raise ValueError(f"{name} must be [L] with L={length}")
        attention = (
            torch.ones(length, dtype=torch.long)
            if self.attention_mask is None
            else torch.as_tensor(self.attention_mask).to(dtype=torch.long)
        )
        expected_causal = (attention.cumsum(dim=0) - 1).masked_fill(attention == 0, 0)
        if not torch.equal(position_ids[0].to(device="cpu", dtype=torch.long), expected_causal.cpu()):
            raise ValueError("position_ids row 0 must equal attention_mask.cumsum(-1)-1")
        features = torch.as_tensor(self.visual_features)
        if features.ndim != 2 or int(features.shape[0]) == 0:
            raise ValueError("visual_features must be a non-empty [N, hidden_size] tensor")
        visual_count = int(features.shape[0])
        spans = self.spans
        previous_end = 0
        span_positions: list[int] = []
        for start, end in spans:
            if not 0 <= start < end <= length or start < previous_end:
                raise ValueError("visual_spans must be sorted, disjoint and within [0, L)")
            span_positions.extend(range(start, end))
            previous_end = end
        if spans and len(span_positions) != visual_count:
            raise ValueError("visual_spans lengths do not match the visual feature count")
        if self.visual_token_indices is not None:
            indices = [int(value) for value in torch.as_tensor(self.visual_token_indices).reshape(-1).tolist()]
            if len(indices) != visual_count or indices != sorted(set(indices)):
                raise ValueError("visual_token_indices must be N unique sorted positions")
            if spans and indices != span_positions:
                raise ValueError("visual_token_indices and visual_spans describe different positions")
        elif not spans:
            raise ValueError("Set visual_token_indices or visual_spans")
        if self.text_embeddings is not None:
            text = torch.as_tensor(self.text_embeddings)
            if tuple(text.shape) != (length - visual_count, int(features.shape[1])):
                raise ValueError("text_embeddings must be [L - N, hidden_size]")
        if self.rank_order is not None:
            order = torch.as_tensor(self.rank_order, dtype=torch.long).reshape(-1)
            if int(order.numel()) != visual_count or sorted(order.tolist()) != list(range(visual_count)):
                raise ValueError("rank_order must be a permutation of all visual-token indices")
        _jsonable(self.metadata, name="record metadata")

    def pin_memory(self) -> CacheRecord:
        """Page-locked copy used by the DataLoader for asynchronous device transfer."""

        return replace(self, **{
            name: getattr(self, name).pin_memory()
            for name in _TENSOR_FIELDS
            if getattr(self, name) is not None
        })


_TENSOR_FIELDS = (
    "input_ids",
    "position_ids",
    "visual_features",
    "text_embeddings",
    "attention_mask",
    "mm_token_type_ids",
    "visual_token_indices",
    "image_grid_thw",
    "rank_order",
)


@dataclass(frozen=True)
class CacheShard:
    tensor_file: str
    index_file: str
    count: int
    tensor_sha256: str
    index_sha256: str
    tensor_bytes: int

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CacheShard:
        return cls(
            tensor_file=str(value["tensor_file"]),
            index_file=str(value["index_file"]),
            count=int(value["count"]),
            tensor_sha256=str(value["tensor_sha256"]),
            index_sha256=str(value["index_sha256"]),
            tensor_bytes=int(value["tensor_bytes"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_file": self.tensor_file,
            "index_file": self.index_file,
            "count": self.count,
            "tensor_sha256": self.tensor_sha256,
            "index_sha256": self.index_sha256,
            "tensor_bytes": self.tensor_bytes,
        }


@dataclass(frozen=True)
class CacheManifest:
    fingerprint: str
    fingerprint_components: dict[str, Any]
    shards: tuple[CacheShard, ...]
    num_records: int
    schema_version: int = CACHE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CacheManifest:
        try:
            if int(value["schema_version"]) != CACHE_SCHEMA_VERSION:
                raise CacheCompatibilityError("Unsupported cache schema")
            manifest = cls(
                fingerprint=str(value["fingerprint"]),
                fingerprint_components=dict(value["fingerprint_components"]),
                shards=tuple(CacheShard.from_dict(item) for item in value.get("shards", [])),
                num_records=int(value.get("num_records", 0)),
            )
        except (KeyError, TypeError, ValueError) as error:
            if isinstance(error, CacheCompatibilityError):
                raise
            raise CacheCorruptionError("Malformed cache manifest") from error
        if manifest.fingerprint != cache_fingerprint(manifest.fingerprint_components):
            raise CacheCorruptionError("Cache manifest fingerprint does not match its components")
        return manifest

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "fingerprint": self.fingerprint,
            "fingerprint_components": self.fingerprint_components,
            "num_records": self.num_records,
            "shards": [shard.to_dict() for shard in self.shards],
        }


def load_manifest(path: str | Path) -> CacheManifest:
    root = Path(path)
    manifest_path = root if root.name == MANIFEST_NAME else root / MANIFEST_NAME
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise CacheCorruptionError(f"Cache manifest does not exist: {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise CacheCorruptionError(f"Invalid cache manifest JSON: {manifest_path}") from error
    return CacheManifest.from_dict(value)


class _WriterLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle: Any | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="utf-8")
        try:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (ImportError, BlockingIOError) as error:
            self.handle.close()
            self.handle = None
            raise CacheError(f"Another process is writing cache {self.path.parent}") from error

    def release(self) -> None:
        if self.handle is None:
            return
        try:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


def _cpu_tensor(value: Any, torch: Any) -> Any:
    tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
    # Clone so safetensors never sees aliased storage.
    return tensor.detach().to(device="cpu").contiguous().clone()


class ShardedTensorCacheWriter:
    """Append records to resumable, atomically committed safetensor shards."""

    def __init__(
        self,
        root: str | Path,
        *,
        fingerprint_components: Mapping[str, Any],
        max_records_per_shard: int = 128,
        max_shard_bytes: int = 512 * 1024 * 1024,
        resume: bool = True,
    ) -> None:
        components = dict(fingerprint_components)
        _jsonable(components, name="fingerprint_components")
        if max_records_per_shard <= 0 or max_shard_bytes <= 0:
            raise ValueError("Shard limits must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = _WriterLock(self.root / ".writer.lock")
        self._lock.acquire()
        self.max_records_per_shard = int(max_records_per_shard)
        self.max_shard_bytes = int(max_shard_bytes)
        self.fingerprint_components = components
        self.fingerprint = cache_fingerprint(components)
        self._pending_tensors: dict[str, Any] = {}
        self._pending_records: list[dict[str, Any]] = []
        self._pending_bytes = 0
        self._closed = False
        self._ids: set[str] = set()
        try:
            if (self.root / MANIFEST_NAME).exists():
                if not resume:
                    raise CacheError(f"Cache already exists: {self.root}")
                manifest = load_manifest(self.root)
                if manifest.fingerprint != self.fingerprint:
                    raise CacheCompatibilityError("Existing cache was built with a different configuration")
                self._shards = list(manifest.shards)
                for shard in self._shards:
                    index = json.loads((self.root / shard.index_file).read_text(encoding="utf-8"))
                    self._ids.update(str(item["sample_id"]) for item in index["records"])
            else:
                if any(path.name != ".writer.lock" for path in self.root.iterdir()):
                    raise CacheError(f"Refusing to create a cache in a non-empty directory: {self.root}")
                self._shards = []
                self._write_manifest()
        except Exception:
            self._lock.release()
            raise

    @property
    def sample_ids(self) -> set[str]:
        return set(self._ids)

    def _write_manifest(self) -> None:
        manifest = CacheManifest(
            fingerprint=self.fingerprint,
            fingerprint_components=self.fingerprint_components,
            shards=tuple(self._shards),
            num_records=sum(shard.count for shard in self._shards),
        )
        atomic_json_dump(manifest.to_dict(), self.root / MANIFEST_NAME)

    def append(self, record: CacheRecord) -> None:
        if self._closed:
            raise CacheError("Cannot append to a closed cache writer")
        record.validate()
        if record.sample_id in self._ids:
            raise CacheError(f"Duplicate cache sample id: {record.sample_id!r}")
        torch, _, _ = _runtime()
        tensors = {name: _cpu_tensor(getattr(record, name), torch)
                   for name in _TENSOR_FIELDS if getattr(record, name) is not None}
        size = sum(int(value.numel()) * int(value.element_size()) for value in tensors.values())
        if self._pending_records and (
            len(self._pending_records) >= self.max_records_per_shard
            or self._pending_bytes + size > self.max_shard_bytes
        ):
            self.flush()
        prefix = f"r{len(self._pending_records):06d}"
        specs: dict[str, Any] = {}
        for name in _TENSOR_FIELDS:
            if name in tensors:
                key = f"{prefix}.{name}"
                self._pending_tensors[key] = tensors[name]
                specs[name] = {"kind": "tensor", "key": key}
            else:
                specs[name] = None
        self._pending_records.append({
            "sample_id": record.sample_id,
            "sequence_length": record.sequence_length,
            "visual_token_count": record.num_visual_tokens,
            "visual_spans": [list(span) for span in record.spans],
            "degraded_feature_key": record.degraded_feature_key,
            "metadata": _jsonable(record.metadata, name="record metadata"),
            "tensors": specs,
        })
        self._pending_bytes += size
        self._ids.add(record.sample_id)

    def flush(self) -> None:
        if not self._pending_records:
            return
        _, _, save_file = _runtime()
        stem = f"shard-{len(self._shards):05d}"
        tensor_path = self.root / f"{stem}.safetensors"
        index_path = self.root / f"{stem}.index.json"
        temporary_tensor = self.root / f".{stem}.safetensors.tmp-{os.getpid()}"
        temporary_index = self.root / f".{stem}.index.json.tmp-{os.getpid()}"
        if tensor_path.exists() or index_path.exists():
            raise CacheError(f"Refusing to overwrite existing shard {stem}")
        try:
            save_file(self._pending_tensors, str(temporary_tensor), metadata={
                "schema_version": str(CACHE_SCHEMA_VERSION), "fingerprint": self.fingerprint})
            with temporary_index.open("w", encoding="utf-8") as handle:
                json.dump({"schema_version": CACHE_SCHEMA_VERSION, "fingerprint": self.fingerprint,
                           "records": self._pending_records}, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            temporary_tensor.replace(tensor_path)
            temporary_index.replace(index_path)
        finally:
            for temporary in (temporary_tensor, temporary_index):
                if temporary.exists():
                    temporary.unlink()
        self._shards.append(CacheShard(
            tensor_file=tensor_path.name,
            index_file=index_path.name,
            count=len(self._pending_records),
            tensor_sha256=file_sha256(tensor_path),
            index_sha256=file_sha256(index_path),
            tensor_bytes=tensor_path.stat().st_size,
        ))
        self._write_manifest()
        self._pending_tensors = {}
        self._pending_records = []
        self._pending_bytes = 0

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush()
        finally:
            self._closed = True
            self._lock.release()

    def __enter__(self) -> ShardedTensorCacheWriter:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            self._closed = True
            self._lock.release()


def _decode_tensor(specification: Any, tensors: Mapping[str, Any]) -> Any:
    if specification is None:
        return None
    if specification.get("kind") != "tensor":
        raise CacheCorruptionError("Unsupported cache tensor specification")
    try:
        return tensors[specification["key"]]
    except KeyError as error:
        raise CacheCorruptionError(f"Tensor {specification['key']!r} is absent from its shard") from error


class ShardedTensorCacheReader(Sequence[CacheRecord]):
    """Random-access reader with a bounded LRU of decoded shards."""

    def __init__(
        self,
        root: str | Path,
        *,
        verify_checksums: bool = False,
        max_loaded_shards: int = 1,
        device: str = "cpu",
    ) -> None:
        if max_loaded_shards <= 0:
            raise ValueError("max_loaded_shards must be positive")
        self.root = Path(root)
        self.manifest = load_manifest(self.root)
        self.max_loaded_shards = int(max_loaded_shards)
        self.device = device
        self._indices: list[tuple[int, dict[str, Any]]] = []
        self._by_id: dict[str, int] = {}
        self._loaded: OrderedDict[int, Mapping[str, Any]] = OrderedDict()
        for shard_index, shard in enumerate(self.manifest.shards):
            tensor_path = self.root / shard.tensor_file
            index_path = self.root / shard.index_file
            if not tensor_path.is_file() or not index_path.is_file():
                raise CacheCorruptionError(f"Files for shard {shard_index} are missing")
            if verify_checksums and (
                file_sha256(tensor_path) != shard.tensor_sha256
                or file_sha256(index_path) != shard.index_sha256
            ):
                raise CacheCorruptionError(f"Checksum mismatch in shard {shard_index}")
            index_value = json.loads(index_path.read_text(encoding="utf-8"))
            if index_value.get("fingerprint") != self.manifest.fingerprint:
                raise CacheCompatibilityError(f"Index fingerprint mismatch in shard {shard_index}")
            records = list(index_value["records"])
            if len(records) != shard.count:
                raise CacheCorruptionError(f"Record-count mismatch in shard {shard_index}")
            for specification in records:
                identifier = str(specification["sample_id"])
                if identifier in self._by_id:
                    raise CacheCorruptionError(f"Duplicate sample id {identifier!r}")
                self._by_id[identifier] = len(self._indices)
                self._indices.append((shard_index, specification))
        if len(self._indices) != self.manifest.num_records:
            raise CacheCorruptionError("Manifest record count does not match shard indices")

    @property
    def fingerprint(self) -> str:
        return self.manifest.fingerprint

    @property
    def sample_ids(self) -> tuple[str, ...]:
        return tuple(self._by_id)

    def visual_token_count(self, identifier: str) -> int:
        """Read one visual length from the JSON index without loading tensors."""

        return int(self._indices[self._by_id[identifier]][1]["visual_token_count"])

    def _load_shard(self, shard_index: int) -> Mapping[str, Any]:
        if shard_index in self._loaded:
            self._loaded.move_to_end(shard_index)
            return self._loaded[shard_index]
        _, load_file, _ = _runtime()
        tensors = load_file(str(self.root / self.manifest.shards[shard_index].tensor_file), device=self.device)
        self._loaded[shard_index] = tensors
        while len(self._loaded) > self.max_loaded_shards:
            self._loaded.popitem(last=False)
        return tensors

    def _decode(self, item_index: int) -> CacheRecord:
        shard_index, specification = self._indices[item_index]
        tensors = self._load_shard(shard_index)
        specs = specification["tensors"]
        record = CacheRecord(
            sample_id=str(specification["sample_id"]),
            visual_spans=tuple(tuple(span) for span in specification.get("visual_spans", [])),
            degraded_feature_key=specification.get("degraded_feature_key"),
            metadata=dict(specification.get("metadata", {})),
            **{name: _decode_tensor(specs.get(name), tensors) for name in _TENSOR_FIELDS},
        )
        record.validate()
        return record

    def __getitem__(self, index: int | str) -> CacheRecord:  # type: ignore[override]
        if isinstance(index, str):
            try:
                index = self._by_id[index]
            except KeyError as error:
                raise KeyError(f"No cached sample {index!r}") from error
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._decode(index)

    def __len__(self) -> int:
        return len(self._indices)

    def __iter__(self) -> Iterator[CacheRecord]:
        for index in range(len(self)):
            yield self._decode(index)

    def close(self) -> None:
        self._loaded.clear()

    def __enter__(self) -> ShardedTensorCacheReader:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


def degraded_feature_key(image_grid_thw: Any, degradation: Mapping[str, Any], *,
                         feature_space_fingerprint: str | None = None) -> str:
    """Stable key of the reusable content-neutral template for one image grid."""

    grid = image_grid_thw.detach().to(device="cpu").tolist() if hasattr(image_grid_thw, "detach") \
        else (image_grid_thw.tolist() if hasattr(image_grid_thw, "tolist") else image_grid_thw)
    return "degraded:" + stable_hash({
        "grid_thw": grid,
        "degradation": dict(degradation),
        "feature_space_fingerprint": feature_space_fingerprint,
    })


class DegradedFeatureStoreWriter:
    """Atomic, deduplicated store of degraded projected features, one file per grid."""

    def __init__(self, root: str | Path, *, fingerprint: str, resume: bool = True) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = _WriterLock(self.root / ".degraded-writer.lock")
        self._lock.acquire()
        self._closed = False
        self.fingerprint = fingerprint
        self._entries: dict[str, dict[str, Any]] = {}
        path = self.root / DEGRADED_MANIFEST_NAME
        try:
            if path.exists():
                if not resume:
                    raise CacheError(f"Degraded feature store already exists: {self.root}")
                value = json.loads(path.read_text(encoding="utf-8"))
                if str(value["fingerprint"]) != self.fingerprint:
                    raise CacheCompatibilityError("Degraded feature-store fingerprint mismatch")
                self._entries = {str(key): dict(item) for key, item in value["entries"].items()}
            else:
                self._write_manifest()
        except Exception:
            self._lock.release()
            raise

    def _write_manifest(self) -> None:
        atomic_json_dump({"schema_version": CACHE_SCHEMA_VERSION, "fingerprint": self.fingerprint,
                          "entries": self._entries}, self.root / DEGRADED_MANIFEST_NAME)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self._entries

    @property
    def entries(self) -> dict[str, dict[str, Any]]:
        return dict(self._entries)

    def append(self, key: str, visual_features: Any) -> bool:
        """Commit ``key`` once; return ``False`` when it already exists."""

        if self._closed:
            raise CacheError("Cannot append to a closed degraded feature store")
        torch, load_file, save_file = _runtime()
        tensor = _cpu_tensor(visual_features, torch)
        if tensor.ndim != 2 or int(tensor.shape[0]) == 0:
            raise ValueError("Degraded visual features must be a non-empty [N, D] tensor")
        if key in self._entries:
            existing = load_file(str(self.root / self._entries[key]["file"]), device="cpu")["visual_features"]
            if existing.dtype != tensor.dtype or not torch.equal(existing, tensor):
                raise CacheError(f"Degraded feature key collision for {key!r}")
            return False
        filename = f"template-{stable_hash(key)[:32]}.safetensors"
        target = self.root / filename
        temporary = self.root / f".{filename}.tmp-{os.getpid()}"
        try:
            save_file({"visual_features": tensor}, str(temporary), metadata={
                "schema_version": str(CACHE_SCHEMA_VERSION), "fingerprint": self.fingerprint, "key": key})
            temporary.replace(target)
        finally:
            if temporary.exists():
                temporary.unlink()
        self._entries[key] = {
            "file": filename,
            "sha256": file_sha256(target),
            "bytes": target.stat().st_size,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).removeprefix("torch."),
        }
        self._write_manifest()
        return True

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._lock.release()

    def __enter__(self) -> DegradedFeatureStoreWriter:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


class DegradedFeatureStoreReader(Mapping[str, Any]):
    """Key-to-tensor resolver accepted by :class:`~resisight.model.QwenCompressedModel`."""

    def __init__(self, root: str | Path, *, expected_fingerprint: str | None = None,
                 verify_checksums: bool = False, max_loaded_templates: int = 8,
                 device: str = "cpu") -> None:
        self.root = Path(root)
        path = self.root / DEGRADED_MANIFEST_NAME
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise CacheCorruptionError(f"Missing degraded feature manifest: {path}") from error
        self.fingerprint = str(value["fingerprint"])
        if expected_fingerprint is not None and self.fingerprint != expected_fingerprint:
            raise CacheCompatibilityError("Degraded feature-store fingerprint mismatch")
        self._entries = {str(key): dict(item) for key, item in value["entries"].items()}
        self.device = device
        self.max_loaded_templates = int(max_loaded_templates)
        self._loaded: OrderedDict[str, Any] = OrderedDict()
        if verify_checksums:
            for key, entry in self._entries.items():
                file = self.root / entry["file"]
                if not file.is_file() or file_sha256(file) != entry["sha256"]:
                    raise CacheCorruptionError(f"Checksum mismatch for degraded template {key!r}")

    def __getitem__(self, key: str) -> Any:
        if key in self._loaded:
            self._loaded.move_to_end(key)
            return self._loaded[key]
        try:
            entry = self._entries[key]
        except KeyError as error:
            raise KeyError(f"Unknown degraded feature key {key!r}") from error
        _, load_file, _ = _runtime()
        tensor = load_file(str(self.root / entry["file"]), device=self.device)["visual_features"]
        if list(tensor.shape) != list(entry["shape"]):
            raise CacheCorruptionError(f"Shape mismatch for degraded template {key!r}")
        self._loaded[key] = tensor
        while len(self._loaded) > self.max_loaded_templates:
            self._loaded.popitem(last=False)
        return tensor

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def __call__(self, key: str) -> Any:
        return self[key]

    def close(self) -> None:
        self._loaded.clear()

    def __enter__(self) -> DegradedFeatureStoreReader:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()


def record_to_device(record: CacheRecord, device: Any) -> CacheRecord:
    """Move the tensors needed for sequence reconstruction to ``device``."""

    non_blocking = str(device).startswith("cuda")

    def move(value: Any) -> Any:
        return None if value is None else value.to(device=device, non_blocking=non_blocking)

    return replace(
        record,
        input_ids=move(record.input_ids),
        position_ids=move(record.position_ids),
        visual_features=move(record.visual_features),
        text_embeddings=move(record.text_embeddings),
        attention_mask=move(record.attention_mask),
        mm_token_type_ids=move(record.mm_token_type_ids),
        visual_token_indices=move(record.visual_token_indices),
        rank_order=move(record.rank_order),
    )


__all__ = [
    "CACHE_SCHEMA_VERSION",
    "CacheCompatibilityError",
    "CacheCorruptionError",
    "CacheError",
    "CacheManifest",
    "CacheRecord",
    "DegradedFeatureStoreReader",
    "DegradedFeatureStoreWriter",
    "ShardedTensorCacheReader",
    "ShardedTensorCacheWriter",
    "cache_fingerprint",
    "degraded_feature_key",
    "load_manifest",
    "record_to_device",
]
