"""
Metadata system for the FBC (Frame Binary Container) format.

The ``Metadata`` protocol defines the interface every metadata type must
implement.  Built-in types (PixelVideoMeta, PointTracksMeta, …) are
registered automatically.  Users can register their own with
``register_metadata``.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

from .dtype import PrimitiveDType

# ──────────────────────────────────────────────────────────────────────────
# Protocol — every metadata type must satisfy this interface
# ──────────────────────────────────────────────────────────────────────────

class Metadata:
    """
    Abstract base that all metadata types must implement.

    Required properties: type, version, frame_byte_size, chunk_frames, fps.
    Required methods:    to_dict, encode_frame, decode_frame.

    Each concrete subclass must also provide a ``from_dict`` classmethod
    so the registry can deserialise it from JSON.
    """

    @property
    def type(self) -> str:
        raise NotImplementedError

    @property
    def version(self) -> int:
        raise NotImplementedError

    @property
    def frame_byte_size(self) -> int:
        raise NotImplementedError

    @property
    def chunk_frames(self) -> int:
        raise NotImplementedError

    @property
    def fps(self) -> float:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Metadata:
        raise NotImplementedError

    def encode_frame(self, data: Any) -> bytes:
        """Convert structured frame data to raw bytes."""
        raise NotImplementedError

    def decode_frame(self, raw: bytes) -> Any:
        """Convert raw bytes to structured frame data."""
        raise NotImplementedError


# ──────────────────────────────────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────────────────────────────────

_REGISTRY: Dict[str, Type[Metadata]] = {}


def register_metadata(type_name: str) -> Callable[[Type[Metadata]], Type[Metadata]]:
    """Class decorator: ``@register_metadata("my_type")``."""
    def _decorator(cls: Type[Metadata]) -> Type[Metadata]:
        _REGISTRY[type_name] = cls
        return cls
    return _decorator


def metadata_from_dict(d: Dict[str, Any]) -> Metadata:
    """Instantiate the right Metadata subclass from a JSON-derived dict."""
    type_name = d.get("type", "")
    cls = _REGISTRY.get(type_name)
    if cls is None:
        return GenericMeta.from_dict(d)
    return cls.from_dict(d)


def registered_types() -> List[str]:
    """Return all registered type names."""
    return sorted(_REGISTRY.keys())


# ──────────────────────────────────────────────────────────────────────────
# JSON serialisation helpers (used by writer / reader)
# ──────────────────────────────────────────────────────────────────────────

def metadata_to_json_bytes(meta: Metadata) -> bytes:
    return json.dumps(meta.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")


def metadata_from_json_bytes(data: bytes) -> Metadata:
    return metadata_from_dict(json.loads(data))


# ──────────────────────────────────────────────────────────────────────────
# Shared helpers
# ──────────────────────────────────────────────────────────────────────────

def _pack_flat(dt: PrimitiveDType, values: List[Any]) -> bytes:
    """Pack a flat list of values to little-endian bytes."""
    fmt = f"<{len(values)}{dt.struct_char}"
    return struct.pack(fmt, *values)


def _unpack_flat(dt: PrimitiveDType, raw: bytes) -> List[Any]:
    """Unpack little-endian bytes to a flat list of values."""
    n = len(raw) // dt.itemsize
    fmt = f"<{n}{dt.struct_char}"
    return list(struct.unpack(fmt, raw))


# ──────────────────────────────────────────────────────────────────────────
# Chunk index entry + parsed header (unchanged structural types)
# ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ChunkIndexEntry:
    start_frame: int
    frame_count: int
    byte_offset: int
    compressed_size: int
    uncompressed_size: int


@dataclass(frozen=True)
class ParsedHeader:
    version: int
    compressor_id: int
    frame_count: int
    chunk_count: int
    chunk_frames: int
    frame_byte_size: int


# ──────────────────────────────────────────────────────────────────────────
# Built-in metadata types
# ──────────────────────────────────────────────────────────────────────────

@register_metadata("pixel_video")
@dataclass
class PixelVideoMeta(Metadata):
    """Video where each pixel is a primitive scalar (masks, labels, …)."""
    width: int = 0
    height: int = 0
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("u1"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "pixel_video"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.width * self.height * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "width": self.width, "height": self.height,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> PixelVideoMeta:
        return cls(
            width=d["width"], height=d["height"],
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, pixels: Any) -> bytes:
        """Accepts flat list or 2-D list[list] of pixel values."""
        if isinstance(pixels, (bytes, bytearray)):
            return bytes(pixels)
        if isinstance(pixels, list) and pixels and isinstance(pixels[0], list):
            flat = [v for row in pixels for v in row]
        else:
            flat = list(pixels)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> List[List[Any]]:
        """Returns height × width 2-D list."""
        flat = _unpack_flat(self.dtype, raw)
        return [flat[i * self.width:(i + 1) * self.width] for i in range(self.height)]


@register_metadata("depth_map")
@dataclass
class DepthMapMeta(Metadata):
    """Per-pixel depth / disparity map."""
    width: int = 0
    height: int = 0
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("f4"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "depth_map"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.width * self.height * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "width": self.width, "height": self.height,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> DepthMapMeta:
        return cls(
            width=d["width"], height=d["height"],
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, pixels: Any) -> bytes:
        if isinstance(pixels, (bytes, bytearray)):
            return bytes(pixels)
        if isinstance(pixels, list) and pixels and isinstance(pixels[0], list):
            flat = [v for row in pixels for v in row]
        else:
            flat = list(pixels)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> List[List[Any]]:
        flat = _unpack_flat(self.dtype, raw)
        return [flat[i * self.width:(i + 1) * self.width] for i in range(self.height)]


@register_metadata("optical_flow")
@dataclass
class OpticalFlowMeta(Metadata):
    """Dense optical flow (2 components per pixel: u, v)."""
    width: int = 0
    height: int = 0
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("f4"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "optical_flow"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.width * self.height * 2 * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "width": self.width, "height": self.height, "components": 2,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> OpticalFlowMeta:
        return cls(
            width=d["width"], height=d["height"],
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, flow: Any) -> bytes:
        """Accepts flat list or height×width×2 nested list of (u,v) pairs."""
        if isinstance(flow, (bytes, bytearray)):
            return bytes(flow)
        flat: List[Any] = []
        if isinstance(flow, list) and flow and isinstance(flow[0], list):
            for row in flow:
                for pair in row:
                    flat.extend(pair)
        else:
            flat = list(flow)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> List[List[Tuple[Any, Any]]]:
        flat = _unpack_flat(self.dtype, raw)
        result: List[List[Tuple[Any, Any]]] = []
        idx = 0
        for _ in range(self.height):
            row: List[Tuple[Any, Any]] = []
            for _ in range(self.width):
                row.append((flat[idx], flat[idx + 1]))
                idx += 2
            result.append(row)
        return result


@register_metadata("point_tracks")
@dataclass
class PointTracksMeta(Metadata):
    """Per-frame point locations (2-D or 3-D tracking)."""
    num_points: int = 0
    point_dim: int = 2
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("f4"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "point_tracks"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.num_points * self.point_dim * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "num_points": self.num_points, "point_dim": self.point_dim,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> PointTracksMeta:
        return cls(
            num_points=d["num_points"], point_dim=d.get("point_dim", 2),
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, points: Any) -> bytes:
        """Accepts list of tuples/lists [[x,y,…], …] or flat list."""
        if isinstance(points, (bytes, bytearray)):
            return bytes(points)
        flat: List[Any] = []
        if isinstance(points, list) and points and isinstance(points[0], (list, tuple)):
            for pt in points:
                flat.extend(pt)
        else:
            flat = list(points)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> List[Tuple[Any, ...]]:
        flat = _unpack_flat(self.dtype, raw)
        return [
            tuple(flat[i * self.point_dim:(i + 1) * self.point_dim])
            for i in range(self.num_points)
        ]


@register_metadata("embeddings")
@dataclass
class EmbeddingsMeta(Metadata):
    """Per-frame embedding vectors."""
    embedding_dim: int = 0
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("f4"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "embeddings"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.embedding_dim * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "embedding_dim": self.embedding_dim,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> EmbeddingsMeta:
        return cls(
            embedding_dim=d["embedding_dim"],
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, vector: Any) -> bytes:
        if isinstance(vector, (bytes, bytearray)):
            return bytes(vector)
        return _pack_flat(self.dtype, list(vector))

    def decode_frame(self, raw: bytes) -> List[Any]:
        return _unpack_flat(self.dtype, raw)


@register_metadata("bounding_boxes")
@dataclass
class BoundingBoxesMeta(Metadata):
    """Fixed-capacity bounding-box arrays per frame."""
    max_objects: int = 0
    box_dim: int = 4
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("f4"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "bounding_boxes"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.max_objects * self.box_dim * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "max_objects": self.max_objects, "box_dim": self.box_dim,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> BoundingBoxesMeta:
        return cls(
            max_objects=d["max_objects"], box_dim=d.get("box_dim", 4),
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, boxes: Any) -> bytes:
        if isinstance(boxes, (bytes, bytearray)):
            return bytes(boxes)
        flat: List[Any] = []
        if isinstance(boxes, list) and boxes and isinstance(boxes[0], (list, tuple)):
            for box in boxes:
                flat.extend(box)
        else:
            flat = list(boxes)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> List[Tuple[Any, ...]]:
        flat = _unpack_flat(self.dtype, raw)
        return [
            tuple(flat[i * self.box_dim:(i + 1) * self.box_dim])
            for i in range(self.max_objects)
        ]


@register_metadata("scalar_signals")
@dataclass
class ScalarSignalsMeta(Metadata):
    """Time-series of scalar values."""
    num_channels: int = 0
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("f4"))
    _chunk_frames: int = 1
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return "scalar_signals"

    @property
    def version(self) -> int:
        return 1

    @property
    def frame_byte_size(self) -> int:
        return self.num_channels * self.dtype.itemsize

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "num_channels": self.num_channels,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ScalarSignalsMeta:
        return cls(
            num_channels=d["num_channels"],
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, values: Any) -> bytes:
        if isinstance(values, (bytes, bytearray)):
            return bytes(values)
        return _pack_flat(self.dtype, list(values))

    def decode_frame(self, raw: bytes) -> List[Any]:
        return _unpack_flat(self.dtype, raw)


# ──────────────────────────────────────────────────────────────────────────
# GenericMeta — fallback for unregistered / custom types
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class GenericMeta(Metadata):
    """Fallback for unknown or user-registered types without a class."""
    _type: str = ""
    _version: int = 1
    _frame_byte_size: int = 0
    _chunk_frames: int = 1
    _fps: float = 0.0
    dtype: PrimitiveDType = field(default_factory=lambda: PrimitiveDType("u1"))
    extra: Dict[str, Any] = field(default_factory=dict)
    user_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> str:
        return self._type

    @property
    def version(self) -> int:
        return self._version

    @property
    def frame_byte_size(self) -> int:
        return self._frame_byte_size

    @property
    def chunk_frames(self) -> int:
        return self._chunk_frames

    @property
    def fps(self) -> float:
        return self._fps

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "type": self.type, "version": self.version,
            "dtype": self.dtype.code,
            "frame_byte_size": self.frame_byte_size,
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            **self.extra,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> GenericMeta:
        known = {"type", "version", "dtype", "frame_byte_size", "chunk_frames", "fps", "user_meta"}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(
            _type=d.get("type", ""),
            _version=d.get("version", 1),
            _frame_byte_size=d.get("frame_byte_size", 0),
            _chunk_frames=d.get("chunk_frames", 1),
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d.get("dtype", "u1")),
            extra=extra,
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, data: Any) -> bytes:
        if isinstance(data, (bytes, bytearray)):
            return bytes(data)
        return _pack_flat(self.dtype, list(data))

    def decode_frame(self, raw: bytes) -> List[Any]:
        return _unpack_flat(self.dtype, raw)
