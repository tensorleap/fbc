"""
Metadata system for the FBC (Frame Binary Container) format.

``Metadata`` is the minimal base (type + version + serialisation).
``FrameMetadata`` extends it with fixed-size frame geometry, codecs,
and convenience helpers for reading/writing frames.

Built-in types (PixelVideoMeta, PointTracksMeta, …) extend
``FrameMetadata`` and are registered automatically.  Users can
register their own with ``register_metadata``.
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
    """Minimal base that all metadata types must implement.

    Only requires ``type``, ``version``, and ``to_dict`` / ``from_dict``.
    Frame-based metadata should subclass :class:`FrameMetadata` instead.
    """

    @property
    def type(self) -> str:
        raise NotImplementedError

    @property
    def version(self) -> int:
        raise NotImplementedError

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> Metadata:
        raise NotImplementedError


class FrameMetadata(Metadata):
    """Metadata for fixed-size, frame-based data packed into chunks.

    Adds frame geometry (``frame_byte_size``, ``chunk_frames``, ``fps``),
    codec hooks (``encode_frame`` / ``decode_frame``), and convenience
    helpers for reading and writing frames.

    All built-in FBC types extend this class.
    """

    @property
    def frame_byte_size(self) -> int:
        raise NotImplementedError

    @property
    def chunk_frames(self) -> int:
        raise NotImplementedError

    @property
    def fps(self) -> float:
        raise NotImplementedError

    def encode_frame(self, data: Any) -> bytes:
        """Convert structured frame data to raw bytes."""
        raise NotImplementedError

    def decode_frame(self, raw: bytes) -> Any:
        """Convert raw bytes to structured frame data."""
        raise NotImplementedError

    def locate_frame(self, frame_idx: int) -> Tuple[int, int]:
        """Return ``(chunk_index, local_frame_offset)`` for a global frame index."""
        return frame_idx // self.chunk_frames, frame_idx % self.chunk_frames

    def extract_frame(self, chunk_data: bytes, local_frame: int) -> bytes:
        """Slice a single frame's raw bytes from decompressed chunk data."""
        start = local_frame * self.frame_byte_size
        return chunk_data[start : start + self.frame_byte_size]

    def read_frame(self, reader: Any, frame_idx: int) -> bytes:
        """Convenience: read a single frame from a :class:`Reader`.

        Combines :meth:`locate_frame`, ``reader.read_chunk``, and
        :meth:`extract_frame` into one call.
        """
        ci, local = self.locate_frame(frame_idx)
        return self.extract_frame(reader.read_chunk(ci), local)

    def writer(self, w: Any) -> FrameWriter:
        """Create a :class:`FrameWriter` that buffers frames into chunks.

        Usage::

            with meta.writer(w) as fw:
                fw.write(frame1)
                fw.write(frame2)
                fw.write_many(more_frames)
            # auto-finalize on exit
        """
        return FrameWriter(w, self)

    def reader(self, r: Any) -> FrameReader:
        """Create a :class:`FrameReader` for frame-level access.

        Usage::

            fr = meta.reader(reader)
            for i in range(fr.frame_count):
                pixels = fr.decode(i)
                display(pixels)
        """
        return FrameReader(r, self)


# ──────────────────────────────────────────────────────────────────────────
# FrameWriter — stateful frame-to-chunk buffering
# ──────────────────────────────────────────────────────────────────────────

class FrameWriter:
    """Buffers individual frames into chunks and writes them to a :class:`Writer`.

    Supports incremental writes — call :meth:`write` or :meth:`write_many`
    as many times as needed, then :meth:`finalize` (or use as a context
    manager) to flush the remaining partial chunk and close the writer.
    """

    def __init__(self, writer: Any, meta: FrameMetadata) -> None:
        self._writer = writer
        self._meta = meta
        self._buf = bytearray()
        self._frames_in_buf = 0
        self._total_frames = 0
        self._finalized = False

    @property
    def frame_count(self) -> int:
        return self._total_frames

    def write(self, frame: bytes) -> None:
        """Append a single encoded frame."""
        self._buf.extend(frame)
        self._frames_in_buf += 1
        self._total_frames += 1
        if self._frames_in_buf == self._meta.chunk_frames:
            self._flush()

    def write_many(self, frames: Any) -> None:
        """Append multiple encoded frames."""
        for frame in frames:
            self.write(frame)

    def finalize(self) -> int:
        """Flush any remaining frames, serialise metadata, and finalise the writer.

        Returns the total number of frames written.  Safe to call more
        than once — subsequent calls are no-ops.
        """
        if self._finalized:
            return self._total_frames
        self._finalized = True
        if self._buf:
            self._flush()
        self._writer.finalize(metadata=metadata_to_json_bytes(self._meta))
        return self._total_frames

    # context-manager support
    def __enter__(self) -> FrameWriter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.finalize()

    def _flush(self) -> None:
        self._writer.append_chunk(bytes(self._buf))
        self._buf.clear()
        self._frames_in_buf = 0


# ──────────────────────────────────────────────────────────────────────────
# FrameReader — frame-level access for video playback
# ──────────────────────────────────────────────────────────────────────────

class FrameReader:
    """Frame-level random-access and sequential reader.

    Wraps a chunk-level :class:`Reader` and a :class:`Metadata` to provide
    a video-friendly API: random access by frame index, iteration, and
    decoded output.

    Frame count is derived from the chunk index — no header field needed.
    """

    def __init__(self, reader: Any, meta: FrameMetadata) -> None:
        self._reader = reader
        self._meta = meta

        idx = reader.index
        if not idx:
            self._frame_count = 0
        else:
            last_frames = idx[-1].uncompressed_size // meta.frame_byte_size
            self._frame_count = (len(idx) - 1) * meta.chunk_frames + last_frames

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def fps(self) -> float:
        return self._meta.fps

    @property
    def meta(self) -> FrameMetadata:
        return self._meta

    def read(self, idx: int) -> bytes:
        """Read raw frame bytes at the given index."""
        idx = self._normalise(idx)
        return self._meta.read_frame(self._reader, idx)

    def decode(self, idx: int) -> Any:
        """Read and decode a frame (e.g. to a pixel grid) at the given index."""
        return self._meta.decode_frame(self.read(idx))

    # -- sequence protocol ----------------------------------------------------

    def __len__(self) -> int:
        return self._frame_count

    def __getitem__(self, idx: int) -> bytes:
        return self.read(idx)

    def __iter__(self):
        """Yield raw frame bytes from first to last."""
        for i in range(self._frame_count):
            yield self.read(i)

    # -- range helpers --------------------------------------------------------

    def range(self, start: int = 0, stop: Optional[int] = None) -> Any:
        """Yield raw frame bytes for a sub-range of frames."""
        if stop is None:
            stop = self._frame_count
        for i in range(start, stop):
            yield self.read(i)

    def decode_range(self, start: int = 0, stop: Optional[int] = None) -> Any:
        """Yield decoded frames for a sub-range."""
        for raw in self.range(start, stop):
            yield self._meta.decode_frame(raw)

    # -- internals ------------------------------------------------------------

    def _normalise(self, idx: int) -> int:
        if idx < 0:
            idx += self._frame_count
        if idx < 0 or idx >= self._frame_count:
            raise IndexError(f"frame index {idx} out of range [0, {self._frame_count})")
        return idx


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
# Chunk index entry + parsed header / footer (structural types)
# ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ChunkIndexEntry:
    byte_offset: int
    compressed_size: int
    uncompressed_size: int


@dataclass(frozen=True)
class ParsedHeader:
    version: int
    compressor_id: int
    chunk_count: int


@dataclass(frozen=True)
class ParsedFooter:
    compressor_id: int
    metadata_offset: int
    metadata_size: int
    index_offset: int
    index_size: int


# ──────────────────────────────────────────────────────────────────────────
# Built-in metadata types
# ──────────────────────────────────────────────────────────────────────────

@register_metadata("pixel_video")
@dataclass
class PixelVideoMeta(FrameMetadata):
    """Video frames with ``channels`` values per pixel (e.g. 1=mask, 3=RGB)."""
    width: int = 0
    height: int = 0
    channels: int = 1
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
        return self.width * self.height * self.channels * self.dtype.itemsize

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
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "width": self.width, "height": self.height,
            "channels": self.channels,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> PixelVideoMeta:
        return cls(
            width=d["width"], height=d["height"],
            channels=d.get("channels", 1),
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, pixels: Any) -> bytes:
        """Accepts flat, 2-D (h×w), or 3-D (h×w×c) pixel data."""
        if isinstance(pixels, (bytes, bytearray)):
            return bytes(pixels)
        flat: List[Any] = []
        if isinstance(pixels, list) and pixels and isinstance(pixels[0], list):
            for row in pixels:
                if row and isinstance(row[0], list):
                    for pixel in row:
                        flat.extend(pixel)
                else:
                    flat.extend(row)
        else:
            flat = list(pixels)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> Any:
        """Returns h×w (channels=1) or h×w×c (channels>1)."""
        flat = _unpack_flat(self.dtype, raw)
        if self.channels == 1:
            return [flat[i * self.width:(i + 1) * self.width]
                    for i in range(self.height)]
        stride = self.width * self.channels
        return [
            [flat[y * stride + x * self.channels:
                  y * stride + x * self.channels + self.channels]
             for x in range(self.width)]
            for y in range(self.height)
        ]


@register_metadata("depth_map")
@dataclass
class DepthMapMeta(FrameMetadata):
    """Per-pixel depth / disparity map (supports multi-channel, e.g. depth+confidence)."""
    width: int = 0
    height: int = 0
    channels: int = 1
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
        return self.width * self.height * self.channels * self.dtype.itemsize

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
            "chunk_frames": self.chunk_frames, "fps": self.fps,
            "width": self.width, "height": self.height,
            "channels": self.channels,
        }
        if self.user_meta:
            d["user_meta"] = self.user_meta
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> DepthMapMeta:
        return cls(
            width=d["width"], height=d["height"],
            channels=d.get("channels", 1),
            _fps=d.get("fps", 0.0),
            dtype=PrimitiveDType(d["dtype"]),
            _chunk_frames=d["chunk_frames"],
            user_meta=d.get("user_meta", {}),
        )

    def encode_frame(self, pixels: Any) -> bytes:
        if isinstance(pixels, (bytes, bytearray)):
            return bytes(pixels)
        flat: List[Any] = []
        if isinstance(pixels, list) and pixels and isinstance(pixels[0], list):
            for row in pixels:
                if row and isinstance(row[0], list):
                    for pixel in row:
                        flat.extend(pixel)
                else:
                    flat.extend(row)
        else:
            flat = list(pixels)
        return _pack_flat(self.dtype, flat)

    def decode_frame(self, raw: bytes) -> Any:
        flat = _unpack_flat(self.dtype, raw)
        if self.channels == 1:
            return [flat[i * self.width:(i + 1) * self.width]
                    for i in range(self.height)]
        stride = self.width * self.channels
        return [
            [flat[y * stride + x * self.channels:
                  y * stride + x * self.channels + self.channels]
             for x in range(self.width)]
            for y in range(self.height)
        ]


@register_metadata("optical_flow")
@dataclass
class OpticalFlowMeta(FrameMetadata):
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
class PointTracksMeta(FrameMetadata):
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
class EmbeddingsMeta(FrameMetadata):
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
class BoundingBoxesMeta(FrameMetadata):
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
class ScalarSignalsMeta(FrameMetadata):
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
class GenericMeta(FrameMetadata):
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
