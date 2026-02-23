"""
Base metadata classes, frame I/O helpers, and GenericMeta fallback.

``Metadata`` is the minimal base (type + version + serialisation).
``FrameMetadata`` extends it with fixed-size frame geometry, codecs,
and convenience helpers for reading/writing frames.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Type

from ..dtype import PrimitiveDType
from ..types import ChunkIndexEntry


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
        """Convenience: read a single frame from a :class:`Reader`."""
        ci, local = self.locate_frame(frame_idx)
        return self.extract_frame(reader.read_chunk(ci), local)

    def writer(self, w: Any) -> FrameWriter:
        """Create a :class:`FrameWriter` that buffers frames into chunks."""
        return FrameWriter(w, self)

    def reader(self, r: Any) -> FrameReader:
        """Create a :class:`FrameReader` for frame-level access."""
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

    Wraps a chunk-level :class:`Reader` and a :class:`FrameMetadata` to
    provide a video-friendly API: random access by frame index, iteration,
    and decoded output.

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
        """Read and decode a frame at the given index."""
        return self._meta.decode_frame(self.read(idx))

    def __len__(self) -> int:
        return self._frame_count

    def __getitem__(self, idx: int) -> bytes:
        return self.read(idx)

    def __iter__(self):
        for i in range(self._frame_count):
            yield self.read(i)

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

    def _normalise(self, idx: int) -> int:
        if idx < 0:
            idx += self._frame_count
        if idx < 0 or idx >= self._frame_count:
            raise IndexError(f"frame index {idx} out of range [0, {self._frame_count})")
        return idx


# ──────────────────────────────────────────────────────────────────────────
# JSON serialisation helpers
# ──────────────────────────────────────────────────────────────────────────

def metadata_to_json_bytes(meta: Metadata) -> bytes:
    return json.dumps(meta.to_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")


# ──────────────────────────────────────────────────────────────────────────
# Shared pack/unpack helpers used by built-in types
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
