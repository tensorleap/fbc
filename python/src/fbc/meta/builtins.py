"""Built-in FBC metadata types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from ..dtype import PrimitiveDType
from .base import FrameMetadata, _pack_flat, _unpack_flat
from .registry import register_metadata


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
        """Accepts flat, 2-D (h*w), or 3-D (h*w*c) pixel data."""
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
        """Returns h*w (channels=1) or h*w*c (channels>1)."""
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
        """Accepts flat list or height*width*2 nested list of (u,v) pairs."""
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
        """Accepts list of tuples/lists [[x,y,...], ...] or flat list."""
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
