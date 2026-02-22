"""Tests for the Metadata protocol, concrete types, registry, and encode/decode."""

from __future__ import annotations

import pytest

from vectorfile import (
    PrimitiveDType,
    Metadata,
    PixelVideoMeta,
    DepthMapMeta,
    OpticalFlowMeta,
    PointTracksMeta,
    EmbeddingsMeta,
    BoundingBoxesMeta,
    ScalarSignalsMeta,
    GenericMeta,
    metadata_from_dict,
    metadata_to_json_bytes,
    metadata_from_json_bytes,
    register_metadata,
    registered_types,
)


class TestMetadataProtocol:
    def test_builtin_types_registered(self):
        names = registered_types()
        assert "pixel_video" in names
        assert "point_tracks" in names
        assert "embeddings" in names
        assert "bounding_boxes" in names
        assert "scalar_signals" in names
        assert "depth_map" in names
        assert "optical_flow" in names


class TestJsonRoundtrip:
    def test_pixel_video(self):
        meta = PixelVideoMeta(
            width=320, height=180, _fps=30.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=60,
            user_meta={"author": "test"},
        )
        raw = metadata_to_json_bytes(meta)
        restored = metadata_from_json_bytes(raw)
        assert isinstance(restored, PixelVideoMeta)
        assert restored.type == "pixel_video"
        assert restored.width == 320
        assert restored.height == 180
        assert restored.fps == 30.0
        assert restored.chunk_frames == 60
        assert restored.frame_byte_size == 320 * 180
        assert restored.user_meta["author"] == "test"

    def test_point_tracks(self):
        meta = PointTracksMeta(
            num_points=100, point_dim=3, _fps=30.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=10,
        )
        raw = metadata_to_json_bytes(meta)
        restored = metadata_from_json_bytes(raw)
        assert isinstance(restored, PointTracksMeta)
        assert restored.num_points == 100
        assert restored.point_dim == 3
        assert restored.frame_byte_size == 100 * 3 * 4

    def test_unknown_type_falls_back_to_generic(self):
        d = {
            "type": "totally_unknown",
            "version": 7,
            "dtype": "f4",
            "frame_byte_size": 32,
            "chunk_frames": 5,
            "fps": 1.0,
            "custom_field": "hello",
        }
        meta = metadata_from_dict(d)
        assert isinstance(meta, GenericMeta)
        assert meta.type == "totally_unknown"
        assert meta.extra["custom_field"] == "hello"


class TestRegistry:
    def test_custom_type_registration(self):
        @register_metadata("test_custom")
        class TestCustomMeta(Metadata):
            def __init__(self, size: int = 0):
                self._size = size

            @property
            def type(self) -> str:
                return "test_custom"

            @property
            def version(self) -> int:
                return 1

            @property
            def frame_byte_size(self) -> int:
                return self._size

            @property
            def chunk_frames(self) -> int:
                return 1

            @property
            def fps(self) -> float:
                return 0.0

            def to_dict(self):
                return {
                    "type": "test_custom", "version": 1,
                    "dtype": "u1",
                    "frame_byte_size": self._size,
                    "chunk_frames": 1, "fps": 0.0,
                    "size": self._size,
                }

            @classmethod
            def from_dict(cls, d):
                return cls(size=d.get("size", d.get("frame_byte_size", 0)))

            def encode_frame(self, data):
                return bytes(data)

            def decode_frame(self, raw):
                return list(raw)

        assert "test_custom" in registered_types()
        d = {"type": "test_custom", "size": 10, "dtype": "u1",
             "frame_byte_size": 10, "chunk_frames": 1, "fps": 0.0}
        meta = metadata_from_dict(d)
        assert isinstance(meta, TestCustomMeta)
        assert meta.frame_byte_size == 10


class TestConcreteTypes:
    def test_pixel_video(self):
        m = PixelVideoMeta(
            width=320, height=180, _fps=30.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=60,
        )
        assert m.type == "pixel_video"
        assert m.frame_byte_size == 320 * 180

    def test_depth_map(self):
        m = DepthMapMeta(
            width=640, height=480, _fps=30.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=30,
        )
        assert m.type == "depth_map"
        assert m.frame_byte_size == 640 * 480 * 4

    def test_optical_flow(self):
        m = OpticalFlowMeta(
            width=640, height=480, _fps=30.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=30,
        )
        assert m.type == "optical_flow"
        assert m.frame_byte_size == 640 * 480 * 2 * 4

    def test_point_tracks(self):
        m = PointTracksMeta(
            num_points=100, point_dim=3, _fps=30.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=10,
        )
        assert m.type == "point_tracks"
        assert m.frame_byte_size == 100 * 3 * 4

    def test_embeddings(self):
        m = EmbeddingsMeta(
            embedding_dim=512,
            dtype=PrimitiveDType("f4"), _chunk_frames=50,
        )
        assert m.type == "embeddings"
        assert m.frame_byte_size == 512 * 4

    def test_bounding_boxes(self):
        m = BoundingBoxesMeta(
            max_objects=50, box_dim=5, _fps=30.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=30,
        )
        assert m.type == "bounding_boxes"
        assert m.frame_byte_size == 50 * 5 * 4

    def test_scalar_signals(self):
        m = ScalarSignalsMeta(
            num_channels=8,
            dtype=PrimitiveDType("f4"), _chunk_frames=1000,
        )
        assert m.type == "scalar_signals"
        assert m.frame_byte_size == 8 * 4


class TestEncodeDecodeFrame:
    def test_pixel_video(self):
        m = PixelVideoMeta(width=3, height=2, dtype=PrimitiveDType("u1"), _chunk_frames=1)
        pixels = [[10, 20, 30], [40, 50, 60]]
        raw = m.encode_frame(pixels)
        assert raw == bytes([10, 20, 30, 40, 50, 60])
        decoded = m.decode_frame(raw)
        assert decoded == pixels

    def test_pixel_video_flat_input(self):
        m = PixelVideoMeta(width=3, height=2, dtype=PrimitiveDType("u1"), _chunk_frames=1)
        raw = m.encode_frame([10, 20, 30, 40, 50, 60])
        assert raw == bytes([10, 20, 30, 40, 50, 60])

    def test_pixel_video_bytes_passthrough(self):
        m = PixelVideoMeta(width=3, height=2, dtype=PrimitiveDType("u1"), _chunk_frames=1)
        raw = m.encode_frame(b"\x01\x02\x03\x04\x05\x06")
        assert raw == b"\x01\x02\x03\x04\x05\x06"

    def test_point_tracks(self):
        m = PointTracksMeta(num_points=2, point_dim=3, dtype=PrimitiveDType("f4"), _chunk_frames=1)
        points = [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]
        raw = m.encode_frame(points)
        decoded = m.decode_frame(raw)
        for got, expected in zip(decoded, points):
            assert tuple(got) == expected

    def test_embeddings(self):
        m = EmbeddingsMeta(embedding_dim=3, dtype=PrimitiveDType("f4"), _chunk_frames=1)
        vec = [1.0, 2.0, 3.0]
        raw = m.encode_frame(vec)
        decoded = m.decode_frame(raw)
        for a, b in zip(decoded, vec):
            assert abs(a - b) < 1e-6

    def test_bounding_boxes(self):
        m = BoundingBoxesMeta(
            max_objects=2, box_dim=4, dtype=PrimitiveDType("f4"), _chunk_frames=1,
        )
        boxes = [(0.1, 0.2, 0.3, 0.4), (0.5, 0.6, 0.7, 0.8)]
        raw = m.encode_frame(boxes)
        decoded = m.decode_frame(raw)
        for got, expected in zip(decoded, boxes):
            for a, b in zip(got, expected):
                assert abs(a - b) < 1e-6

    def test_scalar_signals(self):
        m = ScalarSignalsMeta(num_channels=3, dtype=PrimitiveDType("f4"), _chunk_frames=1)
        vals = [1.5, 2.5, 3.5]
        raw = m.encode_frame(vals)
        decoded = m.decode_frame(raw)
        for a, b in zip(decoded, vals):
            assert abs(a - b) < 1e-6


class TestDType:
    def test_valid_codes(self):
        for code in ["u1", "u2", "u4", "i1", "i2", "i4", "f4", "f8"]:
            dt = PrimitiveDType(code)
            assert dt.code == code
            assert dt.itemsize > 0
            assert len(dt.struct_char) == 1

    def test_invalid_code(self):
        with pytest.raises(ValueError):
            PrimitiveDType("x9")

    def test_code_bytes(self):
        dt = PrimitiveDType("f4")
        assert dt.code_bytes2 == b"f4"
