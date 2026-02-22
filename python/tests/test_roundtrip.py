"""Write -> read round-trip tests for various schema types and typed API."""

from __future__ import annotations

import io

from vectorfile import (
    PrimitiveDType,
    Reader,
    Writer,
    ZlibCompressor,
    NoopCompressor,
    PixelVideoMeta,
    PointTracksMeta,
    EmbeddingsMeta,
    read_header,
    read_footer,
    read_index,
    read_metadata,
)


def _roundtrip(meta, compressor, num_frames=12):
    """Write num_frames, read them all back, assert equality."""
    frames_written: list[bytes] = []
    buf = io.BytesIO()

    with Writer(buf, meta, compressor) as w:
        for i in range(num_frames):
            frame = bytes([(i + j) & 0xFF for j in range(meta.frame_byte_size)])
            w.append_frame(frame)
            frames_written.append(frame)

    buf.seek(0)
    reader = Reader(buf)

    assert reader.frame_count == num_frames
    assert reader.frame_byte_size == meta.frame_byte_size
    assert reader.meta.type == meta.type
    assert reader.meta.version == meta.version

    for i, expected in enumerate(frames_written):
        actual = reader.read_frame(i)
        assert actual == expected, f"Frame {i} mismatch"

    return reader


class TestPixelVideoRoundtrip:
    def test_zlib(self):
        meta = PixelVideoMeta(
            width=8, height=4, _fps=24.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=5,
        )
        _roundtrip(meta, ZlibCompressor(level=1))

    def test_noop(self):
        meta = PixelVideoMeta(
            width=8, height=4, _fps=24.0,
            dtype=PrimitiveDType("u2"), _chunk_frames=3,
        )
        _roundtrip(meta, NoopCompressor())

    def test_single_frame(self):
        meta = PixelVideoMeta(
            width=4, height=4, _fps=1.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=10,
        )
        _roundtrip(meta, ZlibCompressor(), num_frames=1)


class TestPointTracksRoundtrip:
    def test_basic(self):
        meta = PointTracksMeta(
            num_points=16, point_dim=3, _fps=30.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=4,
        )
        _roundtrip(meta, ZlibCompressor(level=3))


class TestEmbeddingsRoundtrip:
    def test_basic(self):
        meta = EmbeddingsMeta(
            embedding_dim=128,
            dtype=PrimitiveDType("f4"), _chunk_frames=8,
        )
        _roundtrip(meta, NoopCompressor(), num_frames=20)


class TestUserMeta:
    def test_user_meta_preserved(self):
        meta = PixelVideoMeta(
            width=4, height=4, _fps=30.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=5,
            user_meta={"source": "test", "version": 42},
        )
        buf = io.BytesIO()
        with Writer(buf, meta, NoopCompressor()) as w:
            w.append_frame(b"\x00" * 16)

        buf.seek(0)
        reader = Reader(buf)
        assert reader.meta.user_meta["source"] == "test"
        assert reader.meta.user_meta["version"] == 42


class TestTypedAppendRead:
    """Exercise the typed ``Writer.append`` / ``Reader.read`` API."""

    def test_pixel_video_encode_decode(self):
        meta = PixelVideoMeta(
            width=3, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=4,
        )
        pixels = [[10, 20, 30], [40, 50, 60]]
        buf = io.BytesIO()
        with Writer(buf, meta, NoopCompressor()) as w:
            w.append(pixels)
            w.append(pixels)

        buf.seek(0)
        reader = Reader(buf)
        decoded = reader.read(0)
        assert decoded == pixels

    def test_point_tracks_encode_decode(self):
        meta = PointTracksMeta(
            num_points=3, point_dim=2, _fps=5.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=4,
        )
        points = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
        buf = io.BytesIO()
        with Writer(buf, meta, NoopCompressor()) as w:
            w.append(points)

        buf.seek(0)
        reader = Reader(buf)
        decoded = reader.read(0)
        for got, expected in zip(decoded, points):
            assert tuple(got) == expected

    def test_embeddings_encode_decode(self):
        meta = EmbeddingsMeta(
            embedding_dim=4,
            dtype=PrimitiveDType("f4"), _chunk_frames=4,
        )
        vec = [0.1, 0.2, 0.3, 0.4]
        buf = io.BytesIO()
        with Writer(buf, meta, NoopCompressor()) as w:
            w.append(vec)

        buf.seek(0)
        reader = Reader(buf)
        decoded = reader.read(0)
        for a, b in zip(decoded, vec):
            assert abs(a - b) < 1e-6


class TestLowLevelReaders:
    def test_header_footer_index(self):
        meta = PixelVideoMeta(
            width=4, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        buf = io.BytesIO()
        with Writer(buf, meta, ZlibCompressor()) as w:
            for i in range(7):
                w.append_frame(bytes([i] * 8))

        buf.seek(0)
        hdr = read_header(buf)
        assert hdr.frame_count == 7
        assert hdr.chunk_count == 3
        assert hdr.frame_byte_size == 8

        meta_off, meta_sz, idx_off, idx_sz = read_footer(buf)
        assert meta_off > 0
        assert meta_sz > 0
        assert idx_off > meta_off

        vm = read_metadata(buf)
        assert vm.type == "pixel_video"
        assert isinstance(vm, PixelVideoMeta)
        assert vm.width == 4

        idx = read_index(buf)
        assert len(idx) == 3
        assert idx[0].start_frame == 0
        assert idx[0].frame_count == 3
        assert idx[2].frame_count == 1


class TestReadFrames:
    def test_read_frames_range(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        buf = io.BytesIO()
        with Writer(buf, meta, NoopCompressor()) as w:
            for i in range(9):
                w.append_frame(bytes([i] * 4))

        buf.seek(0)
        reader = Reader(buf)
        frames = reader.read_frames(2, 5)
        assert len(frames) == 5
        for j, f in enumerate(frames):
            assert f == bytes([2 + j] * 4)
