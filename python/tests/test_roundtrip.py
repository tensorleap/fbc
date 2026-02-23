"""Write -> read round-trip tests for various schema types."""

from __future__ import annotations

import io

from fbc import (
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
    read_metadata_bytes,
    metadata_from_json_bytes,
)


def _write(meta, compressor, frames):
    """Write frames to a BytesIO via meta.writer(), return BytesIO at 0."""
    buf = io.BytesIO()
    with meta.writer(Writer(buf, compressor)) as fw:
        fw.write_many(frames)
    buf.seek(0)
    return buf


def _roundtrip(meta, compressor, num_frames=12):
    """Write num_frames, read them all back, assert equality."""
    raw_frames = [
        bytes([(i + j) & 0xFF for j in range(meta.frame_byte_size)])
        for i in range(num_frames)
    ]
    buf = _write(meta, compressor, raw_frames)
    reader = Reader(buf)

    restored = metadata_from_json_bytes(reader.metadata_bytes)
    assert restored.type == meta.type
    assert restored.version == meta.version

    for i, expected in enumerate(raw_frames):
        actual = restored.read_frame(reader, i)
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
        buf = _write(meta, NoopCompressor(), [b"\x00" * 16])
        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        assert restored.user_meta["source"] == "test"
        assert restored.user_meta["version"] == 42


class TestTypedRoundtrip:
    """Metadata encode/decode layered on top of generic reader/writer."""

    def test_pixel_video(self):
        meta = PixelVideoMeta(
            width=3, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=4,
        )
        pixels = [[10, 20, 30], [40, 50, 60]]
        buf = _write(meta, NoopCompressor(),
                     [meta.encode_frame(pixels), meta.encode_frame(pixels)])

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        decoded = restored.decode_frame(restored.read_frame(reader, 0))
        assert decoded == pixels

    def test_point_tracks(self):
        meta = PointTracksMeta(
            num_points=3, point_dim=2, _fps=5.0,
            dtype=PrimitiveDType("f4"), _chunk_frames=4,
        )
        points = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
        buf = _write(meta, NoopCompressor(), [meta.encode_frame(points)])

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        decoded = restored.decode_frame(restored.read_frame(reader, 0))
        for got, expected in zip(decoded, points):
            assert tuple(got) == expected

    def test_embeddings(self):
        meta = EmbeddingsMeta(
            embedding_dim=4,
            dtype=PrimitiveDType("f4"), _chunk_frames=4,
        )
        vec = [0.1, 0.2, 0.3, 0.4]
        buf = _write(meta, NoopCompressor(), [meta.encode_frame(vec)])

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        decoded = restored.decode_frame(restored.read_frame(reader, 0))
        for a, b in zip(decoded, vec):
            assert abs(a - b) < 1e-6


class TestLowLevelReaders:
    def test_header_footer_index(self):
        meta = PixelVideoMeta(
            width=4, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        buf = _write(meta, ZlibCompressor(), [bytes([i] * 8) for i in range(7)])

        buf.seek(0)
        hdr = read_header(buf)
        assert hdr.chunk_count == 3

        footer = read_footer(buf)
        assert footer.metadata_offset > 0
        assert footer.metadata_size > 0
        assert footer.index_offset > footer.metadata_offset

        raw_meta = read_metadata_bytes(buf)
        restored = metadata_from_json_bytes(raw_meta)
        assert restored.type == "pixel_video"
        assert isinstance(restored, PixelVideoMeta)
        assert restored.width == 4

        idx = read_index(buf)
        assert len(idx) == 3
        assert idx[0].compressed_size > 0
        assert idx[0].uncompressed_size == 3 * meta.frame_byte_size
        assert idx[2].uncompressed_size == 1 * meta.frame_byte_size


class TestFrameReaderPartialChunk:
    """FrameReader with a last chunk that is not full."""

    def test_read_all_frames(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=4,
        )
        raw_frames = [bytes([i] * meta.frame_byte_size) for i in range(7)]
        buf = _write(meta, NoopCompressor(), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        assert fr.frame_count == 7
        assert len(fr) == 7
        assert fr.fps == 10.0
        assert reader.chunk_count == 2

        for i, expected in enumerate(raw_frames):
            assert fr.read(i) == expected
            assert fr[i] == expected

    def test_decode_last_partial_frame(self):
        meta = PixelVideoMeta(
            width=3, height=2, _fps=5.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        pixels = [[10, 20, 30], [40, 50, 60]]
        raw_frames = [meta.encode_frame(pixels) for _ in range(5)]
        buf = _write(meta, ZlibCompressor(level=1), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        assert fr.frame_count == 5
        assert reader.chunk_count == 2

        decoded = fr.decode(4)
        assert decoded == pixels

    def test_iterate(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        raw_frames = [bytes([i] * meta.frame_byte_size) for i in range(10)]
        buf = _write(meta, NoopCompressor(), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        assert fr.frame_count == 10
        assert reader.chunk_count == 4

        collected = list(fr)
        assert len(collected) == 10
        for i, frame in enumerate(collected):
            assert frame == raw_frames[i]

    def test_range_across_chunk_boundary(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        raw_frames = [bytes([i] * meta.frame_byte_size) for i in range(7)]
        buf = _write(meta, NoopCompressor(), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        sub = list(fr.range(2, 6))
        assert len(sub) == 4
        for j, frame in enumerate(sub):
            assert frame == raw_frames[2 + j]

    def test_decode_range_partial(self):
        meta = EmbeddingsMeta(
            embedding_dim=4,
            dtype=PrimitiveDType("f4"), _chunk_frames=3,
        )
        vecs = [[float(i + d) for d in range(4)] for i in range(5)]
        raw_frames = [meta.encode_frame(v) for v in vecs]
        buf = _write(meta, NoopCompressor(), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        assert fr.frame_count == 5
        decoded = list(fr.decode_range(3, 5))
        assert len(decoded) == 2
        for d_idx, dec in enumerate(decoded):
            for a, b in zip(dec, vecs[3 + d_idx]):
                assert abs(a - b) < 1e-6

    def test_negative_index(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=4,
        )
        raw_frames = [bytes([i] * meta.frame_byte_size) for i in range(7)]
        buf = _write(meta, NoopCompressor(), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        assert fr.read(-1) == raw_frames[6]
        assert fr.read(-7) == raw_frames[0]

    def test_out_of_range(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=4,
        )
        raw_frames = [bytes([i] * meta.frame_byte_size) for i in range(7)]
        buf = _write(meta, NoopCompressor(), raw_frames)

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)
        fr = restored.reader(reader)

        import pytest
        with pytest.raises(IndexError):
            fr.read(7)
        with pytest.raises(IndexError):
            fr.read(-8)


class TestChunkReading:
    def test_read_chunks_and_extract_frames(self):
        meta = PixelVideoMeta(
            width=2, height=2, _fps=10.0,
            dtype=PrimitiveDType("u1"), _chunk_frames=3,
        )
        buf = _write(meta, NoopCompressor(), [bytes([i] * 4) for i in range(9)])

        reader = Reader(buf)
        restored = metadata_from_json_bytes(reader.metadata_bytes)

        extracted: list[bytes] = []
        for fi in range(2, 7):
            extracted.append(restored.read_frame(reader, fi))

        assert len(extracted) == 5
        for j, f in enumerate(extracted):
            assert f == bytes([2 + j] * 4)
