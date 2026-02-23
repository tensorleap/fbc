"""Tests for Reader LRU chunk cache and HttpSource/HttpFetcher."""

from __future__ import annotations

import io

from fbc import (
    PrimitiveDType,
    Reader,
    Writer,
    NoopCompressor,
    PixelVideoMeta,
    metadata_from_json_bytes,
    DataSource,
    HttpFetcher,
    HttpSource,
)
from fbc.source import FileSource


def _write_test_file(num_frames: int = 9, chunk_frames: int = 3) -> io.BytesIO:
    """Create an in-memory FBC file and return the BytesIO at position 0."""
    meta = PixelVideoMeta(
        width=2, height=2, _fps=10.0,
        dtype=PrimitiveDType("u1"), _chunk_frames=chunk_frames,
    )
    buf = io.BytesIO()
    with meta.writer(Writer(buf, NoopCompressor())) as fw:
        fw.write_many(bytes([i] * meta.frame_byte_size) for i in range(num_frames))
    buf.seek(0)
    return buf


class CountingSource:
    """DataSource wrapper that counts read_at calls."""

    def __init__(self, inner: DataSource) -> None:
        self._inner = inner
        self.read_at_calls: list[tuple[int, int]] = []

    def read_at(self, offset: int, size: int) -> bytes:
        self.read_at_calls.append((offset, size))
        return self._inner.read_at(offset, size)

    def file_size(self) -> int:
        return self._inner.file_size()


class TestReaderCache:
    def test_cache_avoids_repeated_reads(self):
        buf = _write_test_file()
        src = CountingSource(FileSource(buf))
        reader = Reader(src, max_cached_chunks=4)
        meta = metadata_from_json_bytes(reader.metadata_bytes)

        calls_before = len(src.read_at_calls)

        data0_a = reader.read_chunk(0)
        calls_after_first = len(src.read_at_calls)
        assert calls_after_first == calls_before + 1

        data0_b = reader.read_chunk(0)
        calls_after_second = len(src.read_at_calls)
        assert calls_after_second == calls_after_first  # no new I/O
        assert data0_a == data0_b

    def test_cache_disabled_by_default(self):
        buf = _write_test_file()
        src = CountingSource(FileSource(buf))
        reader = Reader(src)

        calls_before = len(src.read_at_calls)
        reader.read_chunk(0)
        reader.read_chunk(0)
        assert len(src.read_at_calls) == calls_before + 2  # two I/O calls

    def test_lru_eviction(self):
        buf = _write_test_file(num_frames=12, chunk_frames=3)
        src = CountingSource(FileSource(buf))
        reader = Reader(src, max_cached_chunks=2)

        reader.read_chunk(0)
        reader.read_chunk(1)
        calls_after_two = len(src.read_at_calls)

        # Access chunk 0 again — should be cached
        reader.read_chunk(0)
        assert len(src.read_at_calls) == calls_after_two

        # Read chunk 2 — evicts chunk 1 (LRU)
        reader.read_chunk(2)
        calls_after_evict = len(src.read_at_calls)
        assert calls_after_evict == calls_after_two + 1

        # Chunk 0 still cached (was refreshed above)
        reader.read_chunk(0)
        assert len(src.read_at_calls) == calls_after_evict

        # Chunk 1 was evicted — needs I/O
        reader.read_chunk(1)
        assert len(src.read_at_calls) == calls_after_evict + 1

    def test_clear_cache(self):
        buf = _write_test_file()
        src = CountingSource(FileSource(buf))
        reader = Reader(src, max_cached_chunks=4)

        reader.read_chunk(0)
        calls_after_first = len(src.read_at_calls)

        reader.clear_cache()

        reader.read_chunk(0)
        assert len(src.read_at_calls) == calls_after_first + 1

    def test_cached_reader_returns_correct_data(self):
        buf = _write_test_file(num_frames=9, chunk_frames=3)
        src = CountingSource(FileSource(buf))
        reader = Reader(src, max_cached_chunks=8)
        meta = metadata_from_json_bytes(reader.metadata_bytes)

        for fi in range(9):
            frame = meta.read_frame(reader, fi)
            assert frame == bytes([fi] * meta.frame_byte_size)


class FakeHttpFetcher:
    """In-memory HttpFetcher backed by a bytes buffer."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def fetch_range(self, url: str, offset: int, size: int) -> bytes:
        return self._data[offset : offset + size]

    def fetch_size(self, url: str) -> int:
        return len(self._data)


class TestHttpSource:
    def test_custom_fetcher(self):
        buf = _write_test_file()
        raw = buf.getvalue()
        fetcher = FakeHttpFetcher(raw)
        src = HttpSource("http://fake/data.fbc", fetcher=fetcher)

        reader = Reader(src)
        meta = metadata_from_json_bytes(reader.metadata_bytes)
        meta = metadata_from_json_bytes(reader.metadata_bytes)
        assert meta.type == "pixel_video"
        frame = meta.read_frame(reader, 0)
        assert frame == bytes([0] * meta.frame_byte_size)
