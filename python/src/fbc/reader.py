from __future__ import annotations

import struct
from collections import OrderedDict
from typing import BinaryIO, Dict, List, Optional, Union

from .codec import ChunkCompressor, compressor_for_id
from .constants import (
    FOOTER_MAGIC,
    FOOTER_SIZE,
    HEADER_MAGIC,
    HEADER_SIZE,
    FORMAT_VERSION,
    INDEX_ENTRY_SIZE,
)
from .meta import ChunkIndexEntry, ParsedHeader
from .source import DataSource, FileSource


# ---------------------------------------------------------------------------
# Pure-buffer parse helpers (no I/O)
# ---------------------------------------------------------------------------

def parse_header(raw: bytes) -> ParsedHeader:
    if len(raw) < HEADER_SIZE:
        raise ValueError("Buffer too small for header")

    magic, version = struct.unpack_from("<4sI", raw, 0)
    if magic != HEADER_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported version: {version}")

    compressor_id = struct.unpack_from("<I", raw, 8)[0]
    chunk_count = struct.unpack_from("<I", raw, 12)[0]

    return ParsedHeader(
        version=version,
        compressor_id=compressor_id,
        chunk_count=chunk_count,
    )


def parse_footer(raw: bytes) -> tuple[int, int, int, int]:
    """Return (metadata_offset, metadata_size, index_offset, index_size)."""
    if len(raw) < FOOTER_SIZE:
        raise ValueError("Buffer too small for footer")
    magic, meta_off, meta_sz, idx_off, idx_sz, _reserved = struct.unpack(
        "<4sQIQII", raw
    )
    if magic != FOOTER_MAGIC:
        raise ValueError(f"Bad footer magic: {magic!r}")
    return meta_off, meta_sz, idx_off, idx_sz


def parse_index(raw: bytes, chunk_count: int) -> List[ChunkIndexEntry]:
    entries: List[ChunkIndexEntry] = []
    off = 0
    for _ in range(chunk_count):
        bo, cs, us, _reserved = struct.unpack_from("<QIIQ", raw, off)
        entries.append(
            ChunkIndexEntry(
                byte_offset=bo,
                compressed_size=cs,
                uncompressed_size=us,
            )
        )
        off += INDEX_ENTRY_SIZE
    return entries


# ---------------------------------------------------------------------------
# Convenience wrappers that read from a BinaryIO (backward-compat)
# ---------------------------------------------------------------------------

def read_header(fp: BinaryIO) -> ParsedHeader:
    fp.seek(0)
    return parse_header(fp.read(HEADER_SIZE))


def read_footer(fp: BinaryIO) -> tuple[int, int, int, int]:
    fp.seek(-FOOTER_SIZE, 2)
    return parse_footer(fp.read(FOOTER_SIZE))


def read_metadata_bytes(fp: BinaryIO) -> bytes:
    """Read the raw metadata section as bytes (opaque JSON blob)."""
    meta_off, meta_sz, _, _ = read_footer(fp)
    fp.seek(meta_off)
    raw = fp.read(meta_sz)
    if len(raw) != meta_sz:
        raise ValueError("Metadata section truncated")
    return raw


def read_index(fp: BinaryIO) -> list[ChunkIndexEntry]:
    hdr = read_header(fp)
    _, _, idx_off, idx_sz = read_footer(fp)

    expected = hdr.chunk_count * INDEX_ENTRY_SIZE
    if idx_sz != expected:
        raise ValueError(f"Index size mismatch: footer={idx_sz}, expected={expected}")

    fp.seek(idx_off)
    return parse_index(fp.read(idx_sz), hdr.chunk_count)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

class Reader:
    """
    Chunk-level random-access reader for FBC files.

    Accepts any :class:`~fbc.source.DataSource` (or a plain ``BinaryIO``
    which is auto-wrapped in a :class:`FileSource`).

    The reader handles the binary container only — it reads and
    decompresses chunks.  Frame extraction is the metadata layer's
    responsibility.

    Usage::

        from fbc import Reader, FileSource, metadata_from_json_bytes

        r = Reader(FileSource(open("data.fbc", "rb")))
        meta = metadata_from_json_bytes(r.metadata_bytes)
        raw  = meta.read_frame(r, 42)
    """

    def __init__(
        self,
        source: Union[DataSource, BinaryIO],
        *,
        max_cached_chunks: int = 0,
    ) -> None:
        if isinstance(source, DataSource):
            self._source = source
        else:
            self._source = FileSource(source)

        self._max_cached_chunks = max_cached_chunks
        self._chunk_cache: OrderedDict[int, bytes] = OrderedDict()

        sz = self._source.file_size()

        hdr_raw = self._source.read_at(0, HEADER_SIZE)
        self._header = parse_header(hdr_raw)

        footer_raw = self._source.read_at(sz - FOOTER_SIZE, FOOTER_SIZE)
        meta_off, meta_sz, idx_off, idx_sz = parse_footer(footer_raw)

        self._metadata_bytes = self._source.read_at(meta_off, meta_sz)

        idx_raw = self._source.read_at(idx_off, idx_sz)
        expected = self._header.chunk_count * INDEX_ENTRY_SIZE
        if idx_sz != expected:
            raise ValueError(f"Index size mismatch: footer={idx_sz}, expected={expected}")
        self._index = parse_index(idx_raw, self._header.chunk_count)

        self._compressor = compressor_for_id(self._header.compressor_id)

    @property
    def header(self) -> ParsedHeader:
        return self._header

    @property
    def metadata_bytes(self) -> bytes:
        """Raw metadata section (opaque JSON blob)."""
        return self._metadata_bytes

    @property
    def index(self) -> list[ChunkIndexEntry]:
        return list(self._index)

    @property
    def compressor(self) -> ChunkCompressor:
        return self._compressor

    @property
    def chunk_count(self) -> int:
        return self._header.chunk_count

    def read_chunk(self, chunk_idx: int) -> bytes:
        """Read and decompress a full chunk, returning raw bytes.

        When ``max_cached_chunks > 0``, decompressed chunks are kept in
        an LRU cache to avoid repeated I/O and decompression.
        """
        if chunk_idx < 0 or chunk_idx >= len(self._index):
            raise IndexError(f"chunk_idx {chunk_idx} out of range [0, {len(self._index)})")

        if self._max_cached_chunks > 0:
            if chunk_idx in self._chunk_cache:
                self._chunk_cache.move_to_end(chunk_idx)
                return self._chunk_cache[chunk_idx]

        entry = self._index[chunk_idx]
        compressed = self._source.read_at(entry.byte_offset, entry.compressed_size)
        data = self._compressor.decompress(compressed)

        if self._max_cached_chunks > 0:
            self._chunk_cache[chunk_idx] = data
            if len(self._chunk_cache) > self._max_cached_chunks:
                self._chunk_cache.popitem(last=False)

        return data

    def clear_cache(self) -> None:
        """Drop all cached chunks."""
        self._chunk_cache.clear()
