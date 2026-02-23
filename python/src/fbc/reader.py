from __future__ import annotations

import struct
from collections import OrderedDict
from typing import BinaryIO, List, Union

from .codec import ChunkCompressor, compressor_for_id
from .constants import (
    FOOTER_MAGIC,
    FOOTER_SIZE,
    HEADER_MAGIC,
    HEADER_SIZE,
    FORMAT_VERSION,
    INDEX_ENTRY_SIZE,
)
from .meta import ChunkIndexEntry, ParsedFooter, ParsedHeader
from .source import DataSource, FileSource


# ---------------------------------------------------------------------------
# Pure-buffer parse helpers (no I/O)
# ---------------------------------------------------------------------------

def parse_header(raw: bytes) -> int:
    """Validate the header and return the format version."""
    if len(raw) < HEADER_SIZE:
        raise ValueError("Buffer too small for header")

    magic, version = struct.unpack_from("<4sI", raw, 0)
    if magic != HEADER_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported version: {version}")

    return version


def parse_footer(raw: bytes) -> ParsedFooter:
    """Parse the 32-byte footer."""
    if len(raw) < FOOTER_SIZE:
        raise ValueError("Buffer too small for footer")
    magic, comp_id, meta_off, meta_sz, idx_off, idx_sz = struct.unpack(
        "<4sIQIQI", raw
    )
    if magic != FOOTER_MAGIC:
        raise ValueError(f"Bad footer magic: {magic!r}")
    return ParsedFooter(
        compressor_id=comp_id,
        metadata_offset=meta_off,
        metadata_size=meta_sz,
        index_offset=idx_off,
        index_size=idx_sz,
    )


def parse_index(raw: bytes) -> List[ChunkIndexEntry]:
    """Parse the index table. chunk_count is derived from the buffer length."""
    if len(raw) % INDEX_ENTRY_SIZE != 0:
        raise ValueError(
            f"Index buffer size {len(raw)} is not a multiple of {INDEX_ENTRY_SIZE}"
        )
    chunk_count = len(raw) // INDEX_ENTRY_SIZE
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
# Convenience wrappers that read from a BinaryIO
# ---------------------------------------------------------------------------

def read_header(fp: BinaryIO) -> ParsedHeader:
    """Read the header + footer and return a combined :class:`ParsedHeader`."""
    fp.seek(0)
    version = parse_header(fp.read(HEADER_SIZE))

    fp.seek(-FOOTER_SIZE, 2)
    footer = parse_footer(fp.read(FOOTER_SIZE))

    return ParsedHeader(
        version=version,
        compressor_id=footer.compressor_id,
        chunk_count=footer.index_size // INDEX_ENTRY_SIZE,
    )


def read_footer(fp: BinaryIO) -> ParsedFooter:
    fp.seek(-FOOTER_SIZE, 2)
    return parse_footer(fp.read(FOOTER_SIZE))


def read_metadata_bytes(fp: BinaryIO) -> bytes:
    """Read the raw metadata section as bytes (opaque JSON blob)."""
    footer = read_footer(fp)
    fp.seek(footer.metadata_offset)
    raw = fp.read(footer.metadata_size)
    if len(raw) != footer.metadata_size:
        raise ValueError("Metadata section truncated")
    return raw


def read_index(fp: BinaryIO) -> list[ChunkIndexEntry]:
    footer = read_footer(fp)
    fp.seek(footer.index_offset)
    return parse_index(fp.read(footer.index_size))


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

    Reading flow:
      1. Read file size
      2. Read footer (last 32 bytes) → compressor_id, offsets
      3. Read metadata + index in one shot (contiguous)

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

        # 1. Validate header (magic + version)
        hdr_raw = self._source.read_at(0, HEADER_SIZE)
        version = parse_header(hdr_raw)

        # 2. Read footer (last 32 bytes)
        footer_raw = self._source.read_at(sz - FOOTER_SIZE, FOOTER_SIZE)
        footer = parse_footer(footer_raw)

        # 3. Read metadata + index in a single I/O (they're contiguous)
        combined_start = footer.metadata_offset
        combined_end = footer.index_offset + footer.index_size
        combined = self._source.read_at(combined_start, combined_end - combined_start)

        self._metadata_bytes = combined[: footer.metadata_size]
        idx_raw = combined[footer.metadata_size :]

        chunk_count = footer.index_size // INDEX_ENTRY_SIZE
        self._index = parse_index(idx_raw)

        self._header = ParsedHeader(
            version=version,
            compressor_id=footer.compressor_id,
            chunk_count=chunk_count,
        )

        self._compressor = compressor_for_id(footer.compressor_id)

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
