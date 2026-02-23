from __future__ import annotations

import io
import struct
from typing import BinaryIO, List, Tuple

from .codec import ChunkCompressor, compressor_for_id
from .constants import (
    FOOTER_MAGIC,
    FOOTER_SIZE,
    HEADER_MAGIC,
    HEADER_SIZE,
    FORMAT_VERSION,
    INDEX_ENTRY_SIZE,
)
from .meta import ChunkIndexEntry, Metadata, ParsedHeader, metadata_from_json_bytes


# ---------------------------------------------------------------------------
# Low-level read helpers
# ---------------------------------------------------------------------------

def read_header(fp: BinaryIO) -> ParsedHeader:
    fp.seek(0, io.SEEK_SET)
    raw = fp.read(HEADER_SIZE)
    if len(raw) != HEADER_SIZE:
        raise ValueError("File too small for header")

    magic, version = struct.unpack_from("<4sI", raw, 0)
    if magic != HEADER_MAGIC:
        raise ValueError(f"Bad magic: {magic!r}")
    if version != FORMAT_VERSION:
        raise ValueError(f"Unsupported version: {version}")

    compressor_id = struct.unpack_from("<I", raw, 8)[0]
    frame_count, chunk_count = struct.unpack_from("<II", raw, 12)
    chunk_frames = struct.unpack_from("<I", raw, 20)[0]
    frame_byte_size = struct.unpack_from("<I", raw, 24)[0]

    return ParsedHeader(
        version=version,
        compressor_id=compressor_id,
        frame_count=frame_count,
        chunk_count=chunk_count,
        chunk_frames=chunk_frames,
        frame_byte_size=frame_byte_size,
    )


def read_footer(fp: BinaryIO) -> tuple[int, int, int, int]:
    """Return (metadata_offset, metadata_size, index_offset, index_size)."""
    fp.seek(-FOOTER_SIZE, io.SEEK_END)
    raw = fp.read(FOOTER_SIZE)
    if len(raw) != FOOTER_SIZE:
        raise ValueError("File too small for footer")
    magic, meta_off, meta_sz, idx_off, idx_sz, _reserved = struct.unpack(
        "<4sQIQII", raw
    )
    if magic != FOOTER_MAGIC:
        raise ValueError(f"Bad footer magic: {magic!r}")
    return meta_off, meta_sz, idx_off, idx_sz


def read_metadata(fp: BinaryIO) -> Metadata:
    """Read and deserialise the JSON metadata section via the registry."""
    meta_off, meta_sz, _, _ = read_footer(fp)
    fp.seek(meta_off, io.SEEK_SET)
    raw = fp.read(meta_sz)
    if len(raw) != meta_sz:
        raise ValueError("Metadata section truncated")
    return metadata_from_json_bytes(raw)


def read_index(fp: BinaryIO) -> list[ChunkIndexEntry]:
    hdr = read_header(fp)
    _, _, idx_off, idx_sz = read_footer(fp)

    expected = hdr.chunk_count * INDEX_ENTRY_SIZE
    if idx_sz != expected:
        raise ValueError(f"Index size mismatch: footer={idx_sz}, expected={expected}")

    fp.seek(idx_off, io.SEEK_SET)
    raw = fp.read(idx_sz)
    entries: List[ChunkIndexEntry] = []
    off = 0
    for _ in range(hdr.chunk_count):
        sf, fc, bo, cs, us, _reserved = struct.unpack_from("<IIQIIQ", raw, off)
        entries.append(
            ChunkIndexEntry(
                start_frame=sf,
                frame_count=fc,
                byte_offset=bo,
                compressed_size=cs,
                uncompressed_size=us,
            )
        )
        off += INDEX_ENTRY_SIZE
    return entries


# ---------------------------------------------------------------------------
# High-level reader (local file)
# ---------------------------------------------------------------------------

class Reader:
    """
    Random-access reader for FBC files.

    Usage::

        with open("data.fbc", "rb") as f:
            r = Reader(f)
            print(r.meta.type, r.frame_count)
            pixels = r.read(42)       # decoded via meta.decode_frame
            raw    = r.read_frame(42)  # raw bytes
    """

    def __init__(self, fp: BinaryIO) -> None:
        self._fp = fp
        self._header = read_header(fp)
        self._meta = read_metadata(fp)
        self._index = read_index(fp)
        self._compressor = compressor_for_id(self._header.compressor_id)

    @property
    def header(self) -> ParsedHeader:
        return self._header

    @property
    def meta(self) -> Metadata:
        return self._meta

    @property
    def index(self) -> list[ChunkIndexEntry]:
        return list(self._index)

    @property
    def compressor(self) -> ChunkCompressor:
        return self._compressor

    @property
    def frame_count(self) -> int:
        return self._header.frame_count

    @property
    def frame_byte_size(self) -> int:
        return self._header.frame_byte_size

    def read_chunk_raw(self, chunk_idx: int) -> bytes:
        """Read and decompress a full chunk, returning raw frame bytes."""
        if chunk_idx < 0 or chunk_idx >= len(self._index):
            raise IndexError(f"chunk_idx {chunk_idx} out of range [0, {len(self._index)})")
        entry = self._index[chunk_idx]
        self._fp.seek(entry.byte_offset, io.SEEK_SET)
        compressed = self._fp.read(entry.compressed_size)
        return self._compressor.decompress(compressed)

    def read_frame(self, frame_idx: int) -> bytes:
        """Read a single frame by global frame index."""
        if frame_idx < 0 or frame_idx >= self._header.frame_count:
            raise IndexError(
                f"frame_idx {frame_idx} out of range [0, {self._header.frame_count})"
            )
        chunk_idx, local_frame = self._locate_frame(frame_idx)
        raw = self.read_chunk_raw(chunk_idx)
        fbs = self._header.frame_byte_size
        start = local_frame * fbs
        return raw[start : start + fbs]

    def read(self, frame_idx: int) -> object:
        """Read a single frame and decode via ``meta.decode_frame``."""
        return self._meta.decode_frame(self.read_frame(frame_idx))

    def read_frames(self, start: int, count: int) -> list[bytes]:
        """Read a contiguous range of raw frame bytes."""
        return [self.read_frame(i) for i in range(start, start + count)]

    def _locate_frame(self, frame_idx: int) -> tuple[int, int]:
        """Return (chunk_index, local_frame_offset) for a global frame index."""
        for ci, entry in enumerate(self._index):
            if entry.start_frame <= frame_idx < entry.start_frame + entry.frame_count:
                return ci, frame_idx - entry.start_frame
        raise IndexError(f"Frame {frame_idx} not found in index")
