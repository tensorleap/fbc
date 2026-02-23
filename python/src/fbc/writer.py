from __future__ import annotations

import struct
from typing import BinaryIO, List, Sequence

from .codec import ChunkCompressor
from .constants import (
    FOOTER_MAGIC,
    HEADER_MAGIC,
    HEADER_SIZE,
    FORMAT_VERSION,
    INDEX_ENTRY_SIZE,
)
from .types import ChunkIndexEntry


class Writer:
    """
    Stream-writes an FBC (Frame Binary Container) file.

    The writer is chunk-oriented — it compresses and writes opaque byte
    blobs.  It knows nothing about frames or metadata semantics.

    Metadata is provided at :meth:`finalize` time so it can include
    summary data computed during writing (e.g. frame count).

    Usage::

        with meta.writer(Writer(f, ZlibCompressor())) as fw:
            fw.write_many(frames)
    """

    def __init__(
        self,
        out: BinaryIO,
        compressor: ChunkCompressor,
        *,
        close_out: bool = False,
    ):
        self._out = out
        self._close_out = close_out
        self._compressor = compressor
        self._finalized = False

        self._chunks: List[ChunkIndexEntry] = []

        self._write_header()

    # -- context manager ----------------------------------------------------

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        try:
            if exc_type is None:
                self.finalize()
        finally:
            if self._close_out:
                try:
                    self._out.close()
                except Exception:
                    pass

    # -- public properties --------------------------------------------------

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    # -- public methods -----------------------------------------------------

    def append_chunk(self, data: bytes) -> ChunkIndexEntry:
        """Compress *data* and write it as the next chunk."""
        compressed = self._compressor.compress(data)

        byte_offset = self._tell()
        self._out.write(compressed)

        entry = ChunkIndexEntry(
            byte_offset=byte_offset,
            compressed_size=len(compressed),
            uncompressed_size=len(data),
        )
        self._chunks.append(entry)
        return entry

    def finalize(
        self,
        *,
        metadata: bytes = b"{}",
    ) -> Sequence[ChunkIndexEntry]:
        """Write metadata, index, and footer.

        The metadata blob is provided here — after all chunks have been
        written — so it can include summary data computed during writing.

        Safe to call multiple times — subsequent calls are no-ops.
        """
        if self._finalized:
            return list(self._chunks)
        self._finalized = True

        # --- metadata section ---
        metadata_offset = self._tell()
        self._out.write(metadata)
        metadata_size = len(metadata)

        # --- index section ---
        index_offset = self._tell()
        index_bytes = self._build_index_bytes(self._chunks)
        self._out.write(index_bytes)
        index_size = len(index_bytes)

        # --- footer (32 bytes) ---
        footer = struct.pack(
            "<4sIQIQI",
            FOOTER_MAGIC,
            self._compressor.compressor_id(),
            metadata_offset,
            metadata_size,
            index_offset,
            index_size,
        )
        self._out.write(footer)

        self._out.flush()
        return list(self._chunks)

    # -- internals ----------------------------------------------------------

    def _tell(self) -> int:
        pos = self._out.tell()
        if not isinstance(pos, int):
            raise RuntimeError("Output stream must be seekable/tellable")
        return pos

    def _write_header(self) -> None:
        if self._tell() != 0:
            raise RuntimeError("Writer must begin at position 0")
        self._out.write(struct.pack("<4sI", HEADER_MAGIC, FORMAT_VERSION))

    @staticmethod
    def _build_index_bytes(entries: Sequence[ChunkIndexEntry]) -> bytes:
        out = bytearray(len(entries) * INDEX_ENTRY_SIZE)
        off = 0
        for e in entries:
            struct.pack_into(
                "<QIIQ",
                out,
                off,
                e.byte_offset,
                e.compressed_size,
                e.uncompressed_size,
                0,  # reserved
            )
            off += INDEX_ENTRY_SIZE
        return bytes(out)
