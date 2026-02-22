from __future__ import annotations

import io
import struct
from typing import BinaryIO, List, Optional, Sequence

from .codec import ChunkCompressor
from .constants import (
    FOOTER_MAGIC,
    HEADER_MAGIC,
    HEADER_SIZE,
    FORMAT_VERSION,
    INDEX_ENTRY_SIZE,
)
from .meta import ChunkIndexEntry, Metadata, metadata_to_json_bytes


class Writer:
    """
    Stream-writes an FBC (Frame Binary Container) file.

    Usage::

        meta = PixelVideoMeta(width=320, height=180, _fps=30,
                               dtype=PrimitiveDType("u1"), _chunk_frames=60)

        with open("out.fbc", "wb+") as f:
            with Writer(f, meta, compressor) as w:
                for frame in frames:
                    w.append_frame(frame)

    The ``append`` method accepts structured data and calls
    ``meta.encode_frame`` automatically::

        w.append([[0, 1, 2], [3, 4, 5]])
    """

    def __init__(
        self,
        out: BinaryIO,
        meta: Metadata,
        compressor: ChunkCompressor,
        *,
        close_out: bool = False,
    ):
        if meta.frame_byte_size <= 0:
            raise ValueError("frame_byte_size must be > 0")
        if meta.chunk_frames <= 0:
            raise ValueError("chunk_frames must be > 0")

        self._out = out
        self._close_out = close_out
        self._meta = meta
        self._compressor = compressor

        self._frame_byte_size = meta.frame_byte_size

        self._buf = bytearray()
        self._buf_frame_count = 0
        self._next_frame_index = 0

        self._chunks: List[ChunkIndexEntry] = []

        self._write_header_placeholder()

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
    def meta(self) -> Metadata:
        return self._meta

    @property
    def frame_byte_size(self) -> int:
        return self._frame_byte_size

    @property
    def frame_count(self) -> int:
        return self._next_frame_index

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    # -- public methods -----------------------------------------------------

    def append(self, data: object) -> int:
        """Encode *data* via ``meta.encode_frame`` and append the raw bytes."""
        return self.append_frame(self._meta.encode_frame(data))

    def append_frame(self, frame_bytes: bytes) -> int:
        if len(frame_bytes) != self._frame_byte_size:
            raise ValueError(
                f"frame_bytes wrong size: expected {self._frame_byte_size}, "
                f"got {len(frame_bytes)}"
            )

        idx = self._next_frame_index
        self._next_frame_index += 1

        self._buf.extend(frame_bytes)
        self._buf_frame_count += 1

        if self._buf_frame_count >= self._meta.chunk_frames:
            self._flush_chunk_internal()

        return idx

    def flush_chunk(self) -> Optional[ChunkIndexEntry]:
        if self._buf_frame_count == 0:
            return None
        return self._flush_chunk_internal()

    def finalize(self) -> Sequence[ChunkIndexEntry]:
        if self._buf_frame_count > 0:
            self._flush_chunk_internal()

        # --- metadata section ---
        meta_bytes = metadata_to_json_bytes(self._meta)
        metadata_offset = self._tell()
        self._out.write(meta_bytes)
        metadata_size = len(meta_bytes)

        # --- index section ---
        index_offset = self._tell()
        index_bytes = self._build_index_bytes(self._chunks)
        self._out.write(index_bytes)
        index_size = len(index_bytes)

        # --- footer (32 bytes) ---
        footer = struct.pack(
            "<4sQIQII",
            FOOTER_MAGIC,
            metadata_offset,
            metadata_size,
            index_offset,
            index_size,
            0,  # reserved u32
        )
        self._out.write(footer)

        # --- patch header ---
        self._patch_header(
            frame_count=self.frame_count,
            chunk_count=self.chunk_count,
            compressor_id=self._compressor.compressor_id(),
        )

        self._out.flush()
        return list(self._chunks)

    # -- internals ----------------------------------------------------------

    def _tell(self) -> int:
        pos = self._out.tell()
        if not isinstance(pos, int):
            raise RuntimeError("Output stream must be seekable/tellable")
        return pos

    def _seek(self, pos: int) -> None:
        self._out.seek(pos, io.SEEK_SET)

    def _write_header_placeholder(self) -> None:
        m = self._meta
        compressor_id = self._compressor.compressor_id()

        header = bytearray(HEADER_SIZE)

        struct.pack_into("<4sI", header, 0, HEADER_MAGIC, FORMAT_VERSION)
        struct.pack_into("<I", header, 8, compressor_id)
        struct.pack_into("<II", header, 12, 0, 0)  # frame_count, chunk_count — patched
        struct.pack_into("<I", header, 20, m.chunk_frames)
        struct.pack_into("<I", header, 24, m.frame_byte_size)

        if self._tell() != 0:
            raise RuntimeError("Writer must begin at position 0")
        self._out.write(header)

    def _patch_header(
        self, *, frame_count: int, chunk_count: int, compressor_id: int
    ) -> None:
        cur = self._tell()
        self._seek(8)
        self._out.write(struct.pack("<I", compressor_id))
        self._seek(12)
        self._out.write(struct.pack("<II", frame_count, chunk_count))
        self._seek(cur)

    def _flush_chunk_internal(self) -> ChunkIndexEntry:
        start_frame = self._next_frame_index - self._buf_frame_count
        frame_count = self._buf_frame_count
        uncompressed = bytes(self._buf)

        compressed = self._compressor.compress(uncompressed)

        byte_offset = self._tell()
        self._out.write(compressed)

        entry = ChunkIndexEntry(
            start_frame=start_frame,
            frame_count=frame_count,
            byte_offset=byte_offset,
            compressed_size=len(compressed),
            uncompressed_size=len(uncompressed),
        )
        self._chunks.append(entry)

        self._buf.clear()
        self._buf_frame_count = 0

        return entry

    @staticmethod
    def _build_index_bytes(entries: Sequence[ChunkIndexEntry]) -> bytes:
        out = bytearray(len(entries) * INDEX_ENTRY_SIZE)
        off = 0
        for e in entries:
            struct.pack_into(
                "<IIQIIQ",
                out,
                off,
                e.start_frame,
                e.frame_count,
                e.byte_offset,
                e.compressed_size,
                e.uncompressed_size,
                0,  # reserved
            )
            off += INDEX_ENTRY_SIZE
        return bytes(out)
