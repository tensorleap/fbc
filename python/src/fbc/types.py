"""Structural data types for the FBC binary container."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkIndexEntry:
    byte_offset: int
    compressed_size: int
    uncompressed_size: int


@dataclass(frozen=True)
class ParsedFooter:
    compressor_id: int
    metadata_offset: int
    metadata_size: int
    index_offset: int
    index_size: int
