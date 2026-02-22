"""
Chunk compressor/decompressor implementations and registry.

Compressor IDs (stored in file header):
  0 = none (passthrough)
  1 = zlib
  2 = zstd  (requires `zstandard` package)
  3 = lz4   (requires `lz4` package)
  4 = snappy (requires `python-snappy` package)
  5 = brotli (requires `brotli` package)
"""

from __future__ import annotations

import zlib
from typing import Dict, List, Protocol, Tuple, runtime_checkable


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@runtime_checkable
class ChunkCompressor(Protocol):
    def compress(self, data: bytes) -> bytes: ...
    def decompress(self, data: bytes) -> bytes: ...
    def name(self) -> str: ...
    def compressor_id(self) -> int: ...


# ---------------------------------------------------------------------------
# Built-in compressors
# ---------------------------------------------------------------------------

class NoopCompressor:
    """Passthrough: no compression."""

    def compress(self, data: bytes) -> bytes:
        return data

    def decompress(self, data: bytes) -> bytes:
        return data

    def name(self) -> str:
        return "none"

    def compressor_id(self) -> int:
        return 0


class ZlibCompressor:
    """Standard zlib (deflate) compression."""

    def __init__(self, level: int = 6):
        self.level = level

    def compress(self, data: bytes) -> bytes:
        return zlib.compress(data, level=self.level)

    def decompress(self, data: bytes) -> bytes:
        return zlib.decompress(data)

    def name(self) -> str:
        return f"zlib(level={self.level})"

    def compressor_id(self) -> int:
        return 1


class ZstdCompressor:
    """
    Zstandard compression.  Install: pip install zstandard
    Offers excellent ratio/speed trade-off; best general-purpose choice.
    """

    def __init__(self, level: int = 3):
        import zstandard  # noqa: F811
        self._level = level
        self._cctx = zstandard.ZstdCompressor(level=level)
        self._dctx = zstandard.ZstdDecompressor()

    def compress(self, data: bytes) -> bytes:
        return self._cctx.compress(data)

    def decompress(self, data: bytes) -> bytes:
        return self._dctx.decompress(data, max_output_size=len(data) * 20)

    def name(self) -> str:
        return f"zstd(level={self._level})"

    def compressor_id(self) -> int:
        return 2


class LZ4Compressor:
    """
    LZ4 frame compression.  Install: pip install lz4
    Extremely fast decompression; good for real-time playback.
    """

    def __init__(self, level: int = 0):
        import lz4.frame  # noqa: F811
        self._level = level
        self._lz4 = lz4.frame

    def compress(self, data: bytes) -> bytes:
        return self._lz4.compress(data, compression_level=self._level)

    def decompress(self, data: bytes) -> bytes:
        return self._lz4.decompress(data)

    def name(self) -> str:
        return f"lz4(level={self._level})"

    def compressor_id(self) -> int:
        return 3


class SnappyCompressor:
    """
    Snappy compression.  Install: pip install python-snappy
    Prioritises speed over ratio; great for low-latency streaming.
    """

    def __init__(self) -> None:
        import snappy  # noqa: F811
        self._snappy = snappy

    def compress(self, data: bytes) -> bytes:
        return self._snappy.compress(data)

    def decompress(self, data: bytes) -> bytes:
        return self._snappy.decompress(data)

    def name(self) -> str:
        return "snappy"

    def compressor_id(self) -> int:
        return 4


class BrotliCompressor:
    """
    Brotli compression.  Install: pip install brotli
    Excellent compression ratio; well-suited for serving over HTTP.
    """

    def __init__(self, quality: int = 5):
        import brotli  # noqa: F811
        self._quality = quality
        self._brotli = brotli

    def compress(self, data: bytes) -> bytes:
        return self._brotli.compress(data, quality=self._quality)

    def decompress(self, data: bytes) -> bytes:
        return self._brotli.decompress(data)

    def name(self) -> str:
        return f"brotli(quality={self._quality})"

    def compressor_id(self) -> int:
        return 5


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_COMPRESSOR_FACTORIES: Dict[int, type] = {
    0: NoopCompressor,
    1: ZlibCompressor,
    2: ZstdCompressor,
    3: LZ4Compressor,
    4: SnappyCompressor,
    5: BrotliCompressor,
}

_ID_TO_NAME: Dict[int, str] = {
    0: "none",
    1: "zlib",
    2: "zstd",
    3: "lz4",
    4: "snappy",
    5: "brotli",
}


def compressor_for_id(compressor_id: int) -> ChunkCompressor:
    """Instantiate a compressor/decompressor by its numeric ID (from the file header)."""
    cls = _COMPRESSOR_FACTORIES.get(compressor_id)
    if cls is None:
        raise ValueError(
            f"Unknown compressor_id {compressor_id}. "
            f"Known IDs: {sorted(_COMPRESSOR_FACTORIES)}"
        )
    return cls()


def compressor_for_name(name: str) -> ChunkCompressor:
    """Instantiate a compressor by short name (e.g. 'zstd', 'lz4')."""
    for cid, n in _ID_TO_NAME.items():
        if n == name:
            return compressor_for_id(cid)
    raise ValueError(
        f"Unknown compressor name {name!r}. "
        f"Known names: {sorted(_ID_TO_NAME.values())}"
    )


def available_compressors() -> List[Tuple[int, str]]:
    """Return list of (id, name) pairs for all registered compressors."""
    return sorted(_ID_TO_NAME.items())
