"""Tests for each compressor implementation."""

from __future__ import annotations

import pytest

from vectorfile import (
    NoopCompressor,
    ZlibCompressor,
    compressor_for_id,
    compressor_for_name,
    available_compressors,
)


SAMPLE = b"A" * 10_000 + b"B" * 5_000 + bytes(range(256)) * 10


class TestNoop:
    def test_roundtrip(self):
        c = NoopCompressor()
        assert c.decompress(c.compress(SAMPLE)) == SAMPLE

    def test_identity(self):
        c = NoopCompressor()
        assert c.compress(SAMPLE) == SAMPLE

    def test_id(self):
        assert NoopCompressor().compressor_id() == 0


class TestZlib:
    @pytest.mark.parametrize("level", [1, 6, 9])
    def test_roundtrip(self, level):
        c = ZlibCompressor(level=level)
        compressed = c.compress(SAMPLE)
        assert c.decompress(compressed) == SAMPLE
        assert len(compressed) < len(SAMPLE)

    def test_id(self):
        assert ZlibCompressor().compressor_id() == 1


class TestRegistry:
    def test_for_id(self):
        c = compressor_for_id(0)
        assert c.compressor_id() == 0
        c = compressor_for_id(1)
        assert c.compressor_id() == 1

    def test_for_name(self):
        c = compressor_for_name("zlib")
        assert c.compressor_id() == 1

    def test_unknown_id(self):
        with pytest.raises(ValueError, match="Unknown compressor_id"):
            compressor_for_id(99)

    def test_unknown_name(self):
        with pytest.raises(ValueError, match="Unknown compressor name"):
            compressor_for_name("imaginary")

    def test_available(self):
        codecs = available_compressors()
        assert (0, "none") in codecs
        assert (1, "zlib") in codecs


class TestOptionalCodecs:
    """Try optional codecs if installed; skip otherwise."""

    def _try_import(self, cid: int):
        try:
            return compressor_for_id(cid)
        except Exception:
            pytest.skip(f"compressor_id={cid} not available")

    @pytest.mark.parametrize("cid", [2, 3, 4, 5])
    def test_roundtrip(self, cid):
        c = self._try_import(cid)
        compressed = c.compress(SAMPLE)
        assert c.decompress(compressed) == SAMPLE
