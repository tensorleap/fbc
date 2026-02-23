from __future__ import annotations

import io

import pytest

from fbc import (
    PrimitiveDType,
    PixelVideoMeta,
    PointTracksMeta,
    EmbeddingsMeta,
    Writer,
    ZlibCompressor,
)


@pytest.fixture()
def mask_meta() -> PixelVideoMeta:
    return PixelVideoMeta(
        width=16, height=8, _fps=30.0,
        dtype=PrimitiveDType("u1"), _chunk_frames=4,
    )


@pytest.fixture()
def points_meta() -> PointTracksMeta:
    return PointTracksMeta(
        num_points=10, point_dim=2, _fps=30.0,
        dtype=PrimitiveDType("f4"), _chunk_frames=5,
    )


@pytest.fixture()
def embed_meta() -> EmbeddingsMeta:
    return EmbeddingsMeta(
        embedding_dim=64,
        dtype=PrimitiveDType("f4"), _chunk_frames=10,
    )


def write_test_file(meta, num_frames: int = 20) -> io.BytesIO:
    buf = io.BytesIO()
    with meta.writer(Writer(buf, ZlibCompressor(level=1))) as fw:
        fw.write_many(bytes([i & 0xFF] * meta.frame_byte_size) for i in range(num_frames))
    buf.seek(0)
    return buf


@pytest.fixture()
def mask_file(mask_meta: PixelVideoMeta) -> io.BytesIO:
    return write_test_file(mask_meta)


@pytest.fixture()
def points_file(points_meta: PointTracksMeta) -> io.BytesIO:
    return write_test_file(points_meta, num_frames=15)
