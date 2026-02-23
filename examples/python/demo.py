"""
Demo: write and read FBC files for different schema types.

Usage::

    pip install fbc
    python demo.py
"""

from __future__ import annotations

import math
import os
import struct
import tempfile

from fbc import (
    Writer,
    Reader,
    ZlibCompressor,
    PrimitiveDType,
    PixelVideoMeta,
    PointTracksMeta,
    EmbeddingsMeta,
    metadata_from_json_bytes,
)


def _make_mask_frame(width: int, height: int, frame_idx: int) -> bytes:
    out = bytearray(width * height)
    cx = (math.sin(frame_idx * 0.08) * 0.35 + 0.5) * width
    cy = (math.cos(frame_idx * 0.06) * 0.35 + 0.5) * height
    r = min(width, height) * 0.25
    for y in range(height):
        dy = y - cy
        row = y * width
        for x in range(width):
            dx = x - cx
            if (dx * dx + dy * dy) ** 0.5 < r:
                out[row + x] = 3
            elif (x // 32) % 3 == 0:
                out[row + x] = 7
    return bytes(out)


def _make_point_frame(num_points: int, point_dim: int, frame_idx: int) -> bytes:
    buf = bytearray(num_points * point_dim * 4)
    off = 0
    for p in range(num_points):
        angle = frame_idx * 0.05 + p * 0.1
        struct.pack_into("<f", buf, off, math.sin(angle) * 100 + 200)
        off += 4
        struct.pack_into("<f", buf, off, math.cos(angle) * 100 + 200)
        off += 4
    return bytes(buf)


def _make_embed_frame(dim: int, frame_idx: int) -> bytes:
    buf = bytearray(dim * 4)
    for i in range(dim):
        struct.pack_into("<f", buf, i * 4, math.sin(frame_idx * 0.01 + i * 0.1))
    return bytes(buf)


def demo_mask_video(path: str) -> None:
    meta = PixelVideoMeta(
        width=320, height=180, _fps=30.0,
        dtype=PrimitiveDType("u1"), _chunk_frames=60,
    )
    with open(path, "wb+") as f:
        with meta.writer(Writer(f, ZlibCompressor(level=6))) as fw:
            fw.write_many(_make_mask_frame(320, 180, i) for i in range(300))

    with open(path, "rb") as f:
        reader = Reader(f)
        m = metadata_from_json_bytes(reader.metadata_bytes)
        fr = m.reader(reader)
        print(f"  type   : {m.type} v{m.version}")
        print(f"  size   : {m.width}x{m.height}")
        print(f"  frames : {fr.frame_count}, frame_size={m.frame_byte_size}")
        print(f"  chunks : {reader.chunk_count}")
        grid = fr.decode(0)
        print(f"  frame0 : {len(grid)} rows x {len(grid[0])} cols (decoded)")


def demo_point_tracks(path: str) -> None:
    meta = PointTracksMeta(
        num_points=128, point_dim=2, _fps=30.0,
        dtype=PrimitiveDType("f4"), _chunk_frames=60,
        user_meta={"source": "synthetic"},
    )
    with open(path, "wb+") as f:
        with meta.writer(Writer(f, ZlibCompressor(level=4))) as fw:
            fw.write_many(_make_point_frame(128, 2, i) for i in range(150))

    with open(path, "rb") as f:
        reader = Reader(f)
        m = metadata_from_json_bytes(reader.metadata_bytes)
        fr = m.reader(reader)
        print(f"  type   : {m.type} v{m.version}")
        print(f"  points : {m.num_points} x {m.point_dim}D")
        print(f"  user   : {m.user_meta}")
        print(f"  frames : {fr.frame_count}")
        pts = fr.decode(0)
        print(f"  frame0 : {len(pts)} points, first=({pts[0][0]:.1f}, {pts[0][1]:.1f})")


def demo_embeddings(path: str) -> None:
    meta = EmbeddingsMeta(
        embedding_dim=512, _fps=10.0,
        dtype=PrimitiveDType("f4"), _chunk_frames=100,
        user_meta={"model": "example-vit-b16"},
    )
    with open(path, "wb+") as f:
        with meta.writer(Writer(f, ZlibCompressor(level=3))) as fw:
            fw.write_many(_make_embed_frame(512, i) for i in range(200))

    with open(path, "rb") as f:
        reader = Reader(f)
        m = metadata_from_json_bytes(reader.metadata_bytes)
        fr = m.reader(reader)
        print(f"  type   : {m.type} v{m.version}")
        print(f"  dim    : {m.embedding_dim}")
        print(f"  user   : {m.user_meta}")
        print(f"  frames : {fr.frame_count}")
        vec = fr.decode(0)
        print(f"  frame0 : [{vec[0]:.4f}, {vec[1]:.4f}, ...] (len={len(vec)})")


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="fbc-demo-")

    print("=== pixel_video ===")
    demo_mask_video(os.path.join(tmp, "masks.fbc"))

    print("\n=== point_tracks ===")
    demo_point_tracks(os.path.join(tmp, "points.fbc"))

    print("\n=== embeddings ===")
    demo_embeddings(os.path.join(tmp, "embeddings.fbc"))

    print(f"\nFiles written to {tmp}")


if __name__ == "__main__":
    main()
