"""
Demo: write and read FBC files for different schema types.

Usage::

    pip install vectorfile
    python demo.py
"""

from __future__ import annotations

import math
import os
import struct
import tempfile

from vectorfile import (
    Writer,
    Reader,
    ZlibCompressor,
    PrimitiveDType,
    mask_video_meta,
    point_tracks_meta,
    embeddings_meta,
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
    meta = mask_video_meta(
        width=320, height=180, fps=30.0,
        dtype=PrimitiveDType("u1"), chunk_frames=60,
    )
    with open(path, "wb+") as f:
        with Writer(f, meta, ZlibCompressor(level=6)) as w:
            for i in range(300):
                w.append_frame(_make_mask_frame(320, 180, i))

    with open(path, "rb") as f:
        reader = Reader(f)
        print(f"  schema : {reader.meta.schema_type} v{reader.meta.schema_version}")
        print(f"  fields : {reader.meta.fields}")
        print(f"  frames : {reader.frame_count}, frame_size: {reader.frame_byte_size}")
        print(f"  chunks : {len(reader.index)}")


def demo_point_tracks(path: str) -> None:
    meta = point_tracks_meta(
        num_points=128, point_dim=2, fps=30.0,
        dtype=PrimitiveDType("f4"), chunk_frames=60,
        source="synthetic",
    )
    with open(path, "wb+") as f:
        with Writer(f, meta, ZlibCompressor(level=4)) as w:
            for i in range(150):
                w.append_frame(_make_point_frame(128, 2, i))

    with open(path, "rb") as f:
        reader = Reader(f)
        print(f"  schema : {reader.meta.schema_type} v{reader.meta.schema_version}")
        print(f"  fields : {reader.meta.fields}")
        print(f"  user   : {reader.meta.user_meta}")
        print(f"  frames : {reader.frame_count}")


def demo_embeddings(path: str) -> None:
    meta = embeddings_meta(
        embedding_dim=512, fps=10.0,
        dtype=PrimitiveDType("f4"), chunk_frames=100,
        model="example-vit-b16",
    )
    with open(path, "wb+") as f:
        with Writer(f, meta, ZlibCompressor(level=3)) as w:
            for i in range(200):
                w.append_frame(_make_embed_frame(512, i))

    with open(path, "rb") as f:
        reader = Reader(f)
        print(f"  schema : {reader.meta.schema_type} v{reader.meta.schema_version}")
        print(f"  fields : {reader.meta.fields}")
        print(f"  user   : {reader.meta.user_meta}")
        print(f"  frames : {reader.frame_count}")


def main() -> None:
    tmp = tempfile.mkdtemp(prefix="fbc-demo-")

    print("=== mask_video ===")
    demo_mask_video(os.path.join(tmp, "masks.fbc"))

    print("\n=== point_tracks ===")
    demo_point_tracks(os.path.join(tmp, "points.fbc"))

    print("\n=== embeddings ===")
    demo_embeddings(os.path.join(tmp, "embeddings.fbc"))

    print(f"\nFiles written to {tmp}")


if __name__ == "__main__":
    main()
