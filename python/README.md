# fbc

Python implementation of the **FBC (Frame Binary Container)** format — a chunked, compressed binary format for frame-based vector data.

## Install

```bash
pip install fbc
```

Optional compression backends:

```bash
pip install fbc[zstd]     # zstandard
pip install fbc[lz4]      # lz4
pip install fbc[all]      # all optional codecs
```

## Quick start

```python
from fbc import Writer, Reader, ZlibCompressor, PrimitiveDType, PixelVideoMeta

meta = PixelVideoMeta(
    width=320, height=180, _fps=30.0,
    dtype=PrimitiveDType("u1"), _chunk_frames=60,
)

# Write (raw bytes)
with open("masks.fbc", "wb+") as f:
    with Writer(f, meta, ZlibCompressor()) as w:
        for frame_bytes in your_frames:
            w.append_frame(frame_bytes)

# Write (typed — encode_frame called automatically)
with open("masks.fbc", "wb+") as f:
    with Writer(f, meta, ZlibCompressor()) as w:
        w.append(pixel_grid)  # list[list[int]]

# Read
with open("masks.fbc", "rb") as f:
    reader = Reader(f)
    print(reader.meta.type)    # "pixel_video"
    print(reader.meta.width)   # 320
    raw   = reader.read_frame(42)   # bytes
    grid  = reader.read(42)         # list[list[int]]
```

## Built-in metadata types

| Class | Key fields | Use case |
|---|---|---|
| `PixelVideoMeta` | width, height | Segmentation masks, labels |
| `DepthMapMeta` | width, height | Depth / disparity maps |
| `OpticalFlowMeta` | width, height | Dense flow (u, v) |
| `PointTracksMeta` | num_points, point_dim | 2D/3D point tracking |
| `EmbeddingsMeta` | embedding_dim | Per-frame feature vectors |
| `BoundingBoxesMeta` | max_objects, box_dim | Fixed-capacity bbox arrays |
| `ScalarSignalsMeta` | num_channels | Time-series scalars |

Implement the `Metadata` base class and call `register_metadata` to add your own types.

See [`examples/`](../examples/) for a demo script and an HTTP Range server.
