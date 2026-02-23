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
from fbc import (
    Writer, Reader, ZlibCompressor, PrimitiveDType,
    PixelVideoMeta, metadata_from_json_bytes,
)

meta = PixelVideoMeta(
    width=320, height=180, _fps=30.0,
    dtype=PrimitiveDType("u1"), _chunk_frames=60,
)

# Write — FrameWriter handles chunk assembly and finalize
with open("masks.fbc", "wb+") as f:
    with meta.writer(Writer(f, ZlibCompressor())) as fw:
        for frame_bytes in your_frames:
            fw.write(frame_bytes)
        # or encode structured data:
        fw.write(meta.encode_frame(pixel_grid))

# Read — FrameReader provides frame-level random access
with open("masks.fbc", "rb") as f:
    reader = Reader(f)
    m = metadata_from_json_bytes(reader.metadata_bytes)
    fr = m.reader(reader)

    print(fr.frame_count)             # total frames
    print(fr.fps)                     # playback rate
    raw  = fr.read(42)                # raw bytes
    grid = fr.decode(42)              # decoded (list[list[int]])

    for raw_frame in fr:              # iterate all frames
        ...
    for decoded in fr.decode_range(): # iterate all decoded
        ...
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

Implement the `FrameMetadata` base class and call `register_metadata` to add your own types.

## HTTP reading

```python
from fbc import Reader, HttpSource, metadata_from_json_bytes

reader = Reader(HttpSource("https://cdn.example.com/masks.fbc"))
m = metadata_from_json_bytes(reader.metadata_bytes)
fr = m.reader(reader)
raw = fr.read(42)
```

Supply a custom `HttpFetcher` to use your own HTTP client instead of the default `urllib` one.

See [`examples/`](../examples/) for a demo script and an HTTP Range server.
