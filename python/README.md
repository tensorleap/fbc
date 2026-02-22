# vectorfile

Python implementation of the **FBC (Frame Binary Container)** format — a chunked, compressed container for frame-based vector data.

## Install

```bash
pip install vectorfile
```

Optional compression backends:

```bash
pip install vectorfile[zstd]     # zstandard
pip install vectorfile[lz4]      # lz4
pip install vectorfile[all]      # all optional codecs
```

## Quick start

```python
from vectorfile import Writer, Reader, ZlibCompressor, PrimitiveDType, mask_video_meta

meta = mask_video_meta(
    width=320, height=180, fps=30.0,
    dtype=PrimitiveDType("u1"), chunk_frames=60,
)

# Write
with open("masks.fbc", "wb+") as f:
    with Writer(f, meta, ZlibCompressor()) as w:
        for frame_bytes in your_frames:
            w.append_frame(frame_bytes)

# Read
with open("masks.fbc", "rb") as f:
    reader = Reader(f)
    print(reader.meta.schema_type)  # "mask_video"
    print(reader.meta.fields)       # {"width": 320, "height": 180}
    frame = reader.read_frame(42)
```

## Schema types

| Factory | Fields | Use case |
|---------|--------|----------|
| `mask_video_meta` | width, height | Segmentation masks |
| `depth_map_meta` | width, height | Depth / disparity maps |
| `optical_flow_meta` | width, height, components | Dense flow (u,v) |
| `point_tracks_meta` | num_points, point_dim | 2D/3D point tracking |
| `embeddings_meta` | embedding_dim | Per-frame feature vectors |
| `bounding_boxes_meta` | max_objects, box_dim | Fixed-capacity bbox arrays |
| `scalar_signals_meta` | num_channels | Time-series scalars |

Or create your own with `VectorMeta(...)` directly.

See [`examples/`](../examples/) for a demo script and an HTTP Range server.
