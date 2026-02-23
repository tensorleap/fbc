# FBC — Frame Binary Container

**FBC (`.fbc`) is an open binary file format** for storing sequences of fixed-size frames with independent chunk compression. It is purpose-built for frame-based vector data — segmentation masks, depth maps, embeddings, point tracks, bounding boxes, or any custom schema you define.

Reference implementations are provided in Python and TypeScript. The on-disk format is identical across languages: a file written by one can be read by the other.

| Language | Package | Install |
|---|---|---|
| Python | `fbc` | `pip install fbc` |
| TypeScript / JS | `@tensorleap/fbc` | `npm install @tensorleap/fbc` |

## Design goals

| Goal | How the format achieves it |
|---|---|
| **Random access** | An index table at the end of the file maps every chunk's byte offset. Jump to any frame without scanning from the start. |
| **HTTP Range friendly** | Footer (32 B) + index + metadata all live at the tail. A remote client needs 2–3 small Range requests to discover the file structure before fetching frame data. |
| **Streaming writes** | Write frames sequentially; the header is patched and the index/metadata are appended on finalize. No need to know the total frame count up front. |
| **Chunk compression** | Frames are grouped into independently compressed chunks. Seek to any frame without decompressing the entire file. Codec is pluggable (zlib, zstd, lz4, snappy, brotli, or none). |
| **Flexible metadata** | A versioned JSON metadata section at the end of the file describes the schema type, dimensions, dtype, and arbitrary user-defined fields. |
| **Custom extensibility** | Metadata is an interface — implement `encode_frame` / `decode_frame` and register your type to get full typed read/write support. |
| **Browser + Node** | The TypeScript package uses `Uint8Array` and `fflate` — works in both Node.js and browsers. |

## File layout (`.fbc`)

```
┌──────────────────────────┐
│  Header       (64 bytes) │  magic "FBCF", format version, compressor ID,
│                          │  frame count, chunk count, chunk_frames, frame_byte_size
├──────────────────────────┤
│  Chunk 0      (variable) │  compressed frame data
│  Chunk 1      (variable) │
│  …                       │
│  Chunk N      (variable) │
├──────────────────────────┤
│  Metadata     (variable) │  UTF-8 JSON blob: type, version, dtype, dimensions, user_meta
├──────────────────────────┤
│  Index table  (variable) │  32 bytes per chunk: start_frame, frame_count, byte_offset, sizes
├──────────────────────────┤
│  Footer       (32 bytes) │  magic "FBCI", metadata offset/size, index offset/size
└──────────────────────────┘
```

**Magic bytes** — the first 4 bytes of the file are always `FBCF` (ASCII). The last 32 bytes start with `FBCI`. These make FBC files trivially identifiable by any hex viewer or `file`-type utility.

## Built-in metadata types

Each metadata type knows how to serialise itself to/from JSON **and** how to encode/decode a single frame between structured data and raw bytes.

| Class | Key fields | Frame shape | Use case |
|---|---|---|---|
| `PixelVideoMeta` | width, height | 2-D pixel grid | Segmentation masks, labels |
| `DepthMapMeta` | width, height | 2-D grid | Depth or disparity maps |
| `OpticalFlowMeta` | width, height | 2-D grid of (u, v) pairs | Dense optical flow |
| `PointTracksMeta` | num_points, point_dim | list of N-D points | 2-D / 3-D point tracking |
| `EmbeddingsMeta` | embedding_dim | flat vector | Per-frame feature vectors |
| `BoundingBoxesMeta` | max_objects, box_dim | list of boxes | Fixed-capacity bbox arrays |
| `ScalarSignalsMeta` | num_channels | flat values | Time-series sensor data |

Unknown or user-defined types fall back to `GenericMeta`, which stores any extra JSON keys and passes frame bytes through unchanged.

### Registering a custom metadata type

Implement the `Metadata` interface (Python base class / TypeScript interface) and register it:

```python
from fbc import Metadata, register_metadata, PrimitiveDType

@register_metadata("heatmap")
class HeatmapMeta(Metadata):
    """Example: per-frame heatmap with a single channel."""
    def __init__(self, width, height, fps, dtype, chunk_frames):
        self._w, self._h = width, height
        self._fps, self._dtype, self._cf = fps, dtype, chunk_frames

    @property
    def type(self): return "heatmap"
    @property
    def version(self): return 1
    @property
    def frame_byte_size(self): return self._w * self._h * self._dtype.itemsize
    @property
    def chunk_frames(self): return self._cf
    @property
    def fps(self): return self._fps

    def to_dict(self):
        return {"type": "heatmap", "version": 1, "dtype": self._dtype.code,
                "chunk_frames": self._cf, "fps": self._fps,
                "width": self._w, "height": self._h}

    @classmethod
    def from_dict(cls, d):
        return cls(d["width"], d["height"], d.get("fps", 0),
                   PrimitiveDType(d["dtype"]), d["chunk_frames"])

    def encode_frame(self, grid):
        import struct
        flat = [v for row in grid for v in row]
        return struct.pack(f"<{len(flat)}{self._dtype.struct_char}", *flat)

    def decode_frame(self, raw):
        import struct
        n = self._w * self._h
        flat = list(struct.unpack(f"<{n}{self._dtype.struct_char}", raw))
        return [flat[i*self._w:(i+1)*self._w] for i in range(self._h)]
```

Once registered, `metadata_from_dict` (and therefore `Reader`) will automatically instantiate `HeatmapMeta` when it encounters `"type": "heatmap"` in a file.

## Quick start

The reader and writer are **generic** — they handle fixed-size byte frames
grouped into compressed chunks and know nothing about metadata semantics.
Metadata is a separate layer that knows how to encode/decode the bytes.

### Python

```bash
pip install fbc
```

```python
from fbc import (
    Writer, Reader, ZlibCompressor, PrimitiveDType,
    PixelVideoMeta, metadata_to_json_bytes, metadata_from_json_bytes,
)

meta = PixelVideoMeta(
    width=1920, height=1080, _fps=30.0,
    dtype=PrimitiveDType("u1"), _chunk_frames=60,
)
meta_bytes = metadata_to_json_bytes(meta)

# Write
with open("masks.fbc", "wb+") as f:
    with Writer(f, meta.frame_byte_size, meta.chunk_frames,
                ZlibCompressor(), metadata=meta_bytes) as w:
        for frame_bytes in raw_frames:
            w.append_frame(frame_bytes)
        # or encode structured data via metadata:
        w.append_frame(meta.encode_frame(pixel_grid))

# Read
with open("masks.fbc", "rb") as f:
    r = Reader(f)
    meta = metadata_from_json_bytes(r.metadata_bytes)
    raw  = r.read_frame(42)              # bytes
    grid = meta.decode_frame(raw)        # list[list[int]]
```

### TypeScript / JavaScript

```bash
npm install @tensorleap/fbc
```

```typescript
import {
  Writer, Reader, ZlibCompressor,
  PixelVideoMeta, metaToJsonBytes, metaFromJsonBytes, dtype,
} from "@tensorleap/fbc";

const meta = new PixelVideoMeta(1920, 1080, 30, dtype("u1"), 60);
const metaBytes = metaToJsonBytes(meta);

// Write (Node.js)
const w = new Writer("masks.fbc", meta.frameByteSize, meta.chunkFrames,
                     new ZlibCompressor(), metaBytes);
for (const frame of frames) w.appendFrame(frame);
// or encode via metadata:  w.appendFrame(meta.encodeFrame(pixelGrid));
w.finalize();

// Read (local, Node.js)
const r = new Reader("masks.fbc");
const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
const raw  = r.readFrame(42);                    // Uint8Array
const grid = restored.decodeFrame(raw);           // number[][]
r.close();

// Read (remote — works in both Node.js and browsers)
import { HttpReader, metaFromJsonBytes } from "@tensorleap/fbc";
const remote = await HttpReader.open("https://cdn.example.com/masks.fbc");
const remoteMeta = metaFromJsonBytes(remote.metadataBytes);
const remoteFrame = await remote.readFrame(42);
```

#### Browser usage

```typescript
import { HttpReader, metaFromJsonBytes, ZlibCompressor } from "@tensorleap/fbc/browser";
```

The `/browser` entry point exports everything except the file-based `Writer` and `Reader` (which require `node:fs`). Bundlers that support the `"browser"` condition in `package.json` resolve the main import automatically.

## Compression codecs

| ID | Codec | Python | TypeScript | Notes |
|----|-------|--------|------------|-------|
| 0  | none   | built-in | built-in | Passthrough, no overhead |
| 1  | zlib   | built-in | built-in (fflate) | Good default, available everywhere |
| 2  | zstd   | `zstandard` | — | Best ratio/speed trade-off |
| 3  | lz4    | `lz4` | — | Extremely fast decompression |
| 4  | snappy | `python-snappy` | — | Speed-first, low-latency streaming |
| 5  | brotli | `brotli` | — | Excellent ratio, great for HTTP delivery |

The codec ID is stored in the file header so the reader knows which decompressor to use.

## Serve over HTTP

The `examples/python` directory includes a small HTTP server with `Accept-Ranges: bytes` support:

```bash
cd examples/python
python serve.py ./data --port 8080
```

This lets `HttpReader` or any HTTP client fetch frames from remote `.fbc` files with minimal bandwidth.

## Repo structure

```
python/          Python package (fbc)
typescript/      TypeScript/JS package (@tensorleap/fbc)
examples/
  python/
    demo.py          Write & read various schema types
    serve.py         HTTP Range-request server
    test_http.py     Tests for the Range server
  typescript/
    demo.ts          Write & read various schema types
```

## License

MIT
