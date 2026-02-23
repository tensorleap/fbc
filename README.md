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
| **HTTP Range friendly** | Footer (32 B) + index + metadata all live at the tail. A remote client needs just 2 small Range requests (footer, then metadata+index) to discover the file structure before fetching frame data. |
| **Streaming writes** | Write frames sequentially; everything is append-only. The header is just magic + version, and the footer/index/metadata are appended on finalize. No seek-back patching needed. |
| **Chunk compression** | Frames are grouped into independently compressed chunks. Seek to any frame without decompressing the entire file. Codec is pluggable (zlib, zstd, lz4, snappy, brotli, or none). |
| **Flexible metadata** | A versioned JSON metadata section at the end of the file describes the schema type, dimensions, dtype, and arbitrary user-defined fields. |
| **Custom extensibility** | Metadata is an interface — implement `encode_frame` / `decode_frame` and register your type to get full typed read/write support. |
| **Browser + Node** | The TypeScript package uses `Uint8Array` and `fflate` — works in both Node.js and browsers. |

## File layout (`.fbc`)

```
┌──────────────────────────┐
│  Header        (8 bytes) │  magic "FBCF", format version (v3)
├──────────────────────────┤
│  Chunk 0      (variable) │  compressed frame data
│  Chunk 1      (variable) │
│  …                       │
│  Chunk N      (variable) │
├──────────────────────────┤
│  Metadata     (variable) │  UTF-8 JSON blob: type, version, dtype, dimensions, user_meta
├──────────────────────────┤
│  Index table  (variable) │  24 bytes per chunk: byte_offset, compressed_size, uncompressed_size
├──────────────────────────┤
│  Footer       (32 bytes) │  magic "FBCI", compressor_id, metadata offset/size, index offset/size
└──────────────────────────┘
```

**Magic bytes** — the first 4 bytes of the file are always `FBCF` (ASCII). The last 32 bytes start with `FBCI`. These make FBC files trivially identifiable by any hex viewer or `file`-type utility.

The header is intentionally minimal (magic + version). Everything needed to read the file — compressor ID, metadata, and the chunk index — lives at the tail. This means a reader only needs to:

1. Know the file size
2. Read the footer (last 32 bytes) → get compressor ID, metadata/index offsets
3. Read metadata + index in one shot (they're contiguous)

The chunk count is derived from `index_size / 24`. All frame-level details (frame byte size, chunk frames, fps, dimensions) live in the metadata JSON, keeping the binary container decoupled from schema semantics.

## Architecture

```
Metadata (base)              — type, version, serialisation
  └─ FrameMetadata           — frame_byte_size, chunk_frames, fps, encode/decode
       └─ PixelVideoMeta     — width, height, channels
       └─ EmbeddingsMeta     — embedding_dim
       └─ ...

Writer                       — chunk-level: compresses and writes opaque byte blobs
Reader                       — chunk-level: reads and decompresses chunks

FrameWriter                  — wraps Writer + FrameMetadata, buffers frames into chunks
FrameReader                  — wraps Reader + FrameMetadata, frame-level random access
```

The **Writer** and **Reader** only know about chunks — opaque compressed byte blobs. They never touch frames or metadata semantics. The **FrameWriter** and **FrameReader** bridge the metadata layer and the container layer, handling frame-to-chunk assembly and frame extraction.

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

Implement the `FrameMetadata` base class and register it:

```python
from fbc import FrameMetadata, register_metadata, PrimitiveDType

@register_metadata("heatmap")
class HeatmapMeta(FrameMetadata):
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

### Python

```bash
pip install fbc
```

```python
from fbc import (
    Writer, Reader, ZlibCompressor, PrimitiveDType,
    PixelVideoMeta, metadata_from_json_bytes,
)

meta = PixelVideoMeta(
    width=1920, height=1080, _fps=30.0,
    dtype=PrimitiveDType("u1"), _chunk_frames=60,
)

# Write — FrameWriter buffers frames into chunks and handles finalize
with open("masks.fbc", "wb+") as f:
    with meta.writer(Writer(f, ZlibCompressor())) as fw:
        for frame_bytes in raw_frames:
            fw.write(frame_bytes)
        # or encode structured data:
        fw.write(meta.encode_frame(pixel_grid))

# Read — FrameReader provides frame-level random access
with open("masks.fbc", "rb") as f:
    reader = Reader(f)
    m = metadata_from_json_bytes(reader.metadata_bytes)
    fr = m.reader(reader)

    print(fr.frame_count)             # total frames
    raw  = fr.read(42)                # raw bytes
    grid = fr.decode(42)              # decoded (e.g. list[list[int]])

    for raw_frame in fr:              # iterate all frames
        ...
    for decoded in fr.decode_range(): # iterate all decoded
        ...
```

### TypeScript / JavaScript

```bash
npm install @tensorleap/fbc
```

```typescript
import {
  Writer, Reader, FileSource, ZlibCompressor,
  PixelVideoMeta, metaFromJsonBytes, dtype,
} from "@tensorleap/fbc";

const meta = new PixelVideoMeta(1920, 1080, 1, 30, dtype("u1"), 60);

// Write
const fw = meta.writer(new Writer("masks.fbc", new ZlibCompressor()));
for (const frame of frames) fw.write(frame);
fw.finalize();

// Read (local file, Node.js)
const src = new FileSource("masks.fbc");
const r = await Reader.open(src);
const m = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
const fr = m.reader(r);

console.log(fr.frameCount);                  // total frames
const raw  = await fr.read(42);              // Uint8Array
const grid = await fr.decode(42);            // number[][]

for await (const rawFrame of fr) { ... }     // async iterate
src.close();

// Read (remote — works in both Node.js and browsers)
import { Reader, HttpSource, metaFromJsonBytes } from "@tensorleap/fbc";
const remote = await Reader.open(new HttpSource("https://cdn.example.com/masks.fbc"));
const remoteMeta = metaFromJsonBytes(remote.metadataBytes) as PixelVideoMeta;
const remoteFr = remoteMeta.reader(remote);
const remoteFrame = await remoteFr.read(42);
```

#### Browser usage

```typescript
import { Reader, HttpSource, metaFromJsonBytes } from "@tensorleap/fbc/browser";
```

The `/browser` entry point exports everything except the file-based `Writer` and `FileSource` (which require `node:fs`). Bundlers that support the `"browser"` condition in `package.json` resolve the main import automatically.

## Compression codecs

| ID | Codec | Python | TypeScript | Notes |
|----|-------|--------|------------|-------|
| 0  | none   | built-in | built-in | Passthrough, no overhead |
| 1  | zlib   | built-in | built-in (fflate) | Good default, available everywhere |
| 2  | zstd   | `zstandard` | — | Best ratio/speed trade-off |
| 3  | lz4    | `lz4` | — | Extremely fast decompression |
| 4  | snappy | `python-snappy` | — | Speed-first, low-latency streaming |
| 5  | brotli | `brotli` | — | Excellent ratio, great for HTTP delivery |

The codec ID is stored in the footer so the reader knows which decompressor to use.

## Serve over HTTP

The `examples/python` directory includes a small HTTP server with `Accept-Ranges: bytes` support:

```bash
cd examples/python
python serve.py ./data --port 8080
```

This lets `HttpSource` or any HTTP client fetch frames from remote `.fbc` files with minimal bandwidth. You can also supply a custom `HttpFetcher` implementation to plug in your own HTTP client.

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
