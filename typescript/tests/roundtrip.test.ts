import { describe, it, expect, afterEach } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  Writer,
  Reader,
  FileSource,
  NoopCompressor,
  ZlibCompressor,
  PixelVideoMeta,
  PointTracksMeta,
  EmbeddingsMeta,
  metaFromJsonBytes,
  dtype,
} from "../src/index.js";
import type { FrameMetadata, ChunkCompressor } from "../src/index.js";

function tmpFile(): string {
  return path.join(os.tmpdir(), `vf-test-${Date.now()}-${Math.random().toString(36).slice(2)}.fbc`);
}

const cleanup: string[] = [];
afterEach(() => {
  for (const f of cleanup) {
    try { fs.unlinkSync(f); } catch { /* ignore */ }
  }
  cleanup.length = 0;
});

function syntheticFrame(size: number, idx: number): Uint8Array {
  const buf = new Uint8Array(size);
  for (let i = 0; i < size; i++) buf[i] = (idx + i) & 0xff;
  return buf;
}

function expectBytesEqual(actual: Uint8Array, expected: Uint8Array): void {
  expect(Buffer.from(actual)).toEqual(Buffer.from(expected));
}

function writeFile(p: string, meta: FrameMetadata, compressor: ChunkCompressor, frames: Uint8Array[]): void {
  const fw = meta.writer(new Writer(p, compressor));
  fw.writeMany(frames);
  fw.finalize();
}

describe("pixel_video roundtrip", () => {
  it("zlib", async () => {
    const meta = new PixelVideoMeta(8, 4, 1, 24, dtype("u1"), 5);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 12; i++) frames.push(syntheticFrame(meta.frameByteSize, i));
    writeFile(p, meta, new ZlibCompressor(1), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    expect(restored.type).toBe("pixel_video");

    for (let i = 0; i < 12; i++) {
      expectBytesEqual(await restored.readFrame(r, i), frames[i]);
    }
    src.close();
  });

  it("noop", async () => {
    const meta = new PixelVideoMeta(4, 4, 1, 30, dtype("u2"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 6; i++) frames.push(syntheticFrame(meta.frameByteSize, i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    for (let i = 0; i < 6; i++) {
      expectBytesEqual(await restored.readFrame(r, i), frames[i]);
    }
    src.close();
  });

  it("single frame", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 1, dtype("u1"), 10);
    const p = tmpFile();
    cleanup.push(p);

    const frame = new Uint8Array([1, 2, 3, 4]);
    writeFile(p, meta, new ZlibCompressor(), [frame]);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    expectBytesEqual(await restored.readFrame(r, 0), frame);
    src.close();
  });
});

describe("point_tracks roundtrip", () => {
  it("basic", async () => {
    const meta = new PointTracksMeta(10, 3, 30, dtype("f4"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 8; i++) frames.push(syntheticFrame(meta.frameByteSize, i));
    writeFile(p, meta, new ZlibCompressor(3), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes);
    expect(restored.type).toBe("point_tracks");
    for (let i = 0; i < 8; i++) {
      expectBytesEqual(await restored.readFrame(r, i), frames[i]);
    }
    src.close();
  });
});

describe("embeddings roundtrip", () => {
  it("basic", async () => {
    const meta = new EmbeddingsMeta(64, 0, dtype("f4"), 8);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 20; i++) frames.push(syntheticFrame(meta.frameByteSize, i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes);
    expect(restored.type).toBe("embeddings");
    for (let i = 0; i < 20; i++) {
      expectBytesEqual(await restored.readFrame(r, i), frames[i]);
    }
    src.close();
  });
});

describe("user_meta", () => {
  it("preserved through roundtrip", async () => {
    const meta = new PixelVideoMeta(4, 4, 1, 30, dtype("u1"), 5, { source: "test", version: 42 });
    const p = tmpFile();
    cleanup.push(p);

    writeFile(p, meta, new NoopCompressor(), [new Uint8Array(16)]);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    expect(restored.userMeta).toEqual({ source: "test", version: 42 });
    src.close();
  });
});

describe("typed encode/decode layered on generic reader/writer", () => {
  it("pixel_video", async () => {
    const meta = new PixelVideoMeta(3, 2, 1, 10, dtype("u1"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const pixels = [[10, 20, 30], [40, 50, 60]];
    writeFile(p, meta, new NoopCompressor(),
              [meta.encodeFrame(pixels), meta.encodeFrame(pixels)]);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    expect(restored.decodeFrame(await restored.readFrame(r, 0))).toEqual(pixels);
    expect(restored.decodeFrame(await restored.readFrame(r, 1))).toEqual(pixels);
    src.close();
  });

  it("point_tracks", async () => {
    const meta = new PointTracksMeta(3, 2, 5, dtype("f4"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const points = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    writeFile(p, meta, new NoopCompressor(), [meta.encodeFrame(points)]);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PointTracksMeta;
    const decoded = restored.decodeFrame(await restored.readFrame(r, 0)) as number[][];
    for (let i = 0; i < 3; i++) {
      expect(decoded[i][0]).toBeCloseTo(points[i][0]);
      expect(decoded[i][1]).toBeCloseTo(points[i][1]);
    }
    src.close();
  });

  it("embeddings", async () => {
    const meta = new EmbeddingsMeta(4, 0, dtype("f4"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const vec = [0.1, 0.2, 0.3, 0.4];
    writeFile(p, meta, new NoopCompressor(), [meta.encodeFrame(vec)]);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as EmbeddingsMeta;
    const decoded = restored.decodeFrame(await restored.readFrame(r, 0)) as number[];
    for (let i = 0; i < 4; i++) {
      expect(decoded[i]).toBeCloseTo(vec[i], 5);
    }
    src.close();
  });
});

describe("FrameReader with partial last chunk", () => {
  it("read all frames", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 7; i++) frames.push(new Uint8Array(meta.frameByteSize).fill(i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    const fr = restored.reader(r);

    expect(fr.frameCount).toBe(7);
    expect(fr.fps).toBe(10);
    expect(r.chunkCount).toBe(2);

    for (let i = 0; i < 7; i++) {
      expectBytesEqual(await fr.read(i), frames[i]);
    }
    src.close();
  });

  it("decode last partial frame", async () => {
    const meta = new PixelVideoMeta(3, 2, 1, 5, dtype("u1"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const pixels = [[10, 20, 30], [40, 50, 60]];
    const encoded: Uint8Array[] = [];
    for (let i = 0; i < 5; i++) encoded.push(meta.encodeFrame(pixels));
    writeFile(p, meta, new ZlibCompressor(1), encoded);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    const fr = restored.reader(r);

    expect(fr.frameCount).toBe(5);
    expect(r.chunkCount).toBe(2);

    expect(await fr.decode(4)).toEqual(pixels);
    src.close();
  });

  it("async iterate all frames", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 10; i++) frames.push(new Uint8Array(meta.frameByteSize).fill(i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    const fr = restored.reader(r);

    expect(fr.frameCount).toBe(10);
    expect(r.chunkCount).toBe(4);

    const collected: Uint8Array[] = [];
    for await (const raw of fr) {
      collected.push(raw);
    }
    expect(collected.length).toBe(10);
    for (let i = 0; i < 10; i++) {
      expectBytesEqual(collected[i], frames[i]);
    }
    src.close();
  });

  it("range across chunk boundary", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 7; i++) frames.push(new Uint8Array(meta.frameByteSize).fill(i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    const fr = restored.reader(r);

    const sub: Uint8Array[] = [];
    for await (const raw of fr.range(2, 6)) {
      sub.push(raw);
    }
    expect(sub.length).toBe(4);
    for (let j = 0; j < 4; j++) {
      expectBytesEqual(sub[j], frames[2 + j]);
    }
    src.close();
  });

  it("decode range on partial chunk", async () => {
    const meta = new EmbeddingsMeta(4, 0, dtype("f4"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const vecs = [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7]];
    const encoded: Uint8Array[] = vecs.map(v => meta.encodeFrame(v));
    writeFile(p, meta, new NoopCompressor(), encoded);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as EmbeddingsMeta;
    const fr = restored.reader(r);

    expect(fr.frameCount).toBe(5);
    const decoded: unknown[] = [];
    for await (const d of fr.decodeRange(3, 5)) {
      decoded.push(d);
    }
    expect(decoded.length).toBe(2);
    for (let i = 0; i < 2; i++) {
      const dec = decoded[i] as number[];
      for (let j = 0; j < 4; j++) {
        expect(dec[j]).toBeCloseTo(vecs[3 + i][j]);
      }
    }
    src.close();
  });

  it("negative index", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 7; i++) frames.push(new Uint8Array(meta.frameByteSize).fill(i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    const fr = restored.reader(r);

    expectBytesEqual(await fr.read(-1), frames[6]);
    expectBytesEqual(await fr.read(-7), frames[0]);
    src.close();
  });

  it("out of range throws", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 7; i++) frames.push(new Uint8Array(meta.frameByteSize).fill(i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    const fr = restored.reader(r);

    await expect(fr.read(7)).rejects.toThrow(RangeError);
    await expect(fr.read(-8)).rejects.toThrow(RangeError);
    src.close();
  });
});

describe("chunk reading", () => {
  it("read chunks and extract frames via metadata", async () => {
    const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const frames: Uint8Array[] = [];
    for (let i = 0; i < 9; i++) frames.push(new Uint8Array(4).fill(i));
    writeFile(p, meta, new NoopCompressor(), frames);

    const src = new FileSource(p);
    const r = await Reader.open(src);
    const restored = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;

    const extracted: Uint8Array[] = [];
    for (let fi = 2; fi < 7; fi++) {
      extracted.push(await restored.readFrame(r, fi));
    }

    expect(extracted.length).toBe(5);
    for (let j = 0; j < 5; j++) {
      expectBytesEqual(extracted[j], new Uint8Array(4).fill(2 + j));
    }
    src.close();
  });
});
