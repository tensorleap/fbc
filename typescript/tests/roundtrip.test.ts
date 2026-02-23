import { describe, it, expect, afterEach } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  Writer,
  Reader,
  NoopCompressor,
  ZlibCompressor,
  PixelVideoMeta,
  PointTracksMeta,
  EmbeddingsMeta,
  dtype,
} from "../src/index.js";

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

describe("pixel_video roundtrip", () => {
  it("zlib", () => {
    const meta = new PixelVideoMeta(8, 4, 24, dtype("u1"), 5);
    const p = tmpFile();
    cleanup.push(p);

    const w = new Writer(p, meta, new ZlibCompressor(1));
    const frames: Uint8Array[] = [];
    for (let i = 0; i < 12; i++) {
      const f = syntheticFrame(meta.frameByteSize, i);
      frames.push(f);
      w.appendFrame(f);
    }
    w.finalize();

    const r = new Reader(p);
    expect(r.frameCount).toBe(12);
    expect(r.frameByteSize).toBe(32);
    expect(r.meta.type).toBe("pixel_video");

    for (let i = 0; i < 12; i++) {
      expectBytesEqual(r.readFrame(i), frames[i]);
    }
    r.close();
  });

  it("noop", () => {
    const meta = new PixelVideoMeta(4, 4, 30, dtype("u2"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const w = new Writer(p, meta, new NoopCompressor());
    const frames: Uint8Array[] = [];
    for (let i = 0; i < 6; i++) {
      const f = syntheticFrame(meta.frameByteSize, i);
      frames.push(f);
      w.appendFrame(f);
    }
    w.finalize();

    const r = new Reader(p);
    expect(r.frameCount).toBe(6);
    for (let i = 0; i < 6; i++) {
      expectBytesEqual(r.readFrame(i), frames[i]);
    }
    r.close();
  });

  it("single frame", () => {
    const meta = new PixelVideoMeta(2, 2, 1, dtype("u1"), 10);
    const p = tmpFile();
    cleanup.push(p);

    const frame = new Uint8Array([1, 2, 3, 4]);
    const w = new Writer(p, meta, new ZlibCompressor());
    w.appendFrame(frame);
    w.finalize();

    const r = new Reader(p);
    expect(r.frameCount).toBe(1);
    expectBytesEqual(r.readFrame(0), frame);
    r.close();
  });
});

describe("point_tracks roundtrip", () => {
  it("basic", () => {
    const meta = new PointTracksMeta(10, 3, 30, dtype("f4"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const w = new Writer(p, meta, new ZlibCompressor(3));
    const frames: Uint8Array[] = [];
    for (let i = 0; i < 8; i++) {
      const f = syntheticFrame(meta.frameByteSize, i);
      frames.push(f);
      w.appendFrame(f);
    }
    w.finalize();

    const r = new Reader(p);
    expect(r.meta.type).toBe("point_tracks");
    for (let i = 0; i < 8; i++) {
      expectBytesEqual(r.readFrame(i), frames[i]);
    }
    r.close();
  });
});

describe("embeddings roundtrip", () => {
  it("basic", () => {
    const meta = new EmbeddingsMeta(64, 0, dtype("f4"), 8);
    const p = tmpFile();
    cleanup.push(p);

    const w = new Writer(p, meta, new NoopCompressor());
    const frames: Uint8Array[] = [];
    for (let i = 0; i < 20; i++) {
      const f = syntheticFrame(meta.frameByteSize, i);
      frames.push(f);
      w.appendFrame(f);
    }
    w.finalize();

    const r = new Reader(p);
    expect(r.meta.type).toBe("embeddings");
    expect(r.frameCount).toBe(20);
    for (let i = 0; i < 20; i++) {
      expectBytesEqual(r.readFrame(i), frames[i]);
    }
    r.close();
  });
});

describe("user_meta", () => {
  it("preserved through roundtrip", () => {
    const meta = new PixelVideoMeta(4, 4, 30, dtype("u1"), 5, { source: "test", version: 42 });
    const p = tmpFile();
    cleanup.push(p);

    const w = new Writer(p, meta, new NoopCompressor());
    w.appendFrame(new Uint8Array(16));
    w.finalize();

    const r = new Reader(p);
    const m = r.meta as PixelVideoMeta;
    expect(m.userMeta).toEqual({ source: "test", version: 42 });
    r.close();
  });
});

describe("typed append / read", () => {
  it("pixel_video encode+decode", () => {
    const meta = new PixelVideoMeta(3, 2, 10, dtype("u1"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const pixels = [[10, 20, 30], [40, 50, 60]];
    const w = new Writer(p, meta, new NoopCompressor());
    w.append(pixels);
    w.append(pixels);
    w.finalize();

    const r = new Reader(p);
    expect(r.read(0)).toEqual(pixels);
    expect(r.read(1)).toEqual(pixels);
    r.close();
  });

  it("point_tracks encode+decode", () => {
    const meta = new PointTracksMeta(3, 2, 5, dtype("f4"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const points = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    const w = new Writer(p, meta, new NoopCompressor());
    w.append(points);
    w.finalize();

    const r = new Reader(p);
    const decoded = r.read(0) as number[][];
    for (let i = 0; i < 3; i++) {
      expect(decoded[i][0]).toBeCloseTo(points[i][0]);
      expect(decoded[i][1]).toBeCloseTo(points[i][1]);
    }
    r.close();
  });

  it("embeddings encode+decode", () => {
    const meta = new EmbeddingsMeta(4, 0, dtype("f4"), 4);
    const p = tmpFile();
    cleanup.push(p);

    const vec = [0.1, 0.2, 0.3, 0.4];
    const w = new Writer(p, meta, new NoopCompressor());
    w.append(vec);
    w.finalize();

    const r = new Reader(p);
    const decoded = r.read(0) as number[];
    for (let i = 0; i < 4; i++) {
      expect(decoded[i]).toBeCloseTo(vec[i], 5);
    }
    r.close();
  });
});

describe("readFrames", () => {
  it("contiguous range", () => {
    const meta = new PixelVideoMeta(2, 2, 10, dtype("u1"), 3);
    const p = tmpFile();
    cleanup.push(p);

    const w = new Writer(p, meta, new NoopCompressor());
    for (let i = 0; i < 9; i++) w.appendFrame(new Uint8Array(4).fill(i));
    w.finalize();

    const r = new Reader(p);
    const frames = r.readFrames(2, 5);
    expect(frames.length).toBe(5);
    for (let j = 0; j < 5; j++) {
      expectBytesEqual(frames[j], new Uint8Array(4).fill(2 + j));
    }
    r.close();
  });
});
