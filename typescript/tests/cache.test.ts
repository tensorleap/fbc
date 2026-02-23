import { describe, it, expect, afterEach } from "vitest";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  Writer,
  Reader,
  FileSource,
  NoopCompressor,
  PixelVideoMeta,
  metaFromJsonBytes,
  dtype,
} from "../src/index.js";
import type { DataSource } from "../src/index.js";

function tmpFile(): string {
  return path.join(os.tmpdir(), `fbc-cache-${Date.now()}-${Math.random().toString(36).slice(2)}.fbc`);
}

const cleanup: string[] = [];
afterEach(() => {
  for (const f of cleanup) {
    try { fs.unlinkSync(f); } catch { /* ignore */ }
  }
  cleanup.length = 0;
});

function writeTestFile(numFrames = 9, chunkFrames = 3): string {
  const meta = new PixelVideoMeta(2, 2, 1, 10, dtype("u1"), chunkFrames);
  const p = tmpFile();
  cleanup.push(p);
  const fw = meta.writer(new Writer(p, new NoopCompressor()));
  const frames: Uint8Array[] = [];
  for (let i = 0; i < numFrames; i++) frames.push(new Uint8Array(meta.frameByteSize).fill(i));
  fw.writeMany(frames);
  fw.finalize();
  return p;
}

class CountingSource implements DataSource {
  readAtCalls: Array<[number, number]> = [];
  constructor(private inner: DataSource) {}

  async readAt(offset: number, size: number): Promise<Uint8Array> {
    this.readAtCalls.push([offset, size]);
    return this.inner.readAt(offset, size);
  }

  async fileSize(): Promise<number> {
    return this.inner.fileSize();
  }
}

function expectBytesEqual(actual: Uint8Array, expected: Uint8Array): void {
  expect(Buffer.from(actual)).toEqual(Buffer.from(expected));
}

describe("Reader chunk cache", () => {
  it("avoids repeated reads on cache hit", async () => {
    const p = writeTestFile();
    const fileSrc = new FileSource(p);
    const src = new CountingSource(fileSrc);
    const r = await Reader.open(src, { maxCachedChunks: 4 });

    const callsBefore = src.readAtCalls.length;
    const d0a = await r.readChunk(0);
    expect(src.readAtCalls.length).toBe(callsBefore + 1);

    const d0b = await r.readChunk(0);
    expect(src.readAtCalls.length).toBe(callsBefore + 1); // no new I/O
    expectBytesEqual(d0a, d0b);
    fileSrc.close();
  });

  it("cache disabled by default", async () => {
    const p = writeTestFile();
    const fileSrc = new FileSource(p);
    const src = new CountingSource(fileSrc);
    const r = await Reader.open(src);

    const callsBefore = src.readAtCalls.length;
    await r.readChunk(0);
    await r.readChunk(0);
    expect(src.readAtCalls.length).toBe(callsBefore + 2);
    fileSrc.close();
  });

  it("LRU eviction", async () => {
    const p = writeTestFile(12, 3);
    const fileSrc = new FileSource(p);
    const src = new CountingSource(fileSrc);
    const r = await Reader.open(src, { maxCachedChunks: 2 });

    await r.readChunk(0);
    await r.readChunk(1);
    const callsAfterTwo = src.readAtCalls.length;

    // chunk 0 cached
    await r.readChunk(0);
    expect(src.readAtCalls.length).toBe(callsAfterTwo);

    // chunk 2 evicts chunk 1 (LRU)
    await r.readChunk(2);
    const callsAfterEvict = src.readAtCalls.length;
    expect(callsAfterEvict).toBe(callsAfterTwo + 1);

    // chunk 0 still cached
    await r.readChunk(0);
    expect(src.readAtCalls.length).toBe(callsAfterEvict);

    // chunk 1 was evicted — needs I/O
    await r.readChunk(1);
    expect(src.readAtCalls.length).toBe(callsAfterEvict + 1);
    fileSrc.close();
  });

  it("clearCache forces re-read", async () => {
    const p = writeTestFile();
    const fileSrc = new FileSource(p);
    const src = new CountingSource(fileSrc);
    const r = await Reader.open(src, { maxCachedChunks: 4 });

    await r.readChunk(0);
    const callsAfterFirst = src.readAtCalls.length;

    r.clearCache();

    await r.readChunk(0);
    expect(src.readAtCalls.length).toBe(callsAfterFirst + 1);
    fileSrc.close();
  });

  it("cached reader returns correct data", async () => {
    const p = writeTestFile(9, 3);
    const fileSrc = new FileSource(p);
    const src = new CountingSource(fileSrc);
    const r = await Reader.open(src, { maxCachedChunks: 8 });
    const meta = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;

    for (let fi = 0; fi < 9; fi++) {
      const frame = await meta.readFrame(r, fi);
      expectBytesEqual(frame, new Uint8Array(meta.frameByteSize).fill(fi));
    }
    fileSrc.close();
  });
});
