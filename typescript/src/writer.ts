import * as fs from "node:fs";
import {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  HEADER_SIZE,
  FORMAT_VERSION,
  INDEX_ENTRY_SIZE,
  concatBytes,
} from "./constants.js";
import type { ChunkCompressor } from "./codec.js";
import { metaToJsonBytes } from "./meta.js";
import type { Metadata, ChunkIndexEntry } from "./meta.js";

/**
 * Stream-writes an FBC (Frame Binary Container) file.
 *
 * **Node.js only** — uses `node:fs` for file I/O. For browser-compatible
 * code, use {@link HttpReader} from `@tensorleap/fbc/browser`.
 *
 * ```ts
 * const w = new Writer("out.fbc", meta, compressor);
 * w.append(structuredData);       // typed
 * w.appendFrame(rawUint8Array);   // raw bytes
 * w.finalize();
 * ```
 */
export class Writer {
  private fd: number;
  readonly meta: Metadata;
  private compressor: ChunkCompressor;
  private frameByteSize: number;

  private buf: Uint8Array[] = [];
  private bufBytes = 0;
  private bufFrameCount = 0;
  private nextFrameIndex = 0;
  private pos: number;

  private chunks: ChunkIndexEntry[] = [];

  constructor(path: string, meta: Metadata, compressor: ChunkCompressor) {
    if (meta.frameByteSize <= 0) throw new Error("frameByteSize must be > 0");
    if (meta.chunkFrames <= 0) throw new Error("chunkFrames must be > 0");

    this.fd = fs.openSync(path, "w+");
    this.meta = meta;
    this.compressor = compressor;
    this.frameByteSize = meta.frameByteSize;
    this.pos = 0;

    this.writeHeaderPlaceholder();
  }

  get currentFrameCount(): number {
    return this.nextFrameIndex;
  }

  get currentChunkCount(): number {
    return this.chunks.length;
  }

  /** Encode structured data via `meta.encodeFrame` and append. */
  append(data: unknown): number {
    return this.appendFrame(this.meta.encodeFrame(data));
  }

  appendFrame(frameBytes: Uint8Array): number {
    if (frameBytes.length !== this.frameByteSize) {
      throw new Error(
        `frame wrong size: expected ${this.frameByteSize}, got ${frameBytes.length}`,
      );
    }

    const idx = this.nextFrameIndex++;
    this.buf.push(frameBytes);
    this.bufBytes += frameBytes.length;
    this.bufFrameCount++;

    if (this.bufFrameCount >= this.meta.chunkFrames) {
      this.flushChunkInternal();
    }
    return idx;
  }

  flushChunk(): ChunkIndexEntry | null {
    if (this.bufFrameCount === 0) return null;
    return this.flushChunkInternal();
  }

  finalize(): ChunkIndexEntry[] {
    if (this.bufFrameCount > 0) this.flushChunkInternal();

    // metadata section
    const metaBytes = metaToJsonBytes(this.meta);
    const metadataOffset = this.pos;
    this.writeAt(this.pos, metaBytes);
    const metadataSize = metaBytes.length;

    // index section
    const indexOffset = this.pos;
    const indexBytes = this.buildIndexBytes();
    this.writeAt(this.pos, indexBytes);
    const indexSize = indexBytes.length;

    // footer (32 bytes)
    const footer = new Uint8Array(32);
    const fv = new DataView(footer.buffer);
    footer.set(FOOTER_MAGIC, 0);
    fv.setBigUint64(4, BigInt(metadataOffset), true);
    fv.setUint32(12, metadataSize, true);
    fv.setBigUint64(16, BigInt(indexOffset), true);
    fv.setUint32(24, indexSize, true);
    fv.setUint32(28, 0, true);
    this.writeAt(this.pos, footer);

    // patch header
    this.patchHeader();

    fs.fsyncSync(this.fd);
    fs.closeSync(this.fd);
    return [...this.chunks];
  }

  // -- internals ----------------------------------------------------------

  private writeAt(offset: number, data: Uint8Array): void {
    fs.writeSync(this.fd, data, 0, data.length, offset);
    this.pos = offset + data.length;
  }

  private writeHeaderPlaceholder(): void {
    const header = new Uint8Array(HEADER_SIZE);
    const hv = new DataView(header.buffer);
    header.set(HEADER_MAGIC, 0);
    hv.setUint32(4, FORMAT_VERSION, true);
    hv.setUint32(8, this.compressor.compressorId(), true);
    hv.setUint32(12, 0, true); // frame_count — patched
    hv.setUint32(16, 0, true); // chunk_count — patched
    hv.setUint32(20, this.meta.chunkFrames, true);
    hv.setUint32(24, this.meta.frameByteSize, true);
    this.writeAt(0, header);
  }

  private patchHeader(): void {
    const patch = new Uint8Array(12);
    const pv = new DataView(patch.buffer);
    pv.setUint32(0, this.compressor.compressorId(), true);
    pv.setUint32(4, this.nextFrameIndex, true);
    pv.setUint32(8, this.chunks.length, true);
    fs.writeSync(this.fd, patch, 0, 12, 8);
  }

  private flushChunkInternal(): ChunkIndexEntry {
    const startFrame = this.nextFrameIndex - this.bufFrameCount;
    const frameCount = this.bufFrameCount;

    const uncompressed = concatBytes(this.buf, this.bufBytes);
    const compressed = this.compressor.compress(uncompressed);

    const byteOffset = this.pos;
    this.writeAt(this.pos, compressed);

    const entry: ChunkIndexEntry = {
      startFrame,
      frameCount,
      byteOffset,
      compressedSize: compressed.length,
      uncompressedSize: uncompressed.length,
    };
    this.chunks.push(entry);

    this.buf = [];
    this.bufBytes = 0;
    this.bufFrameCount = 0;

    return entry;
  }

  private buildIndexBytes(): Uint8Array {
    const out = new Uint8Array(this.chunks.length * INDEX_ENTRY_SIZE);
    const ov = new DataView(out.buffer);
    let off = 0;
    for (const e of this.chunks) {
      ov.setUint32(off, e.startFrame, true);
      ov.setUint32(off + 4, e.frameCount, true);
      ov.setBigUint64(off + 8, BigInt(e.byteOffset), true);
      ov.setUint32(off + 16, e.compressedSize, true);
      ov.setUint32(off + 20, e.uncompressedSize, true);
      ov.setBigUint64(off + 24, 0n, true); // reserved
      off += INDEX_ENTRY_SIZE;
    }
    return out;
  }
}
