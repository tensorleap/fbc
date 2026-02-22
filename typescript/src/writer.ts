import * as fs from "node:fs";
import {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  HEADER_SIZE,
  FORMAT_VERSION,
  INDEX_ENTRY_SIZE,
} from "./constants.js";
import type { ChunkCompressor } from "./codec.js";
import { metaToJsonBytes } from "./meta.js";
import type { Metadata, ChunkIndexEntry } from "./meta.js";

/**
 * Stream-writes an FBC (Frame Binary Container) file.
 *
 * Usage:
 * ```ts
 * const w = new Writer("out.fbc", meta, compressor);
 * for (const frame of frames) w.appendFrame(frame);
 * w.finalize();
 * ```
 *
 * The typed `append` method calls `meta.encodeFrame` automatically:
 * ```ts
 * w.append([[0, 1, 2], [3, 4, 5]]);
 * ```
 */
export class Writer {
  private fd: number;
  readonly meta: Metadata;
  private compressor: ChunkCompressor;
  private frameByteSize: number;

  private buf: Buffer[] = [];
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

  appendFrame(frameBytes: Buffer): number {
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
    const footer = Buffer.alloc(32);
    FOOTER_MAGIC.copy(footer, 0);
    footer.writeBigUInt64LE(BigInt(metadataOffset), 4);
    footer.writeUInt32LE(metadataSize, 12);
    footer.writeBigUInt64LE(BigInt(indexOffset), 16);
    footer.writeUInt32LE(indexSize, 24);
    footer.writeUInt32LE(0, 28); // reserved
    this.writeAt(this.pos, footer);

    // patch header
    this.patchHeader();

    fs.fsyncSync(this.fd);
    fs.closeSync(this.fd);
    return [...this.chunks];
  }

  // -- internals ----------------------------------------------------------

  private writeAt(offset: number, data: Buffer): void {
    fs.writeSync(this.fd, data, 0, data.length, offset);
    this.pos = offset + data.length;
  }

  private writeHeaderPlaceholder(): void {
    const header = Buffer.alloc(HEADER_SIZE);
    HEADER_MAGIC.copy(header, 0);
    header.writeUInt32LE(FORMAT_VERSION, 4);
    header.writeUInt32LE(this.compressor.compressorId(), 8);
    header.writeUInt32LE(0, 12); // frame_count — patched
    header.writeUInt32LE(0, 16); // chunk_count — patched
    header.writeUInt32LE(this.meta.chunkFrames, 20);
    header.writeUInt32LE(this.meta.frameByteSize, 24);
    this.writeAt(0, header);
  }

  private patchHeader(): void {
    const patch = Buffer.alloc(12);
    patch.writeUInt32LE(this.compressor.compressorId(), 0);
    patch.writeUInt32LE(this.nextFrameIndex, 4);
    patch.writeUInt32LE(this.chunks.length, 8);
    fs.writeSync(this.fd, patch, 0, 12, 8);
  }

  private flushChunkInternal(): ChunkIndexEntry {
    const startFrame = this.nextFrameIndex - this.bufFrameCount;
    const frameCount = this.bufFrameCount;

    const uncompressed = Buffer.concat(this.buf, this.bufBytes);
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

  private buildIndexBytes(): Buffer {
    const out = Buffer.alloc(this.chunks.length * INDEX_ENTRY_SIZE);
    let off = 0;
    for (const e of this.chunks) {
      out.writeUInt32LE(e.startFrame, off);
      out.writeUInt32LE(e.frameCount, off + 4);
      out.writeBigUInt64LE(BigInt(e.byteOffset), off + 8);
      out.writeUInt32LE(e.compressedSize, off + 16);
      out.writeUInt32LE(e.uncompressedSize, off + 20);
      out.writeBigUInt64LE(0n, off + 24); // reserved
      off += INDEX_ENTRY_SIZE;
    }
    return out;
  }
}
