import * as fs from "node:fs";
import {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  HEADER_SIZE,
  FORMAT_VERSION,
  INDEX_ENTRY_SIZE,
} from "./constants.js";
import type { ChunkCompressor } from "./codec.js";
import type { ChunkIndexEntry } from "./types.js";

/**
 * Stream-writes an FBC (Frame Binary Container) file.
 *
 * The writer is chunk-oriented — it compresses and writes opaque byte
 * blobs.  It knows nothing about frames or metadata semantics.
 *
 * Metadata is provided at {@link finalize} time so it can include
 * summary data computed during writing (e.g. frame count).
 *
 * **Node.js only** — uses `node:fs` for file I/O.
 *
 * ```ts
 * const fw = meta.writer(new Writer("out.fbc", compressor));
 * fw.writeMany(frames);
 * fw.finalize();
 * ```
 */
export interface FinalizeOptions {
  /** Opaque metadata blob written to the file. */
  metadata?: Uint8Array;
}

export class Writer {
  private fd: number;
  private compressor: ChunkCompressor;
  private pos: number;
  private finalized = false;

  private chunks: ChunkIndexEntry[] = [];

  constructor(path: string, compressor: ChunkCompressor) {
    this.fd = fs.openSync(path, "w+");
    this.compressor = compressor;
    this.pos = 0;

    this.writeHeader();
  }

  get currentChunkCount(): number {
    return this.chunks.length;
  }

  appendChunk(data: Uint8Array): ChunkIndexEntry {
    const compressed = this.compressor.compress(data);

    const byteOffset = this.pos;
    this.writeAt(this.pos, compressed);

    const entry: ChunkIndexEntry = {
      byteOffset,
      compressedSize: compressed.length,
      uncompressedSize: data.length,
    };
    this.chunks.push(entry);
    return entry;
  }

  finalize(opts?: FinalizeOptions): ChunkIndexEntry[] {
    if (this.finalized) return [...this.chunks];
    this.finalized = true;

    const metadata = opts?.metadata ?? new Uint8Array([0x7b, 0x7d]); // "{}"

    // metadata section
    const metadataOffset = this.pos;
    this.writeAt(this.pos, metadata);
    const metadataSize = metadata.length;

    // index section
    const indexOffset = this.pos;
    const indexBytes = this.buildIndexBytes();
    this.writeAt(this.pos, indexBytes);
    const indexSize = indexBytes.length;

    // footer (32 bytes)
    const footer = new Uint8Array(32);
    const fv = new DataView(footer.buffer);
    footer.set(FOOTER_MAGIC, 0);
    fv.setUint32(4, this.compressor.compressorId(), true);
    fv.setBigUint64(8, BigInt(metadataOffset), true);
    fv.setUint32(16, metadataSize, true);
    fv.setBigUint64(20, BigInt(indexOffset), true);
    fv.setUint32(28, indexSize, true);
    this.writeAt(this.pos, footer);

    fs.fsyncSync(this.fd);
    fs.closeSync(this.fd);
    return [...this.chunks];
  }

  // -- internals ----------------------------------------------------------

  private writeAt(offset: number, data: Uint8Array): void {
    fs.writeSync(this.fd, data, 0, data.length, offset);
    this.pos = offset + data.length;
  }

  private writeHeader(): void {
    const header = new Uint8Array(HEADER_SIZE);
    const hv = new DataView(header.buffer);
    header.set(HEADER_MAGIC, 0);
    hv.setUint32(4, FORMAT_VERSION, true);
    this.writeAt(0, header);
  }

  private buildIndexBytes(): Uint8Array {
    const out = new Uint8Array(this.chunks.length * INDEX_ENTRY_SIZE);
    const ov = new DataView(out.buffer);
    let off = 0;
    for (const e of this.chunks) {
      ov.setBigUint64(off, BigInt(e.byteOffset), true);
      ov.setUint32(off + 8, e.compressedSize, true);
      ov.setUint32(off + 12, e.uncompressedSize, true);
      ov.setBigUint64(off + 16, 0n, true); // reserved
      off += INDEX_ENTRY_SIZE;
    }
    return out;
  }
}
