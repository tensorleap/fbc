/**
 * Chunk-level random-access reader for FBC files.
 *
 * Works with any {@link DataSource} — local file, HTTP, in-memory buffer,
 * etc.  The reader handles the binary container only; it reads and
 * decompresses chunks.  Frame extraction is the metadata layer's
 * responsibility.
 *
 * ```ts
 * const r = await Reader.open(new FileSource("data.fbc"));
 * const meta = metaFromJsonBytes(r.metadataBytes);
 * const raw  = meta.readFrame(r, 42);
 * ```
 */

import {
  HEADER_SIZE,
  FOOTER_SIZE,
  INDEX_ENTRY_SIZE,
} from "./constants.js";
import { compressorForId, type ChunkCompressor } from "./codec.js";
import type { ChunkIndexEntry, ParsedHeader } from "./meta.js";
import { readHeaderFromBuffer, readFooterFromBuffer, parseIndexBuffer } from "./format.js";
import type { DataSource } from "./source.js";

export interface ReaderOptions {
  /** When > 0, decompressed chunks are kept in an LRU cache of this size. */
  maxCachedChunks?: number;
}

export class Reader {
  readonly header: ParsedHeader;
  readonly metadataBytes: Uint8Array;
  readonly index: ChunkIndexEntry[];
  readonly compressor: ChunkCompressor;

  private source: DataSource;
  private maxCachedChunks: number;
  private chunkCache: Map<number, Uint8Array>;

  private constructor(
    source: DataSource,
    header: ParsedHeader,
    metadataBytes: Uint8Array,
    index: ChunkIndexEntry[],
    compressor: ChunkCompressor,
    maxCachedChunks: number,
  ) {
    this.source = source;
    this.header = header;
    this.metadataBytes = metadataBytes;
    this.index = index;
    this.compressor = compressor;
    this.maxCachedChunks = maxCachedChunks;
    this.chunkCache = new Map();
  }

  static async open(source: DataSource, opts?: ReaderOptions): Promise<Reader> {
    const sz = await source.fileSize();

    const headerBuf = await source.readAt(0, HEADER_SIZE);
    const header = readHeaderFromBuffer(headerBuf);

    const footerBuf = await source.readAt(sz - FOOTER_SIZE, FOOTER_SIZE);
    const footer = readFooterFromBuffer(footerBuf);

    const metadataBytes = await source.readAt(footer.metadataOffset, footer.metadataSize);

    const idxBuf = await source.readAt(footer.indexOffset, footer.indexSize);
    const index = parseIndexBuffer(idxBuf, header.chunkCount);

    const compressor = compressorForId(header.compressorId);
    return new Reader(source, header, metadataBytes, index, compressor, opts?.maxCachedChunks ?? 0);
  }

  get chunkCount(): number {
    return this.header.chunkCount;
  }

  async readChunk(chunkIdx: number): Promise<Uint8Array> {
    if (chunkIdx < 0 || chunkIdx >= this.index.length) {
      throw new RangeError(`chunkIdx ${chunkIdx} out of range [0, ${this.index.length})`);
    }

    if (this.maxCachedChunks > 0) {
      const cached = this.chunkCache.get(chunkIdx);
      if (cached !== undefined) {
        // Move to end (most-recently used) by re-inserting
        this.chunkCache.delete(chunkIdx);
        this.chunkCache.set(chunkIdx, cached);
        return cached;
      }
    }

    const entry = this.index[chunkIdx];
    const compressed = await this.source.readAt(entry.byteOffset, entry.compressedSize);
    const data = this.compressor.decompress(compressed);

    if (this.maxCachedChunks > 0) {
      this.chunkCache.set(chunkIdx, data);
      if (this.chunkCache.size > this.maxCachedChunks) {
        // Evict the oldest entry (first key in insertion order)
        const oldest = this.chunkCache.keys().next().value!;
        this.chunkCache.delete(oldest);
      }
    }

    return data;
  }

  clearCache(): void {
    this.chunkCache.clear();
  }
}
