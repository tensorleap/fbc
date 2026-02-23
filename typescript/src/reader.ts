/**
 * Chunk-level random-access reader for FBC files.
 *
 * Works with any {@link DataSource} — local file, HTTP, in-memory buffer,
 * etc.  The reader handles the binary container only; it reads and
 * decompresses chunks.  Frame extraction is the metadata layer's
 * responsibility.
 *
 * Reading flow:
 *   1. Read file size
 *   2. Read footer (last 32 bytes) → compressor_id, offsets
 *   3. Read metadata + index in one shot (contiguous)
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
  FORMAT_VERSION,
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

    // 1. Validate header (magic + version)
    const headerBuf = await source.readAt(0, HEADER_SIZE);
    const version = readHeaderFromBuffer(headerBuf);
    if (version !== FORMAT_VERSION) {
      throw new Error(`Unsupported version: ${version}`);
    }

    // 2. Read footer (last 32 bytes)
    const footerBuf = await source.readAt(sz - FOOTER_SIZE, FOOTER_SIZE);
    const footer = readFooterFromBuffer(footerBuf);

    // 3. Read metadata + index in a single I/O (contiguous)
    const combinedStart = footer.metadataOffset;
    const combinedEnd = footer.indexOffset + footer.indexSize;
    const combined = await source.readAt(combinedStart, combinedEnd - combinedStart);

    const metadataBytes = combined.subarray(0, footer.metadataSize);
    const idxBuf = combined.subarray(footer.metadataSize);

    const index = parseIndexBuffer(idxBuf);
    const chunkCount = footer.indexSize / INDEX_ENTRY_SIZE;

    const header: ParsedHeader = {
      version,
      compressorId: footer.compressorId,
      chunkCount,
    };

    const compressor = compressorForId(footer.compressorId);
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
