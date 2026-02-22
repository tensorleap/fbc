import * as fs from "node:fs";
import {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  HEADER_SIZE,
  FOOTER_SIZE,
  FORMAT_VERSION,
  INDEX_ENTRY_SIZE,
} from "./constants.js";
import { compressorForId, type ChunkCompressor } from "./codec.js";
import { metaFromJsonBytes } from "./meta.js";
import type { Metadata, ChunkIndexEntry, ParsedHeader } from "./meta.js";

// ---------------------------------------------------------------------------
// Low-level read helpers (work on a Buffer or fd)
// ---------------------------------------------------------------------------

export function readHeaderFromBuffer(buf: Buffer): ParsedHeader {
  if (buf.length < HEADER_SIZE) throw new Error("Buffer too small for header");
  const magic = buf.subarray(0, 4);
  if (!magic.equals(HEADER_MAGIC)) throw new Error(`Bad magic: ${magic.toString()}`);
  const version = buf.readUInt32LE(4);
  if (version !== FORMAT_VERSION) throw new Error(`Unsupported version: ${version}`);

  return {
    version,
    compressorId: buf.readUInt32LE(8),
    frameCount: buf.readUInt32LE(12),
    chunkCount: buf.readUInt32LE(16),
    chunkFrames: buf.readUInt32LE(20),
    frameByteSize: buf.readUInt32LE(24),
  };
}

export function readFooterFromBuffer(
  buf: Buffer,
): { metadataOffset: number; metadataSize: number; indexOffset: number; indexSize: number } {
  if (buf.length < FOOTER_SIZE) throw new Error("Buffer too small for footer");
  const footerBuf = buf.subarray(buf.length - FOOTER_SIZE);
  const magic = footerBuf.subarray(0, 4);
  if (!magic.equals(FOOTER_MAGIC)) throw new Error(`Bad footer magic: ${magic.toString()}`);

  return {
    metadataOffset: Number(footerBuf.readBigUInt64LE(4)),
    metadataSize: footerBuf.readUInt32LE(12),
    indexOffset: Number(footerBuf.readBigUInt64LE(16)),
    indexSize: footerBuf.readUInt32LE(24),
  };
}

// ---------------------------------------------------------------------------
// File-based reader
// ---------------------------------------------------------------------------

export class Reader {
  readonly header: ParsedHeader;
  readonly meta: Metadata;
  readonly index: ChunkIndexEntry[];
  readonly compressor: ChunkCompressor;

  private fd: number;
  private ownsFd: boolean;

  constructor(pathOrFd: string | number) {
    if (typeof pathOrFd === "string") {
      this.fd = fs.openSync(pathOrFd, "r");
      this.ownsFd = true;
    } else {
      this.fd = pathOrFd;
      this.ownsFd = false;
    }

    // Read header
    const headerBuf = Buffer.alloc(HEADER_SIZE);
    fs.readSync(this.fd, headerBuf, 0, HEADER_SIZE, 0);
    this.header = readHeaderFromBuffer(headerBuf);

    // Read footer
    const stat = fs.fstatSync(this.fd);
    const footerBuf = Buffer.alloc(FOOTER_SIZE);
    fs.readSync(this.fd, footerBuf, 0, FOOTER_SIZE, stat.size - FOOTER_SIZE);
    const footer = readFooterFromBuffer(
      Buffer.concat([Buffer.alloc(stat.size - FOOTER_SIZE), footerBuf]),
    );

    // Simpler: re-read footer from the footerBuf directly
    const magic = footerBuf.subarray(0, 4);
    if (!magic.equals(FOOTER_MAGIC)) throw new Error("Bad footer");
    const metadataOffset = Number(footerBuf.readBigUInt64LE(4));
    const metadataSize = footerBuf.readUInt32LE(12);
    const indexOffset = Number(footerBuf.readBigUInt64LE(16));
    const indexSize = footerBuf.readUInt32LE(24);

    // Read metadata
    const metaBuf = Buffer.alloc(metadataSize);
    fs.readSync(this.fd, metaBuf, 0, metadataSize, metadataOffset);
    this.meta = metaFromJsonBytes(metaBuf);

    // Read index
    const idxBuf = Buffer.alloc(indexSize);
    fs.readSync(this.fd, idxBuf, 0, indexSize, indexOffset);
    this.index = [];
    for (let off = 0; off < indexSize; off += INDEX_ENTRY_SIZE) {
      this.index.push({
        startFrame: idxBuf.readUInt32LE(off),
        frameCount: idxBuf.readUInt32LE(off + 4),
        byteOffset: Number(idxBuf.readBigUInt64LE(off + 8)),
        compressedSize: idxBuf.readUInt32LE(off + 16),
        uncompressedSize: idxBuf.readUInt32LE(off + 20),
      });
    }

    this.compressor = compressorForId(this.header.compressorId);
  }

  get frameCount(): number {
    return this.header.frameCount;
  }

  get frameByteSize(): number {
    return this.header.frameByteSize;
  }

  readChunkRaw(chunkIdx: number): Buffer {
    if (chunkIdx < 0 || chunkIdx >= this.index.length) {
      throw new RangeError(`chunkIdx ${chunkIdx} out of range [0, ${this.index.length})`);
    }
    const entry = this.index[chunkIdx];
    const compressed = Buffer.alloc(entry.compressedSize);
    fs.readSync(this.fd, compressed, 0, entry.compressedSize, entry.byteOffset);
    return this.compressor.decompress(compressed);
  }

  readFrame(frameIdx: number): Buffer {
    if (frameIdx < 0 || frameIdx >= this.header.frameCount) {
      throw new RangeError(
        `frameIdx ${frameIdx} out of range [0, ${this.header.frameCount})`,
      );
    }
    const [chunkIdx, localFrame] = this.locateFrame(frameIdx);
    const raw = this.readChunkRaw(chunkIdx);
    const start = localFrame * this.header.frameByteSize;
    return raw.subarray(start, start + this.header.frameByteSize);
  }

  /** Read a single frame and decode via `meta.decodeFrame`. */
  read(frameIdx: number): unknown {
    return this.meta.decodeFrame(this.readFrame(frameIdx));
  }

  readFrames(start: number, count: number): Buffer[] {
    const frames: Buffer[] = [];
    for (let i = start; i < start + count; i++) {
      frames.push(this.readFrame(i));
    }
    return frames;
  }

  close(): void {
    if (this.ownsFd) {
      fs.closeSync(this.fd);
    }
  }

  private locateFrame(frameIdx: number): [number, number] {
    for (let ci = 0; ci < this.index.length; ci++) {
      const entry = this.index[ci];
      if (frameIdx >= entry.startFrame && frameIdx < entry.startFrame + entry.frameCount) {
        return [ci, frameIdx - entry.startFrame];
      }
    }
    throw new RangeError(`Frame ${frameIdx} not found in index`);
  }
}

// ---------------------------------------------------------------------------
// HTTP-based reader (for remote files served with Range support)
// ---------------------------------------------------------------------------

export class HttpReader {
  readonly meta: Metadata;
  readonly header: ParsedHeader;
  readonly index: ChunkIndexEntry[];
  readonly compressor: ChunkCompressor;

  private url: string;

  private constructor(
    url: string,
    header: ParsedHeader,
    meta: Metadata,
    index: ChunkIndexEntry[],
    compressor: ChunkCompressor,
  ) {
    this.url = url;
    this.header = header;
    this.meta = meta;
    this.index = index;
    this.compressor = compressor;
  }

  static async open(url: string): Promise<HttpReader> {
    // 1. Fetch file size via HEAD
    const headResp = await fetch(url, { method: "HEAD" });
    const fileSize = parseInt(headResp.headers.get("content-length") ?? "0", 10);
    if (fileSize === 0) throw new Error("Cannot determine file size");

    // 2. Fetch footer (last 32 bytes)
    const footerBytes = await fetchRange(url, fileSize - FOOTER_SIZE, FOOTER_SIZE);
    const fMagic = footerBytes.subarray(0, 4);
    if (!fMagic.equals(FOOTER_MAGIC)) throw new Error("Bad footer magic");

    const metadataOffset = Number(footerBytes.readBigUInt64LE(4));
    const metadataSize = footerBytes.readUInt32LE(12);
    const indexOffset = Number(footerBytes.readBigUInt64LE(16));
    const indexSize = footerBytes.readUInt32LE(24);

    // 3. Fetch header + metadata + index in as few requests as possible
    const headerBytes = await fetchRange(url, 0, HEADER_SIZE);
    const header = readHeaderFromBuffer(headerBytes);

    const metaBytes = await fetchRange(url, metadataOffset, metadataSize);
    const meta = metaFromJsonBytes(metaBytes);

    const idxBytes = await fetchRange(url, indexOffset, indexSize);
    const index: ChunkIndexEntry[] = [];
    for (let off = 0; off < indexSize; off += INDEX_ENTRY_SIZE) {
      index.push({
        startFrame: idxBytes.readUInt32LE(off),
        frameCount: idxBytes.readUInt32LE(off + 4),
        byteOffset: Number(idxBytes.readBigUInt64LE(off + 8)),
        compressedSize: idxBytes.readUInt32LE(off + 16),
        uncompressedSize: idxBytes.readUInt32LE(off + 20),
      });
    }

    const compressor = compressorForId(header.compressorId);
    return new HttpReader(url, header, meta, index, compressor);
  }

  get frameCount(): number {
    return this.header.frameCount;
  }

  get frameByteSize(): number {
    return this.header.frameByteSize;
  }

  async readChunkRaw(chunkIdx: number): Promise<Buffer> {
    const entry = this.index[chunkIdx];
    const compressed = await fetchRange(this.url, entry.byteOffset, entry.compressedSize);
    return this.compressor.decompress(compressed);
  }

  async readFrame(frameIdx: number): Promise<Buffer> {
    const [chunkIdx, localFrame] = this.locateFrame(frameIdx);
    const raw = await this.readChunkRaw(chunkIdx);
    const start = localFrame * this.header.frameByteSize;
    return raw.subarray(start, start + this.header.frameByteSize);
  }

  private locateFrame(frameIdx: number): [number, number] {
    for (let ci = 0; ci < this.index.length; ci++) {
      const entry = this.index[ci];
      if (frameIdx >= entry.startFrame && frameIdx < entry.startFrame + entry.frameCount) {
        return [ci, frameIdx - entry.startFrame];
      }
    }
    throw new RangeError(`Frame ${frameIdx} not found in index`);
  }
}

async function fetchRange(url: string, offset: number, length: number): Promise<Buffer> {
  const resp = await fetch(url, {
    headers: { Range: `bytes=${offset}-${offset + length - 1}` },
  });
  return Buffer.from(await resp.arrayBuffer());
}
