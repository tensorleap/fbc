/**
 * File-based FBC reader — **Node.js only** (uses `node:fs`).
 *
 * For browser-compatible reading over HTTP, see {@link HttpReader} in
 * `reader-http.ts`.
 */

import * as fs from "node:fs";
import {
  HEADER_SIZE,
  FOOTER_SIZE,
} from "./constants.js";
import { compressorForId, type ChunkCompressor } from "./codec.js";
import { metaFromJsonBytes } from "./meta.js";
import type { Metadata, ChunkIndexEntry, ParsedHeader } from "./meta.js";
import { readHeaderFromBuffer, readFooterFromBuffer, parseIndexBuffer } from "./format.js";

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
    const headerBuf = new Uint8Array(HEADER_SIZE);
    fs.readSync(this.fd, headerBuf, 0, HEADER_SIZE, 0);
    this.header = readHeaderFromBuffer(headerBuf);

    // Read footer
    const stat = fs.fstatSync(this.fd);
    const footerBuf = new Uint8Array(FOOTER_SIZE);
    fs.readSync(this.fd, footerBuf, 0, FOOTER_SIZE, stat.size - FOOTER_SIZE);
    const footer = readFooterFromBuffer(footerBuf);

    // Read metadata
    const metaBuf = new Uint8Array(footer.metadataSize);
    fs.readSync(this.fd, metaBuf, 0, footer.metadataSize, footer.metadataOffset);
    this.meta = metaFromJsonBytes(metaBuf);

    // Read index
    const idxBuf = new Uint8Array(footer.indexSize);
    fs.readSync(this.fd, idxBuf, 0, footer.indexSize, footer.indexOffset);
    this.index = parseIndexBuffer(idxBuf, this.header.chunkCount);

    this.compressor = compressorForId(this.header.compressorId);
  }

  get frameCount(): number {
    return this.header.frameCount;
  }

  get frameByteSize(): number {
    return this.header.frameByteSize;
  }

  readChunkRaw(chunkIdx: number): Uint8Array {
    if (chunkIdx < 0 || chunkIdx >= this.index.length) {
      throw new RangeError(`chunkIdx ${chunkIdx} out of range [0, ${this.index.length})`);
    }
    const entry = this.index[chunkIdx];
    const compressed = new Uint8Array(entry.compressedSize);
    fs.readSync(this.fd, compressed, 0, entry.compressedSize, entry.byteOffset);
    return this.compressor.decompress(compressed);
  }

  readFrame(frameIdx: number): Uint8Array {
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

  readFrames(start: number, count: number): Uint8Array[] {
    const frames: Uint8Array[] = [];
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
