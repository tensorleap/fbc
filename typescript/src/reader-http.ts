/**
 * HTTP-based FBC reader — works in both Node.js and browsers.
 * Uses the Fetch API and HTTP Range requests.
 */

import {
  HEADER_SIZE,
  FOOTER_SIZE,
} from "./constants.js";
import { compressorForId, type ChunkCompressor } from "./codec.js";
import { metaFromJsonBytes } from "./meta.js";
import type { Metadata, ChunkIndexEntry, ParsedHeader } from "./meta.js";
import { readHeaderFromBuffer, readFooterFromBuffer, parseIndexBuffer } from "./format.js";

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
    const headResp = await fetch(url, { method: "HEAD" });
    const fileSize = parseInt(headResp.headers.get("content-length") ?? "0", 10);
    if (fileSize === 0) throw new Error("Cannot determine file size");

    // Footer
    const footerBytes = await fetchRange(url, fileSize - FOOTER_SIZE, FOOTER_SIZE);
    const footer = readFooterFromBuffer(footerBytes);

    // Header
    const headerBytes = await fetchRange(url, 0, HEADER_SIZE);
    const header = readHeaderFromBuffer(headerBytes);

    // Metadata
    const metaBytes = await fetchRange(url, footer.metadataOffset, footer.metadataSize);
    const meta = metaFromJsonBytes(metaBytes);

    // Index
    const idxBytes = await fetchRange(url, footer.indexOffset, footer.indexSize);
    const index = parseIndexBuffer(idxBytes, header.chunkCount);

    const compressor = compressorForId(header.compressorId);
    return new HttpReader(url, header, meta, index, compressor);
  }

  get frameCount(): number {
    return this.header.frameCount;
  }

  get frameByteSize(): number {
    return this.header.frameByteSize;
  }

  async readChunkRaw(chunkIdx: number): Promise<Uint8Array> {
    const entry = this.index[chunkIdx];
    const compressed = await fetchRange(this.url, entry.byteOffset, entry.compressedSize);
    return this.compressor.decompress(compressed);
  }

  async readFrame(frameIdx: number): Promise<Uint8Array> {
    const [chunkIdx, localFrame] = this.locateFrame(frameIdx);
    const raw = await this.readChunkRaw(chunkIdx);
    const start = localFrame * this.header.frameByteSize;
    return raw.subarray(start, start + this.header.frameByteSize);
  }

  /** Read and decode a single frame via `meta.decodeFrame`. */
  async read(frameIdx: number): Promise<unknown> {
    return this.meta.decodeFrame(await this.readFrame(frameIdx));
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

async function fetchRange(url: string, offset: number, length: number): Promise<Uint8Array> {
  const resp = await fetch(url, {
    headers: { Range: `bytes=${offset}-${offset + length - 1}` },
  });
  return new Uint8Array(await resp.arrayBuffer());
}
