/**
 * Universal binary parsing helpers for the FBC format.
 * No Node.js-specific imports — works in both Node and browser.
 */

import {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  HEADER_SIZE,
  FOOTER_SIZE,
  INDEX_ENTRY_SIZE,
  bytesEqual,
  viewOf,
} from "./constants.js";
import type { ChunkIndexEntry } from "./types.js";

/**
 * Parse the 8-byte header, return the format version.
 * Throws on bad magic or unsupported version.
 */
export function readHeaderFromBuffer(buf: Uint8Array): number {
  if (buf.length < HEADER_SIZE) throw new Error("Buffer too small for header");
  const magic = buf.subarray(0, 4);
  if (!bytesEqual(magic, HEADER_MAGIC)) throw new Error("Bad header magic");
  const v = viewOf(buf);
  const version = v.getUint32(4, true);
  return version;
}

export interface FooterInfo {
  compressorId: number;
  metadataOffset: number;
  metadataSize: number;
  indexOffset: number;
  indexSize: number;
}

export function readFooterFromBuffer(buf: Uint8Array): FooterInfo {
  if (buf.length < FOOTER_SIZE) throw new Error("Buffer too small for footer");
  const magic = buf.subarray(0, 4);
  if (!bytesEqual(magic, FOOTER_MAGIC)) throw new Error("Bad footer magic");
  const v = viewOf(buf);

  return {
    compressorId: v.getUint32(4, true),
    metadataOffset: Number(v.getBigUint64(8, true)),
    metadataSize: v.getUint32(16, true),
    indexOffset: Number(v.getBigUint64(20, true)),
    indexSize: v.getUint32(28, true),
  };
}

export function parseIndexBuffer(buf: Uint8Array): ChunkIndexEntry[] {
  if (buf.length % INDEX_ENTRY_SIZE !== 0) {
    throw new Error(
      `Index buffer size ${buf.length} is not a multiple of ${INDEX_ENTRY_SIZE}`,
    );
  }
  const chunkCount = buf.length / INDEX_ENTRY_SIZE;
  const entries: ChunkIndexEntry[] = [];
  const v = viewOf(buf);
  for (let i = 0; i < chunkCount; i++) {
    const off = i * INDEX_ENTRY_SIZE;
    entries.push({
      byteOffset: Number(v.getBigUint64(off, true)),
      compressedSize: v.getUint32(off + 8, true),
      uncompressedSize: v.getUint32(off + 12, true),
    });
  }
  return entries;
}
