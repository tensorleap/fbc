/**
 * Universal binary parsing helpers for the FBC format.
 * No Node.js-specific imports — works in both Node and browser.
 */

import {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  HEADER_SIZE,
  FOOTER_SIZE,
  FORMAT_VERSION,
  INDEX_ENTRY_SIZE,
  bytesEqual,
  viewOf,
} from "./constants.js";
import type { ParsedHeader, ChunkIndexEntry } from "./meta.js";

export function readHeaderFromBuffer(buf: Uint8Array): ParsedHeader {
  if (buf.length < HEADER_SIZE) throw new Error("Buffer too small for header");
  const magic = buf.subarray(0, 4);
  if (!bytesEqual(magic, HEADER_MAGIC)) throw new Error("Bad header magic");
  const v = viewOf(buf);
  const version = v.getUint32(4, true);
  if (version !== FORMAT_VERSION) throw new Error(`Unsupported version: ${version}`);

  return {
    version,
    compressorId: v.getUint32(8, true),
    chunkCount: v.getUint32(12, true),
  };
}

export interface FooterInfo {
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
    metadataOffset: Number(v.getBigUint64(4, true)),
    metadataSize: v.getUint32(12, true),
    indexOffset: Number(v.getBigUint64(16, true)),
    indexSize: v.getUint32(24, true),
  };
}

export function parseIndexBuffer(buf: Uint8Array, chunkCount: number): ChunkIndexEntry[] {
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
