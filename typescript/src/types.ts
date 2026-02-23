/** Structural data types for the FBC binary container. */

export interface ChunkIndexEntry {
  byteOffset: number;
  compressedSize: number;
  uncompressedSize: number;
}

export interface ParsedFooter {
  compressorId: number;
  metadataOffset: number;
  metadataSize: number;
  indexOffset: number;
  indexSize: number;
}
