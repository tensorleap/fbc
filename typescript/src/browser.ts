/**
 * Browser entry point for @tensorleap/fbc — everything except file-based
 * Writer and FileSource (which require `node:fs`).
 *
 * Use `Reader.open(new HttpSource(url))` for reading remote FBC files.
 */

export {
  HEADER_MAGIC,
  FOOTER_MAGIC,
  FORMAT_VERSION,
  HEADER_SIZE,
  FOOTER_SIZE,
  INDEX_ENTRY_SIZE,
  bytesEqual,
  viewOf,
  concatBytes,
} from "./constants.js";

export { dtype, packFlat, unpackFlat } from "./dtype.js";
export type { DTypeCode, PrimitiveDType } from "./dtype.js";

export {
  metaToJsonBytes,
  metaFromJsonBytes,
  metadataFromDict,
  registerMetadata,
  registeredTypes,
  FrameMetadataBase,
  FrameReader,
  FrameWriter,
  PixelVideoMeta,
  DepthMapMeta,
  OpticalFlowMeta,
  PointTracksMeta,
  EmbeddingsMeta,
  BoundingBoxesMeta,
  ScalarSignalsMeta,
  GenericMeta,
} from "./meta/index.js";
export type { Metadata, FrameMetadata, MetadataClass, ChunkReader } from "./meta/index.js";

export type { ChunkIndexEntry, ParsedFooter } from "./types.js";

export {
  NoopCompressor,
  ZlibCompressor,
  compressorForId,
  compressorForName,
  availableCompressors,
} from "./codec.js";
export type { ChunkCompressor } from "./codec.js";

export { readHeaderFromBuffer, readFooterFromBuffer, parseIndexBuffer } from "./format.js";
export type { FooterInfo } from "./format.js";

export { BufferSource, DefaultHttpFetcher, HttpSource } from "./source.js";
export type { DataSource, HttpFetcher } from "./source.js";

export { Reader } from "./reader.js";
export type { ReaderOptions } from "./reader.js";
