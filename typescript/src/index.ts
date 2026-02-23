/**
 * Node.js entry point — exports everything including file-based Writer/Reader.
 *
 * For browser-only code, import from `@tensorleap/fbc/browser` instead.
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
  PixelVideoMeta,
  DepthMapMeta,
  OpticalFlowMeta,
  PointTracksMeta,
  EmbeddingsMeta,
  BoundingBoxesMeta,
  ScalarSignalsMeta,
  GenericMeta,
} from "./meta.js";
export type { Metadata, MetadataClass, ChunkIndexEntry, ParsedHeader } from "./meta.js";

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

export { Writer } from "./writer.js";
export { Reader } from "./reader.js";
export { HttpReader } from "./reader-http.js";
