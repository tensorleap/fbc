/**
 * Node.js entry point — exports everything including file-based Writer/FileSource.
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

export { FileSource } from "./source-file.js";

export { Writer } from "./writer.js";
export type { FinalizeOptions } from "./writer.js";
export { Reader } from "./reader.js";
export type { ReaderOptions } from "./reader.js";
