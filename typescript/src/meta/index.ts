/**
 * Metadata system for FBC (Frame Binary Container).
 *
 * Re-exports everything from submodules:
 *   base     — Metadata, FrameMetadata, FrameMetadataBase, FrameWriter, FrameReader, GenericMeta
 *   registry — registerMetadata, metadataFromDict, metaFromJsonBytes
 *   builtins — PixelVideoMeta, DepthMapMeta, …
 *
 * Container-level types (ChunkIndexEntry, ParsedFooter) live in
 * ../types.ts and are re-exported here for convenience.
 */

export type { ChunkIndexEntry, ParsedFooter } from "../types.js";

export {
  FrameMetadataBase,
  FrameWriter,
  FrameReader,
  GenericMeta,
  metaToJsonBytes,
  flattenDeep,
} from "./base.js";
export type { Metadata, FrameMetadata, MetadataClass, ChunkReader } from "./base.js";

export {
  registerMetadata,
  metadataFromDict,
  metaFromJsonBytes,
  registeredTypes,
} from "./registry.js";

export {
  PixelVideoMeta,
  DepthMapMeta,
  OpticalFlowMeta,
  PointTracksMeta,
  EmbeddingsMeta,
  BoundingBoxesMeta,
  ScalarSignalsMeta,
} from "./builtins.js";
