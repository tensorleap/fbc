/**
 * Metadata system for FBC (Frame Binary Container).
 *
 * The {@link Metadata} interface defines the contract every metadata type must
 * fulfil.  Built-in types are registered automatically.  Users can register
 * their own via {@link registerMetadata}.
 *
 * All binary data uses Uint8Array (works in both Node.js and browsers).
 */

import { dtype, packFlat, unpackFlat, type PrimitiveDType } from "./dtype.js";

const _enc = new TextEncoder();
const _dec = new TextDecoder();

// ──────────────────────────────────────────────────────────────────────────
// Interface
// ──────────────────────────────────────────────────────────────────────────

export interface Metadata {
  readonly type: string;
  readonly version: number;
  readonly frameByteSize: number;
  readonly chunkFrames: number;
  readonly fps: number;

  toDict(): Record<string, unknown>;
  encodeFrame(data: unknown): Uint8Array;
  decodeFrame(raw: Uint8Array): unknown;
}

export interface MetadataClass {
  fromDict(d: Record<string, unknown>): Metadata;
}

// ──────────────────────────────────────────────────────────────────────────
// Registry
// ──────────────────────────────────────────────────────────────────────────

const REGISTRY = new Map<string, MetadataClass>();

export function registerMetadata(typeName: string, cls: MetadataClass): void {
  REGISTRY.set(typeName, cls);
}

export function metadataFromDict(d: Record<string, unknown>): Metadata {
  const typeName = d.type as string;
  const cls = REGISTRY.get(typeName);
  if (!cls) return GenericMeta.fromDict(d);
  return cls.fromDict(d);
}

export function registeredTypes(): string[] {
  return [...REGISTRY.keys()].sort();
}

// ──────────────────────────────────────────────────────────────────────────
// JSON helpers
// ──────────────────────────────────────────────────────────────────────────

export function metaToJsonBytes(meta: Metadata): Uint8Array {
  return _enc.encode(JSON.stringify(meta.toDict()));
}

export function metaFromJsonBytes(data: Uint8Array): Metadata {
  return metadataFromDict(JSON.parse(_dec.decode(data)));
}

// ──────────────────────────────────────────────────────────────────────────
// Structural types
// ──────────────────────────────────────────────────────────────────────────

export interface ChunkIndexEntry {
  startFrame: number;
  frameCount: number;
  byteOffset: number;
  compressedSize: number;
  uncompressedSize: number;
}

export interface ParsedHeader {
  version: number;
  compressorId: number;
  frameCount: number;
  chunkCount: number;
  chunkFrames: number;
  frameByteSize: number;
}

// ──────────────────────────────────────────────────────────────────────────
// Built-in metadata types
// ──────────────────────────────────────────────────────────────────────────

export class PixelVideoMeta implements Metadata {
  readonly type = "pixel_video" as const;
  readonly version = 1;

  constructor(
    public readonly width: number,
    public readonly height: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.width * this.height * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      width: this.width, height: this.height,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): PixelVideoMeta {
    return new PixelVideoMeta(
      d.width as number, d.height as number,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(pixels: unknown): Uint8Array {
    if (pixels instanceof Uint8Array) return pixels;
    const flat = flattenNestedOrFlat(pixels as number[] | number[][]);
    return packFlat(this.dt, flat);
  }

  decodeFrame(raw: Uint8Array): number[][] {
    const flat = unpackFlat(this.dt, raw);
    const rows: number[][] = [];
    for (let i = 0; i < this.height; i++) {
      rows.push(flat.slice(i * this.width, (i + 1) * this.width));
    }
    return rows;
  }
}
registerMetadata("pixel_video", PixelVideoMeta);


export class DepthMapMeta implements Metadata {
  readonly type = "depth_map" as const;
  readonly version = 1;

  constructor(
    public readonly width: number,
    public readonly height: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.width * this.height * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      width: this.width, height: this.height,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): DepthMapMeta {
    return new DepthMapMeta(
      d.width as number, d.height as number,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(pixels: unknown): Uint8Array {
    if (pixels instanceof Uint8Array) return pixels;
    return packFlat(this.dt, flattenNestedOrFlat(pixels as number[] | number[][]));
  }

  decodeFrame(raw: Uint8Array): number[][] {
    const flat = unpackFlat(this.dt, raw);
    const rows: number[][] = [];
    for (let i = 0; i < this.height; i++) {
      rows.push(flat.slice(i * this.width, (i + 1) * this.width));
    }
    return rows;
  }
}
registerMetadata("depth_map", DepthMapMeta);


export class OpticalFlowMeta implements Metadata {
  readonly type = "optical_flow" as const;
  readonly version = 1;

  constructor(
    public readonly width: number,
    public readonly height: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.width * this.height * 2 * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      width: this.width, height: this.height, components: 2,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): OpticalFlowMeta {
    return new OpticalFlowMeta(
      d.width as number, d.height as number,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(flow: unknown): Uint8Array {
    if (flow instanceof Uint8Array) return flow;
    const flat: number[] = [];
    const arr = flow as number[] | number[][] | number[][][];
    if (Array.isArray(arr[0]) && Array.isArray((arr[0] as unknown[])[0])) {
      for (const row of arr as number[][][]) {
        for (const pair of row) flat.push(...pair);
      }
    } else {
      flat.push(...flattenNestedOrFlat(arr as number[] | number[][]));
    }
    return packFlat(this.dt, flat);
  }

  decodeFrame(raw: Uint8Array): [number, number][][] {
    const flat = unpackFlat(this.dt, raw);
    const rows: [number, number][][] = [];
    let idx = 0;
    for (let r = 0; r < this.height; r++) {
      const row: [number, number][] = [];
      for (let c = 0; c < this.width; c++) {
        row.push([flat[idx], flat[idx + 1]]);
        idx += 2;
      }
      rows.push(row);
    }
    return rows;
  }
}
registerMetadata("optical_flow", OpticalFlowMeta);


export class PointTracksMeta implements Metadata {
  readonly type = "point_tracks" as const;
  readonly version = 1;

  constructor(
    public readonly numPoints: number,
    public readonly pointDim: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.numPoints * this.pointDim * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      num_points: this.numPoints, point_dim: this.pointDim,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): PointTracksMeta {
    return new PointTracksMeta(
      d.num_points as number,
      (d.point_dim as number) ?? 2,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(points: unknown): Uint8Array {
    if (points instanceof Uint8Array) return points;
    return packFlat(this.dt, flattenNestedOrFlat(points as number[] | number[][]));
  }

  decodeFrame(raw: Uint8Array): number[][] {
    const flat = unpackFlat(this.dt, raw);
    const out: number[][] = [];
    for (let i = 0; i < this.numPoints; i++) {
      out.push(flat.slice(i * this.pointDim, (i + 1) * this.pointDim));
    }
    return out;
  }
}
registerMetadata("point_tracks", PointTracksMeta);


export class EmbeddingsMeta implements Metadata {
  readonly type = "embeddings" as const;
  readonly version = 1;

  constructor(
    public readonly embeddingDim: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.embeddingDim * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      embedding_dim: this.embeddingDim,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): EmbeddingsMeta {
    return new EmbeddingsMeta(
      d.embedding_dim as number,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(vector: unknown): Uint8Array {
    if (vector instanceof Uint8Array) return vector;
    return packFlat(this.dt, vector as number[]);
  }

  decodeFrame(raw: Uint8Array): number[] {
    return unpackFlat(this.dt, raw);
  }
}
registerMetadata("embeddings", EmbeddingsMeta);


export class BoundingBoxesMeta implements Metadata {
  readonly type = "bounding_boxes" as const;
  readonly version = 1;

  constructor(
    public readonly maxObjects: number,
    public readonly boxDim: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.maxObjects * this.boxDim * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      max_objects: this.maxObjects, box_dim: this.boxDim,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): BoundingBoxesMeta {
    return new BoundingBoxesMeta(
      d.max_objects as number,
      (d.box_dim as number) ?? 4,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(boxes: unknown): Uint8Array {
    if (boxes instanceof Uint8Array) return boxes;
    return packFlat(this.dt, flattenNestedOrFlat(boxes as number[] | number[][]));
  }

  decodeFrame(raw: Uint8Array): number[][] {
    const flat = unpackFlat(this.dt, raw);
    const out: number[][] = [];
    for (let i = 0; i < this.maxObjects; i++) {
      out.push(flat.slice(i * this.boxDim, (i + 1) * this.boxDim));
    }
    return out;
  }
}
registerMetadata("bounding_boxes", BoundingBoxesMeta);


export class ScalarSignalsMeta implements Metadata {
  readonly type = "scalar_signals" as const;
  readonly version = 1;

  constructor(
    public readonly numChannels: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  get frameByteSize(): number {
    return this.numChannels * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      num_channels: this.numChannels,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): ScalarSignalsMeta {
    return new ScalarSignalsMeta(
      d.num_channels as number,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(values: unknown): Uint8Array {
    if (values instanceof Uint8Array) return values;
    return packFlat(this.dt, values as number[]);
  }

  decodeFrame(raw: Uint8Array): number[] {
    return unpackFlat(this.dt, raw);
  }
}
registerMetadata("scalar_signals", ScalarSignalsMeta);


// ──────────────────────────────────────────────────────────────────────────
// GenericMeta — fallback for unknown / user-registered types
// ──────────────────────────────────────────────────────────────────────────

export class GenericMeta implements Metadata {
  constructor(
    public readonly type: string,
    public readonly version: number,
    public readonly frameByteSize: number,
    public readonly chunkFrames: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly extra: Record<string, unknown> = {},
    public readonly userMeta: Record<string, unknown> = {},
  ) {}

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      frame_byte_size: this.frameByteSize,
      chunk_frames: this.chunkFrames, fps: this.fps,
      ...this.extra,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): GenericMeta {
    const known = new Set(["type", "version", "dtype", "frame_byte_size", "chunk_frames", "fps", "user_meta"]);
    const extra: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(d)) {
      if (!known.has(k)) extra[k] = v;
    }
    return new GenericMeta(
      (d.type as string) ?? "",
      (d.version as number) ?? 1,
      (d.frame_byte_size as number) ?? 0,
      (d.chunk_frames as number) ?? 1,
      (d.fps as number) ?? 0,
      dtype((d.dtype as string) ?? "u1"),
      extra,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(data: unknown): Uint8Array {
    if (data instanceof Uint8Array) return data;
    return packFlat(this.dt, data as number[]);
  }

  decodeFrame(raw: Uint8Array): number[] {
    return unpackFlat(this.dt, raw);
  }
}


// ──────────────────────────────────────────────────────────────────────────
// Internal helper
// ──────────────────────────────────────────────────────────────────────────

function flattenNestedOrFlat(arr: number[] | number[][]): number[] {
  if (arr.length === 0) return [];
  if (Array.isArray(arr[0])) {
    const flat: number[] = [];
    for (const row of arr as number[][]) flat.push(...row);
    return flat;
  }
  return arr as number[];
}
