/**
 * Metadata system for FBC (Frame Binary Container).
 *
 * {@link Metadata} is the minimal base (type + version + serialisation).
 * {@link FrameMetadata} extends it with fixed-size frame geometry, codecs,
 * and convenience helpers for reading/writing frames.
 *
 * Built-in types extend {@link FrameMetadataBase} and are registered
 * automatically.  Users can register their own via {@link registerMetadata}.
 *
 * All binary data uses Uint8Array (works in both Node.js and browsers).
 */

import { concatBytes } from "./constants.js";
import { dtype, packFlat, unpackFlat, type PrimitiveDType } from "./dtype.js";

const _enc = new TextEncoder();
const _dec = new TextDecoder();

// ──────────────────────────────────────────────────────────────────────────
// Interface
// ──────────────────────────────────────────────────────────────────────────

/** Minimal base interface — just type, version, and serialisation. */
export interface Metadata {
  readonly type: string;
  readonly version: number;
  toDict(): Record<string, unknown>;
}

/**
 * Metadata for fixed-size, frame-based data packed into chunks.
 *
 * Adds frame geometry, codec hooks, and convenience helpers for
 * reading and writing frames.  All built-in FBC types implement this.
 */
export interface FrameMetadata extends Metadata {
  readonly frameByteSize: number;
  readonly chunkFrames: number;
  readonly fps: number;

  encodeFrame(data: unknown): Uint8Array;
  decodeFrame(raw: Uint8Array): unknown;

  locateFrame(frameIdx: number): [number, number];
  extractFrame(chunkData: Uint8Array, localFrame: number): Uint8Array;
  readFrame(
    reader: { readChunk(idx: number): Promise<Uint8Array> },
    frameIdx: number,
  ): Promise<Uint8Array>;

  writer(w: { appendChunk(data: Uint8Array): unknown }): FrameWriter;
  reader(r: ChunkReader): FrameReader;
}

/**
 * Abstract base providing default implementations of the frame-helper
 * methods (`locateFrame`, `extractFrame`, `readFrame`, `writer`, `reader`).
 *
 * Concrete frame-based metadata classes should extend this.
 */
export abstract class FrameMetadataBase implements FrameMetadata {
  abstract readonly type: string;
  abstract readonly version: number;
  abstract readonly frameByteSize: number;
  abstract readonly chunkFrames: number;
  abstract readonly fps: number;

  abstract toDict(): Record<string, unknown>;
  abstract encodeFrame(data: unknown): Uint8Array;
  abstract decodeFrame(raw: Uint8Array): unknown;

  locateFrame(frameIdx: number): [number, number] {
    return [Math.floor(frameIdx / this.chunkFrames), frameIdx % this.chunkFrames];
  }

  extractFrame(chunkData: Uint8Array, localFrame: number): Uint8Array {
    const s = localFrame * this.frameByteSize;
    return chunkData.subarray(s, s + this.frameByteSize);
  }

  async readFrame(
    reader: { readChunk(idx: number): Promise<Uint8Array> },
    frameIdx: number,
  ): Promise<Uint8Array> {
    const [ci, local] = this.locateFrame(frameIdx);
    return this.extractFrame(await reader.readChunk(ci), local);
  }

  writer(w: { appendChunk(data: Uint8Array): unknown }): FrameWriter {
    return new FrameWriter(w, this);
  }

  reader(r: ChunkReader): FrameReader {
    return new FrameReader(r, this);
  }
}

/**
 * Buffers individual frames into chunks and writes them to a chunk-level writer.
 *
 * Supports incremental writes — call {@link write} or {@link writeMany}
 * as many times as needed, then {@link finalize} to flush the remaining
 * partial chunk and close the writer.
 */
export class FrameWriter {
  private _writer: { appendChunk(data: Uint8Array): unknown; finalize(opts?: { metadata?: Uint8Array }): unknown };
  private _meta: FrameMetadata;
  private _buf: Uint8Array[] = [];
  private _bufBytes = 0;
  private _framesInBuf = 0;
  private _totalFrames = 0;
  private _finalized = false;

  constructor(
    writer: { appendChunk(data: Uint8Array): unknown; finalize?(opts?: { metadata?: Uint8Array }): unknown },
    meta: FrameMetadata,
  ) {
    this._writer = writer as FrameWriter["_writer"];
    this._meta = meta;
  }

  get frameCount(): number {
    return this._totalFrames;
  }

  write(frame: Uint8Array): void {
    this._buf.push(frame);
    this._bufBytes += frame.length;
    this._framesInBuf++;
    this._totalFrames++;
    if (this._framesInBuf === this._meta.chunkFrames) {
      this.flush();
    }
  }

  writeMany(frames: Iterable<Uint8Array>): void {
    for (const frame of frames) this.write(frame);
  }

  /**
   * Flush any remaining frames, serialise metadata, and finalise the writer.
   * Returns the total number of frames written.  Safe to call more than once.
   */
  finalize(): number {
    if (this._finalized) return this._totalFrames;
    this._finalized = true;
    if (this._buf.length > 0) this.flush();
    this._writer.finalize({ metadata: metaToJsonBytes(this._meta) });
    return this._totalFrames;
  }

  private flush(): void {
    this._writer.appendChunk(concatBytes(this._buf, this._bufBytes));
    this._buf.length = 0;
    this._bufBytes = 0;
    this._framesInBuf = 0;
  }
}

// ──────────────────────────────────────────────────────────────────────────
// ChunkReader — minimal interface the FrameReader requires
// ──────────────────────────────────────────────────────────────────────────

export interface ChunkReader {
  readChunk(idx: number): Promise<Uint8Array>;
  readonly index: ChunkIndexEntry[];
}

// ──────────────────────────────────────────────────────────────────────────
// FrameReader — frame-level access for video playback
// ──────────────────────────────────────────────────────────────────────────

/**
 * Frame-level random-access and sequential reader.
 *
 * Wraps a chunk-level reader and a {@link FrameMetadata} to provide a
 * video-friendly API: random access by frame index, async iteration,
 * and decoded output.
 *
 * Frame count is derived from the chunk index — no header field needed.
 */
export class FrameReader {
  private _reader: ChunkReader;
  private _meta: FrameMetadata;
  readonly frameCount: number;

  constructor(reader: ChunkReader, meta: FrameMetadata) {
    this._reader = reader;
    this._meta = meta;

    const idx = reader.index;
    if (idx.length === 0) {
      this.frameCount = 0;
    } else {
      const lastFrames = Math.floor(idx[idx.length - 1].uncompressedSize / meta.frameByteSize);
      this.frameCount = (idx.length - 1) * meta.chunkFrames + lastFrames;
    }
  }

  get fps(): number {
    return this._meta.fps;
  }

  get meta(): FrameMetadata {
    return this._meta;
  }

  /** Read raw frame bytes at the given index. */
  async read(idx: number): Promise<Uint8Array> {
    idx = this.normalise(idx);
    return this._meta.readFrame(this._reader, idx);
  }

  /** Read and decode a frame (e.g. to a pixel grid) at the given index. */
  async decode(idx: number): Promise<unknown> {
    return this._meta.decodeFrame(await this.read(idx));
  }

  /** Async-iterate raw frame bytes for a sub-range (defaults to all frames). */
  async *range(start = 0, stop?: number): AsyncIterable<Uint8Array> {
    const end = stop ?? this.frameCount;
    for (let i = start; i < end; i++) {
      yield await this.read(i);
    }
  }

  /** Async-iterate decoded frames for a sub-range (defaults to all frames). */
  async *decodeRange(start = 0, stop?: number): AsyncIterable<unknown> {
    for await (const raw of this.range(start, stop)) {
      yield this._meta.decodeFrame(raw);
    }
  }

  /** Async-iterate all raw frame bytes from first to last. */
  async *[Symbol.asyncIterator](): AsyncIterator<Uint8Array> {
    yield* this.range();
  }

  private normalise(idx: number): number {
    if (idx < 0) idx += this.frameCount;
    if (idx < 0 || idx >= this.frameCount) {
      throw new RangeError(`frame index ${idx} out of range [0, ${this.frameCount})`);
    }
    return idx;
  }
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
  byteOffset: number;
  compressedSize: number;
  uncompressedSize: number;
}

export interface ParsedHeader {
  version: number;
  compressorId: number;
  chunkCount: number;
}

export interface ParsedFooter {
  compressorId: number;
  metadataOffset: number;
  metadataSize: number;
  indexOffset: number;
  indexSize: number;
}

// ──────────────────────────────────────────────────────────────────────────
// Built-in metadata types
// ──────────────────────────────────────────────────────────────────────────

export class PixelVideoMeta extends FrameMetadataBase {
  readonly type = "pixel_video" as const;
  readonly version = 1;

  constructor(
    public readonly width: number,
    public readonly height: number,
    public readonly channels: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.width * this.height * this.channels * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      chunk_frames: this.chunkFrames, fps: this.fps,
      width: this.width, height: this.height,
      channels: this.channels,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): PixelVideoMeta {
    return new PixelVideoMeta(
      d.width as number, d.height as number,
      (d.channels as number) ?? 1,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(pixels: unknown): Uint8Array {
    if (pixels instanceof Uint8Array) return pixels;
    return packFlat(this.dt, flattenDeep(pixels as NestedArray));
  }

  decodeFrame(raw: Uint8Array): unknown {
    const flat = unpackFlat(this.dt, raw);
    if (this.channels === 1) {
      const rows: number[][] = [];
      for (let i = 0; i < this.height; i++) {
        rows.push(flat.slice(i * this.width, (i + 1) * this.width));
      }
      return rows;
    }
    const stride = this.width * this.channels;
    const result: number[][][] = [];
    for (let y = 0; y < this.height; y++) {
      const row: number[][] = [];
      for (let x = 0; x < this.width; x++) {
        const off = y * stride + x * this.channels;
        row.push(flat.slice(off, off + this.channels));
      }
      result.push(row);
    }
    return result;
  }
}
registerMetadata("pixel_video", PixelVideoMeta);


export class DepthMapMeta extends FrameMetadataBase {
  readonly type = "depth_map" as const;
  readonly version = 1;

  constructor(
    public readonly width: number,
    public readonly height: number,
    public readonly channels: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.width * this.height * this.channels * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
      chunk_frames: this.chunkFrames, fps: this.fps,
      width: this.width, height: this.height,
      channels: this.channels,
    };
    if (Object.keys(this.userMeta).length > 0) d.user_meta = this.userMeta;
    return d;
  }

  static fromDict(d: Record<string, unknown>): DepthMapMeta {
    return new DepthMapMeta(
      d.width as number, d.height as number,
      (d.channels as number) ?? 1,
      (d.fps as number) ?? 0,
      dtype(d.dtype as string),
      d.chunk_frames as number,
      (d.user_meta as Record<string, unknown>) ?? {},
    );
  }

  encodeFrame(pixels: unknown): Uint8Array {
    if (pixels instanceof Uint8Array) return pixels;
    return packFlat(this.dt, flattenDeep(pixels as NestedArray));
  }

  decodeFrame(raw: Uint8Array): unknown {
    const flat = unpackFlat(this.dt, raw);
    if (this.channels === 1) {
      const rows: number[][] = [];
      for (let i = 0; i < this.height; i++) {
        rows.push(flat.slice(i * this.width, (i + 1) * this.width));
      }
      return rows;
    }
    const stride = this.width * this.channels;
    const result: number[][][] = [];
    for (let y = 0; y < this.height; y++) {
      const row: number[][] = [];
      for (let x = 0; x < this.width; x++) {
        const off = y * stride + x * this.channels;
        row.push(flat.slice(off, off + this.channels));
      }
      result.push(row);
    }
    return result;
  }
}
registerMetadata("depth_map", DepthMapMeta);


export class OpticalFlowMeta extends FrameMetadataBase {
  readonly type = "optical_flow" as const;
  readonly version = 1;

  constructor(
    public readonly width: number,
    public readonly height: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.width * this.height * 2 * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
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
      flat.push(...flattenDeep(arr as NestedArray));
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


export class PointTracksMeta extends FrameMetadataBase {
  readonly type = "point_tracks" as const;
  readonly version = 1;

  constructor(
    public readonly numPoints: number,
    public readonly pointDim: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.numPoints * this.pointDim * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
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
    return packFlat(this.dt, flattenDeep(points as NestedArray));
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


export class EmbeddingsMeta extends FrameMetadataBase {
  readonly type = "embeddings" as const;
  readonly version = 1;

  constructor(
    public readonly embeddingDim: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.embeddingDim * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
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


export class BoundingBoxesMeta extends FrameMetadataBase {
  readonly type = "bounding_boxes" as const;
  readonly version = 1;

  constructor(
    public readonly maxObjects: number,
    public readonly boxDim: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.maxObjects * this.boxDim * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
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
    return packFlat(this.dt, flattenDeep(boxes as NestedArray));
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


export class ScalarSignalsMeta extends FrameMetadataBase {
  readonly type = "scalar_signals" as const;
  readonly version = 1;

  constructor(
    public readonly numChannels: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly chunkFrames: number,
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  get frameByteSize(): number {
    return this.numChannels * this.dt.itemsize;
  }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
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

export class GenericMeta extends FrameMetadataBase {
  constructor(
    public readonly type: string,
    public readonly version: number,
    public readonly frameByteSize: number,
    public readonly chunkFrames: number,
    public readonly fps: number,
    public readonly dt: PrimitiveDType,
    public readonly extra: Record<string, unknown> = {},
    public readonly userMeta: Record<string, unknown> = {},
  ) { super(); }

  toDict(): Record<string, unknown> {
    const d: Record<string, unknown> = {
      type: this.type, version: this.version,
      dtype: this.dt.code,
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

type NestedArray = number | number[] | NestedArray[];

function flattenDeep(arr: NestedArray): number[] {
  if (typeof arr === "number") return [arr];
  const flat: number[] = [];
  for (const item of arr) {
    if (typeof item === "number") {
      flat.push(item);
    } else {
      flat.push(...flattenDeep(item));
    }
  }
  return flat;
}
