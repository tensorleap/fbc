/**
 * Base metadata interfaces, abstract class, frame I/O helpers, and GenericMeta.
 */

import { concatBytes } from "../constants.js";
import { dtype, packFlat, unpackFlat, type PrimitiveDType } from "../dtype.js";
import type { ChunkIndexEntry } from "../types.js";

const _enc = new TextEncoder();

// ──────────────────────────────────────────────────────────────────────────
// Interfaces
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

export interface MetadataClass {
  fromDict(d: Record<string, unknown>): Metadata;
}

// ──────────────────────────────────────────────────────────────────────────
// Abstract base
// ──────────────────────────────────────────────────────────────────────────

/**
 * Abstract base providing default implementations of the frame-helper
 * methods.  Concrete frame-based metadata classes should extend this.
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

// ──────────────────────────────────────────────────────────────────────────
// FrameWriter
// ──────────────────────────────────────────────────────────────────────────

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
// FrameReader
// ──────────────────────────────────────────────────────────────────────────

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

  async read(idx: number): Promise<Uint8Array> {
    idx = this.normalise(idx);
    return this._meta.readFrame(this._reader, idx);
  }

  async decode(idx: number): Promise<unknown> {
    return this._meta.decodeFrame(await this.read(idx));
  }

  async *range(start = 0, stop?: number): AsyncIterable<Uint8Array> {
    const end = stop ?? this.frameCount;
    for (let i = start; i < end; i++) {
      yield await this.read(i);
    }
  }

  async *decodeRange(start = 0, stop?: number): AsyncIterable<unknown> {
    for await (const raw of this.range(start, stop)) {
      yield this._meta.decodeFrame(raw);
    }
  }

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

// ──────────────────────────────────────────────────────────────────────────
// JSON helper
// ──────────────────────────────────────────────────────────────────────────

export function metaToJsonBytes(meta: Metadata): Uint8Array {
  return _enc.encode(JSON.stringify(meta.toDict()));
}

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

export function flattenDeep(arr: NestedArray): number[] {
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
