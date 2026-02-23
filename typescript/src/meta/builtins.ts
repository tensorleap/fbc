/** Built-in FBC metadata types. */

import { dtype, packFlat, unpackFlat, type PrimitiveDType } from "../dtype.js";
import { FrameMetadataBase, flattenDeep } from "./base.js";
import { registerMetadata } from "./registry.js";

type NestedArray = number | number[] | NestedArray[];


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
