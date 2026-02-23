export type DTypeCode =
  | "u1"
  | "u2"
  | "u4"
  | "i1"
  | "i2"
  | "i4"
  | "f4"
  | "f8";

const VALID_CODES = new Set<string>([
  "u1", "u2", "u4", "i1", "i2", "i4", "f4", "f8",
]);

const ITEMSIZE: Record<DTypeCode, number> = {
  u1: 1, i1: 1,
  u2: 2, i2: 2,
  u4: 4, i4: 4,
  f4: 4, f8: 8,
};

export interface PrimitiveDType {
  readonly code: DTypeCode;
  readonly itemsize: number;
}

export function dtype(code: string): PrimitiveDType {
  if (!VALID_CODES.has(code)) {
    throw new Error(`Unsupported dtype code: ${JSON.stringify(code)}`);
  }
  const c = code as DTypeCode;
  return { code: c, itemsize: ITEMSIZE[c] };
}

/** Pack a flat array of numbers into a little-endian Uint8Array. */
export function packFlat(dt: PrimitiveDType, values: number[]): Uint8Array {
  const buf = new ArrayBuffer(values.length * dt.itemsize);
  const view = new DataView(buf);
  const setters: Record<DTypeCode, (off: number, v: number) => void> = {
    u1: (o, v) => view.setUint8(o, v),
    u2: (o, v) => view.setUint16(o, v, true),
    u4: (o, v) => view.setUint32(o, v, true),
    i1: (o, v) => view.setInt8(o, v),
    i2: (o, v) => view.setInt16(o, v, true),
    i4: (o, v) => view.setInt32(o, v, true),
    f4: (o, v) => view.setFloat32(o, v, true),
    f8: (o, v) => view.setFloat64(o, v, true),
  };
  const set = setters[dt.code];
  for (let i = 0; i < values.length; i++) {
    set(i * dt.itemsize, values[i]);
  }
  return new Uint8Array(buf);
}

/** Unpack a little-endian Uint8Array into a flat array of numbers. */
export function unpackFlat(dt: PrimitiveDType, raw: Uint8Array): number[] {
  const n = raw.length / dt.itemsize;
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const getters: Record<DTypeCode, (off: number) => number> = {
    u1: (o) => view.getUint8(o),
    u2: (o) => view.getUint16(o, true),
    u4: (o) => view.getUint32(o, true),
    i1: (o) => view.getInt8(o),
    i2: (o) => view.getInt16(o, true),
    i4: (o) => view.getInt32(o, true),
    f4: (o) => view.getFloat32(o, true),
    f8: (o) => view.getFloat64(o, true),
  };
  const get = getters[dt.code];
  const result: number[] = [];
  for (let i = 0; i < n; i++) {
    result.push(get(i * dt.itemsize));
  }
  return result;
}
