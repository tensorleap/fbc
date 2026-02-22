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

/** Pack a flat array of numbers into a little-endian Buffer. */
export function packFlat(dt: PrimitiveDType, values: number[]): Buffer {
  const buf = Buffer.alloc(values.length * dt.itemsize);
  const writers: Record<DTypeCode, (v: number, off: number) => void> = {
    u1: (v, o) => buf.writeUInt8(v, o),
    u2: (v, o) => buf.writeUInt16LE(v, o),
    u4: (v, o) => buf.writeUInt32LE(v, o),
    i1: (v, o) => buf.writeInt8(v, o),
    i2: (v, o) => buf.writeInt16LE(v, o),
    i4: (v, o) => buf.writeInt32LE(v, o),
    f4: (v, o) => buf.writeFloatLE(v, o),
    f8: (v, o) => buf.writeDoubleLE(v, o),
  };
  const write = writers[dt.code];
  for (let i = 0; i < values.length; i++) {
    write(values[i], i * dt.itemsize);
  }
  return buf;
}

/** Unpack a little-endian Buffer into a flat array of numbers. */
export function unpackFlat(dt: PrimitiveDType, raw: Buffer): number[] {
  const n = raw.length / dt.itemsize;
  const readers: Record<DTypeCode, (off: number) => number> = {
    u1: (o) => raw.readUInt8(o),
    u2: (o) => raw.readUInt16LE(o),
    u4: (o) => raw.readUInt32LE(o),
    i1: (o) => raw.readInt8(o),
    i2: (o) => raw.readInt16LE(o),
    i4: (o) => raw.readInt32LE(o),
    f4: (o) => raw.readFloatLE(o),
    f8: (o) => raw.readDoubleLE(o),
  };
  const read = readers[dt.code];
  const result: number[] = [];
  for (let i = 0; i < n; i++) {
    result.push(read(i * dt.itemsize));
  }
  return result;
}
