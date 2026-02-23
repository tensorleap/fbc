import { describe, it, expect } from "vitest";
import {
  NoopCompressor,
  ZlibCompressor,
  compressorForId,
  compressorForName,
  availableCompressors,
} from "../src/index.js";

const SAMPLE = new Uint8Array([
  ...new Array(10_000).fill(0x41),
  ...new Array(5_000).fill(0x42),
  ...Array.from({ length: 256 * 10 }, (_, i) => i % 256),
]);

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

describe("NoopCompressor", () => {
  it("roundtrip", () => {
    const c = new NoopCompressor();
    expect(bytesEqual(c.decompress(c.compress(SAMPLE)), SAMPLE)).toBe(true);
  });

  it("identity", () => {
    const c = new NoopCompressor();
    expect(bytesEqual(c.compress(SAMPLE), SAMPLE)).toBe(true);
  });

  it("id = 0", () => {
    expect(new NoopCompressor().compressorId()).toBe(0);
  });
});

describe("ZlibCompressor", () => {
  for (const level of [1, 6, 9]) {
    it(`roundtrip level=${level}`, () => {
      const c = new ZlibCompressor(level);
      const compressed = c.compress(SAMPLE);
      expect(bytesEqual(c.decompress(compressed), SAMPLE)).toBe(true);
      expect(compressed.length).toBeLessThan(SAMPLE.length);
    });
  }

  it("id = 1", () => {
    expect(new ZlibCompressor().compressorId()).toBe(1);
  });
});

describe("registry", () => {
  it("compressorForId", () => {
    expect(compressorForId(0).compressorId()).toBe(0);
    expect(compressorForId(1).compressorId()).toBe(1);
  });

  it("compressorForName", () => {
    expect(compressorForName("zlib").compressorId()).toBe(1);
  });

  it("unknown id throws", () => {
    expect(() => compressorForId(99)).toThrow("Unknown compressor_id");
  });

  it("unknown name throws", () => {
    expect(() => compressorForName("imaginary")).toThrow("Unknown compressor name");
  });

  it("available includes noop and zlib", () => {
    const all = availableCompressors();
    expect(all).toContainEqual([0, "none"]);
    expect(all).toContainEqual([1, "zlib"]);
  });
});
