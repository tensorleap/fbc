import { describe, it, expect } from "vitest";
import {
  NoopCompressor,
  ZlibCompressor,
  compressorForId,
  compressorForName,
  availableCompressors,
} from "../src/index.js";

const SAMPLE = Buffer.concat([
  Buffer.alloc(10_000, 0x41),
  Buffer.alloc(5_000, 0x42),
  Buffer.from(Array.from({ length: 256 * 10 }, (_, i) => i % 256)),
]);

describe("NoopCompressor", () => {
  it("roundtrip", () => {
    const c = new NoopCompressor();
    expect(c.decompress(c.compress(SAMPLE))).toEqual(SAMPLE);
  });

  it("identity", () => {
    const c = new NoopCompressor();
    expect(c.compress(SAMPLE)).toEqual(SAMPLE);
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
      expect(c.decompress(compressed)).toEqual(SAMPLE);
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
