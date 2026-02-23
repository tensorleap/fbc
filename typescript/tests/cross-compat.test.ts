/**
 * Cross-language compatibility test:
 * Uses Python to write a file, then reads it with TypeScript (and vice versa).
 */
import { describe, it, expect, afterAll } from "vitest";
import { execSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { Reader, Writer, ZlibCompressor, PixelVideoMeta, dtype } from "../src/index.js";

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "vf-cross-"));
const pySrc = path.resolve("../python/src");

afterAll(() => {
  fs.rmSync(tmpDir, { recursive: true, force: true });
});

function runPython(script: string): string {
  const scriptFile = path.join(tmpDir, "_script.py");
  fs.writeFileSync(scriptFile, script, "utf-8");
  try {
    return execSync(`python3 "${scriptFile}"`, { encoding: "utf-8" });
  } finally {
    fs.unlinkSync(scriptFile);
  }
}

describe("cross-language compatibility", () => {
  it("Python writes → TypeScript reads", () => {
    const filePath = path.join(tmpDir, "py-written.fbc");
    runPython(`
import sys
sys.path.insert(0, ${JSON.stringify(pySrc)})
from fbc import Writer, ZlibCompressor, PrimitiveDType, PixelVideoMeta

meta = PixelVideoMeta(width=4, height=2, _fps=10.0, dtype=PrimitiveDType("u1"), _chunk_frames=3)
with open(${JSON.stringify(filePath)}, "wb+") as f:
    with Writer(f, meta, ZlibCompressor(level=1)) as w:
        for i in range(7):
            w.append_frame(bytes([i] * 8))
`);

    const r = new Reader(filePath);
    expect(r.frameCount).toBe(7);
    expect(r.frameByteSize).toBe(8);
    expect(r.meta.type).toBe("pixel_video");

    const m = r.meta as PixelVideoMeta;
    expect(m.width).toBe(4);
    expect(m.height).toBe(2);

    for (let i = 0; i < 7; i++) {
      const expected = new Uint8Array(8).fill(i);
      expect(Buffer.from(r.readFrame(i))).toEqual(Buffer.from(expected));
    }
    r.close();
  });

  it("TypeScript writes → Python reads", () => {
    const filePath = path.join(tmpDir, "ts-written.fbc");

    const meta = new PixelVideoMeta(4, 2, 10, dtype("u1"), 3);
    const w = new Writer(filePath, meta, new ZlibCompressor(1));
    for (let i = 0; i < 5; i++) w.appendFrame(new Uint8Array(8).fill(i));
    w.finalize();

    const output = runPython(`
import sys, json
sys.path.insert(0, ${JSON.stringify(pySrc)})
from fbc import Reader

with open(${JSON.stringify(filePath)}, "rb") as f:
    r = Reader(f)
    result = {
        "frame_count": r.frame_count,
        "type": r.meta.type,
        "version": r.meta.version,
        "frames": [list(r.read_frame(i)) for i in range(r.frame_count)],
    }
    print(json.dumps(result))
`);
    const result = JSON.parse(output.trim());

    expect(result.frame_count).toBe(5);
    expect(result.type).toBe("pixel_video");
    for (let i = 0; i < 5; i++) {
      expect(result.frames[i]).toEqual(Array(8).fill(i));
    }
  });
});
