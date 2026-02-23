/**
 * Cross-language compatibility test:
 * Uses Python to write a file, then reads it with TypeScript (and vice versa).
 */
import { describe, it, expect, afterAll } from "vitest";
import { execSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  Reader,
  FileSource,
  Writer,
  ZlibCompressor,
  PixelVideoMeta,
  metaFromJsonBytes,
  dtype,
} from "../src/index.js";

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
  it("Python writes → TypeScript reads", async () => {
    const filePath = path.join(tmpDir, "py-written.fbc");
    runPython(`
import sys
sys.path.insert(0, ${JSON.stringify(pySrc)})
from fbc import Writer, ZlibCompressor, PrimitiveDType, PixelVideoMeta

meta = PixelVideoMeta(width=4, height=2, _fps=10.0, dtype=PrimitiveDType("u1"), _chunk_frames=3)
with open(${JSON.stringify(filePath)}, "wb+") as f:
    with meta.writer(Writer(f, ZlibCompressor(level=1))) as fw:
        fw.write_many([bytes([i] * 8) for i in range(7)])
`);

    const src = new FileSource(filePath);
    const r = await Reader.open(src);
    const meta = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
    expect(meta.type).toBe("pixel_video");
    expect(meta.width).toBe(4);
    expect(meta.height).toBe(2);

    for (let i = 0; i < 7; i++) {
      const frame = await meta.readFrame(r, i);
      const expected = new Uint8Array(8).fill(i);
      expect(Buffer.from(frame)).toEqual(Buffer.from(expected));
    }
    src.close();
  });

  it("TypeScript writes → Python reads", () => {
    const filePath = path.join(tmpDir, "ts-written.fbc");

    const meta = new PixelVideoMeta(4, 2, 1, 10, dtype("u1"), 3);
    const fw = meta.writer(new Writer(filePath, new ZlibCompressor(1)));
    const frames: Uint8Array[] = [];
    for (let i = 0; i < 5; i++) frames.push(new Uint8Array(8).fill(i));
    fw.writeMany(frames);
    fw.finalize();

    const output = runPython(`
import sys, json
sys.path.insert(0, ${JSON.stringify(pySrc)})
from fbc import Reader, metadata_from_json_bytes

with open(${JSON.stringify(filePath)}, "rb") as f:
    r = Reader(f)
    meta = metadata_from_json_bytes(r.metadata_bytes)
    frames_out = []
    for fi in range(5):
        frame = meta.read_frame(r, fi)
        frames_out.append(list(frame))
    result = {
        "frame_count": 5,
        "type": meta.type,
        "version": meta.version,
        "frames": frames_out,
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
