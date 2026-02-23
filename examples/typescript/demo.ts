/**
 * Demo: write and read FBC files for different schema types.
 *
 * Usage:
 *   npm install @tensorleap/fbc
 *   npx tsx demo.ts
 */

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  Writer,
  Reader,
  ZlibCompressor,
  dtype,
  maskVideoMeta,
  pointTracksMeta,
  embeddingsMeta,
} from "@tensorleap/fbc";

function syntheticFrame(size: number, idx: number): Buffer {
  const buf = Buffer.alloc(size);
  for (let i = 0; i < size; i++) buf[i] = (idx + i) & 0xff;
  return buf;
}

function demoMaskVideo(dir: string): void {
  const meta = maskVideoMeta({
    width: 320, height: 180, fps: 30,
    dtype: dtype("u1"), chunkFrames: 60,
  });
  const p = path.join(dir, "masks.fbc");
  const w = new Writer(p, meta, new ZlibCompressor(6));
  for (let i = 0; i < 300; i++) w.appendFrame(syntheticFrame(meta.frameByteSize, i));
  w.finalize();

  const r = new Reader(p);
  console.log(`  schema : ${r.meta.schemaType} v${r.meta.schemaVersion}`);
  console.log(`  fields :`, r.meta.fields);
  console.log(`  frames : ${r.frameCount}, frame_size: ${r.frameByteSize}`);
  console.log(`  chunks : ${r.index.length}`);
  r.close();
}

function demoPointTracks(dir: string): void {
  const meta = pointTracksMeta({
    numPoints: 128, pointDim: 2, fps: 30,
    dtype: dtype("f4"), chunkFrames: 60,
    userMeta: { source: "synthetic" },
  });
  const p = path.join(dir, "points.fbc");
  const w = new Writer(p, meta, new ZlibCompressor(4));
  for (let i = 0; i < 150; i++) w.appendFrame(syntheticFrame(meta.frameByteSize, i));
  w.finalize();

  const r = new Reader(p);
  console.log(`  schema : ${r.meta.schemaType} v${r.meta.schemaVersion}`);
  console.log(`  fields :`, r.meta.fields);
  console.log(`  user   :`, r.meta.userMeta);
  console.log(`  frames : ${r.frameCount}`);
  r.close();
}

function demoEmbeddings(dir: string): void {
  const meta = embeddingsMeta({
    embeddingDim: 512,
    dtype: dtype("f4"), chunkFrames: 100,
    fps: 10,
    userMeta: { model: "example-vit-b16" },
  });
  const p = path.join(dir, "embeddings.fbc");
  const w = new Writer(p, meta, new ZlibCompressor(3));
  for (let i = 0; i < 200; i++) w.appendFrame(syntheticFrame(meta.frameByteSize, i));
  w.finalize();

  const r = new Reader(p);
  console.log(`  schema : ${r.meta.schemaType} v${r.meta.schemaVersion}`);
  console.log(`  fields :`, r.meta.fields);
  console.log(`  user   :`, r.meta.userMeta);
  console.log(`  frames : ${r.frameCount}`);
  r.close();
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "fbc-demo-"));

console.log("=== mask_video ===");
demoMaskVideo(dir);

console.log("\n=== point_tracks ===");
demoPointTracks(dir);

console.log("\n=== embeddings ===");
demoEmbeddings(dir);

console.log(`\nFiles written to ${dir}`);
