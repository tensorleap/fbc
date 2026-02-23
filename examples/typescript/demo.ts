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
  FileSource,
  ZlibCompressor,
  PixelVideoMeta,
  PointTracksMeta,
  EmbeddingsMeta,
  metaFromJsonBytes,
  dtype,
} from "@tensorleap/fbc";

function syntheticFrame(size: number, idx: number): Uint8Array {
  const buf = new Uint8Array(size);
  for (let i = 0; i < size; i++) buf[i] = (idx + i) & 0xff;
  return buf;
}

function* generateFrames(size: number, count: number): Iterable<Uint8Array> {
  for (let i = 0; i < count; i++) yield syntheticFrame(size, i);
}

async function demoPixelVideo(dir: string): Promise<void> {
  const meta = new PixelVideoMeta(320, 180, 1, 30, dtype("u1"), 60);
  const p = path.join(dir, "masks.fbc");
  const fw = meta.writer(new Writer(p, new ZlibCompressor(6)));
  fw.writeMany(generateFrames(meta.frameByteSize, 300));
  fw.finalize();

  const src = new FileSource(p);
  const r = await Reader.open(src);
  const m = metaFromJsonBytes(r.metadataBytes) as PixelVideoMeta;
  const fr = m.reader(r);
  console.log(`  type   : ${m.type} v${m.version}`);
  console.log(`  size   : ${m.width}x${m.height}`);
  console.log(`  frames : ${fr.frameCount}, frame_size=${m.frameByteSize}`);
  console.log(`  chunks : ${r.chunkCount}`);
  const grid = await fr.decode(0) as number[][];
  console.log(`  frame0 : ${grid.length} rows x ${grid[0].length} cols (decoded)`);
  src.close();
}

async function demoPointTracks(dir: string): Promise<void> {
  const meta = new PointTracksMeta(128, 2, 30, dtype("f4"), 60, { source: "synthetic" });
  const p = path.join(dir, "points.fbc");
  const fw = meta.writer(new Writer(p, new ZlibCompressor(4)));
  fw.writeMany(generateFrames(meta.frameByteSize, 150));
  fw.finalize();

  const src = new FileSource(p);
  const r = await Reader.open(src);
  const m = metaFromJsonBytes(r.metadataBytes) as PointTracksMeta;
  const fr = m.reader(r);
  console.log(`  type   : ${m.type} v${m.version}`);
  console.log(`  points : ${m.numPoints} x ${m.pointDim}D`);
  console.log(`  user   :`, m.userMeta);
  console.log(`  frames : ${fr.frameCount}`);
  const pts = await fr.decode(0) as number[][];
  console.log(`  frame0 : ${pts.length} points, first=(${pts[0][0].toFixed(1)}, ${pts[0][1].toFixed(1)})`);
  src.close();
}

async function demoEmbeddings(dir: string): Promise<void> {
  const meta = new EmbeddingsMeta(512, 10, dtype("f4"), 100, { model: "example-vit-b16" });
  const p = path.join(dir, "embeddings.fbc");
  const fw = meta.writer(new Writer(p, new ZlibCompressor(3)));
  fw.writeMany(generateFrames(meta.frameByteSize, 200));
  fw.finalize();

  const src = new FileSource(p);
  const r = await Reader.open(src);
  const m = metaFromJsonBytes(r.metadataBytes) as EmbeddingsMeta;
  const fr = m.reader(r);
  console.log(`  type   : ${m.type} v${m.version}`);
  console.log(`  dim    : ${m.embeddingDim}`);
  console.log(`  user   :`, m.userMeta);
  console.log(`  frames : ${fr.frameCount}`);
  const vec = await fr.decode(0) as number[];
  console.log(`  frame0 : [${vec[0].toFixed(4)}, ${vec[1].toFixed(4)}, ...] (len=${vec.length})`);
  src.close();
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "fbc-demo-"));

console.log("=== pixel_video ===");
await demoPixelVideo(dir);

console.log("\n=== point_tracks ===");
await demoPointTracks(dir);

console.log("\n=== embeddings ===");
await demoEmbeddings(dir);

console.log(`\nFiles written to ${dir}`);
