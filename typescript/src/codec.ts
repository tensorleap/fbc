import { deflateSync, inflateSync } from "node:zlib";

// ---------------------------------------------------------------------------
// Interface
// ---------------------------------------------------------------------------

export interface ChunkCompressor {
  compress(data: Buffer): Buffer;
  decompress(data: Buffer): Buffer;
  name(): string;
  compressorId(): number;
}

// ---------------------------------------------------------------------------
// Implementations
// ---------------------------------------------------------------------------

export class NoopCompressor implements ChunkCompressor {
  compress(data: Buffer): Buffer {
    return data;
  }
  decompress(data: Buffer): Buffer {
    return data;
  }
  name(): string {
    return "none";
  }
  compressorId(): number {
    return 0;
  }
}

export class ZlibCompressor implements ChunkCompressor {
  private level: number;

  constructor(level = 6) {
    this.level = level;
  }

  compress(data: Buffer): Buffer {
    return deflateSync(data, { level: this.level });
  }

  decompress(data: Buffer): Buffer {
    return inflateSync(data);
  }

  name(): string {
    return `zlib(level=${this.level})`;
  }

  compressorId(): number {
    return 1;
  }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

type CompressorFactory = () => ChunkCompressor;

const FACTORIES = new Map<number, CompressorFactory>([
  [0, () => new NoopCompressor()],
  [1, () => new ZlibCompressor()],
]);

const ID_TO_NAME = new Map<number, string>([
  [0, "none"],
  [1, "zlib"],
]);

export function compressorForId(id: number): ChunkCompressor {
  const factory = FACTORIES.get(id);
  if (!factory) {
    throw new Error(
      `Unknown compressor_id ${id}. Known IDs: ${[...FACTORIES.keys()].sort()}`,
    );
  }
  return factory();
}

export function compressorForName(name: string): ChunkCompressor {
  for (const [id, n] of ID_TO_NAME) {
    if (n === name) return compressorForId(id);
  }
  throw new Error(
    `Unknown compressor name ${JSON.stringify(name)}. Known: ${[...ID_TO_NAME.values()].sort()}`,
  );
}

export function availableCompressors(): Array<[number, string]> {
  return [...ID_TO_NAME.entries()].sort((a, b) => a[0] - b[0]);
}
