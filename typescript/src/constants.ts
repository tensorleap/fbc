/**
 * FBC (Frame Binary Container) — format constants.
 *
 * Layout:
 *   [Header 64B] [Chunk blobs…] [Metadata JSON] [Index table] [Footer 32B]
 *
 * All multi-byte integers are LITTLE-ENDIAN.
 */

/** ASCII "FBCF" */
export const HEADER_MAGIC = new Uint8Array([0x46, 0x42, 0x43, 0x46]);

/** ASCII "FBCI" */
export const FOOTER_MAGIC = new Uint8Array([0x46, 0x42, 0x43, 0x49]);

export const FORMAT_VERSION = 2;

export const HEADER_SIZE = 64;
export const FOOTER_SIZE = 32;
export const INDEX_ENTRY_SIZE = 32;

/** Compare two byte arrays for equality. */
export function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

/** Create a DataView over a Uint8Array, respecting its byteOffset. */
export function viewOf(arr: Uint8Array): DataView {
  return new DataView(arr.buffer, arr.byteOffset, arr.byteLength);
}

/** Concatenate multiple Uint8Arrays. */
export function concatBytes(arrays: Uint8Array[], totalLength?: number): Uint8Array {
  const len = totalLength ?? arrays.reduce((s, a) => s + a.length, 0);
  const result = new Uint8Array(len);
  let offset = 0;
  for (const arr of arrays) {
    result.set(arr, offset);
    offset += arr.length;
  }
  return result;
}
