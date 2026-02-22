/**
 * FBC (Frame Binary Container) — format constants.
 *
 * Layout:
 *   [Header 64B] [Chunk blobs…] [Metadata JSON] [Index table] [Footer 32B]
 *
 * All multi-byte integers are LITTLE-ENDIAN.
 */

export const HEADER_MAGIC = Buffer.from("FBCF", "ascii");
export const FOOTER_MAGIC = Buffer.from("FBCI", "ascii");
export const FORMAT_VERSION = 2;

export const HEADER_SIZE = 64;
export const FOOTER_SIZE = 32;
export const INDEX_ENTRY_SIZE = 32;
