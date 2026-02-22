"""
Shared constants for the FBC (Frame Binary Container) format.

FILE FORMAT: "FBCF" (v2)

All multi-byte integers are LITTLE-ENDIAN.

Layout:
  [Header  (fixed 64 bytes)]
  [Chunk data blobs …]
  [Metadata section  (variable-length JSON)]
  [Index table       (variable)]
  [Footer  (fixed 32 bytes)]

Header (64 bytes):
  0  : 4   magic            b"FBCF"
  4  : 4   version          u32  (2)
  8  : 4   compressor_id    u32  (0=none, 1=zlib, 2=zstd, 3=lz4, 4=snappy, 5=brotli)
  12 : 4   frame_count      u32  (patched at finalize)
  16 : 4   chunk_count      u32  (patched at finalize)
  20 : 4   chunk_frames     u32  (max frames per chunk)
  24 : 4   frame_byte_size  u32  (raw bytes per frame)
  28 : 36  reserved         (0)

Chunk blob:
  Compressed bytes of a chunk payload.
  Chunk payload (uncompressed):
    frame0_raw ‖ frame1_raw ‖ … ‖ frameK_raw
    where each frame is exactly frame_byte_size bytes.

Metadata section:
  UTF-8 JSON blob describing the semantic schema.
  Contains schema_type, schema_version, dtype, dimensions,
  user-defined fields, and arbitrary user_meta.

Index table:
  chunk_count × 32-byte entries:
    0  : 4  start_frame       u32
    4  : 4  frame_count       u32
    8  : 8  byte_offset       u64   (offset of chunk blob in file)
    16 : 4  compressed_size   u32
    20 : 4  uncompressed_size u32
    24 : 8  reserved          u64 (0)

Footer (32 bytes):
  0  : 4   magic             b"FBCI"
  4  : 8   metadata_offset   u64
  12 : 4   metadata_size     u32
  16 : 8   index_offset      u64
  24 : 4   index_size        u32
  28 : 4   reserved          u32 (0)
"""

HEADER_MAGIC = b"FBCF"
FOOTER_MAGIC = b"FBCI"
FORMAT_VERSION = 2

HEADER_SIZE = 64
FOOTER_SIZE = 32
INDEX_ENTRY_SIZE = 32
