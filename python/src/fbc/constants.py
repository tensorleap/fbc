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
  12 : 4   chunk_count      u32  (patched at finalize)
  16 : 48  reserved         (0)

Chunk blob:
  Compressed bytes of a chunk payload.
  Chunk payload (uncompressed):
    frame0_raw ‖ frame1_raw ‖ … ‖ frameK_raw
    where each frame is exactly frame_byte_size bytes.

Metadata section:
  UTF-8 JSON blob describing the semantic schema.

Index table:
  chunk_count × 24-byte entries (byte-level only):
    0  : 8  byte_offset       u64   (offset of chunk blob in file)
    8  : 4  compressed_size   u32
    12 : 4  uncompressed_size u32
    16 : 8  reserved          u64 (0)

  Frame → chunk mapping is derived from the header:
    chunk_idx   = frame_idx // chunk_frames
    local_frame = frame_idx %  chunk_frames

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
INDEX_ENTRY_SIZE = 24
