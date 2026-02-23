"""
fbc — FBC (Frame Binary Container) format for Python.

Chunked, compressed container for frame-based vector data.

Modules:
  constants   Format-level magic bytes, sizes, version
  dtype       PrimitiveDType (NumPy-style type codes)
  meta        Metadata protocol, built-in types, registry, encode/decode
  codec       Compressor protocol + implementations
  writer      Generic frame/chunk writer
  reader      Generic frame/chunk reader
"""

from .codec import (
    BrotliCompressor,
    ChunkCompressor,
    LZ4Compressor,
    NoopCompressor,
    SnappyCompressor,
    ZlibCompressor,
    ZstdCompressor,
    available_compressors,
    compressor_for_id,
    compressor_for_name,
)
from .constants import (
    FOOTER_MAGIC,
    FOOTER_SIZE,
    FORMAT_VERSION,
    HEADER_MAGIC,
    HEADER_SIZE,
    INDEX_ENTRY_SIZE,
)
from .dtype import PrimitiveDType
from .meta import (
    BoundingBoxesMeta,
    ChunkIndexEntry,
    DepthMapMeta,
    EmbeddingsMeta,
    FrameMetadata,
    FrameReader,
    FrameWriter,
    GenericMeta,
    Metadata,
    OpticalFlowMeta,
    ParsedFooter,
    ParsedHeader,
    PixelVideoMeta,
    PointTracksMeta,
    ScalarSignalsMeta,
    metadata_from_dict,
    metadata_from_json_bytes,
    metadata_to_json_bytes,
    register_metadata,
    registered_types,
)
from .reader import (
    Reader,
    read_footer,
    read_header,
    read_index,
    read_metadata_bytes,
)
from .source import DataSource, DefaultHttpFetcher, FileSource, HttpFetcher, HttpSource
from .writer import Writer

__all__ = [
    # constants
    "HEADER_MAGIC",
    "FOOTER_MAGIC",
    "FORMAT_VERSION",
    "HEADER_SIZE",
    "FOOTER_SIZE",
    "INDEX_ENTRY_SIZE",
    # dtype
    "PrimitiveDType",
    # metadata protocol + registry
    "Metadata",
    "FrameMetadata",
    "register_metadata",
    "registered_types",
    "metadata_from_dict",
    "metadata_to_json_bytes",
    "metadata_from_json_bytes",
    # built-in metadata types
    "PixelVideoMeta",
    "DepthMapMeta",
    "OpticalFlowMeta",
    "PointTracksMeta",
    "EmbeddingsMeta",
    "BoundingBoxesMeta",
    "ScalarSignalsMeta",
    "GenericMeta",
    # structural types
    "ChunkIndexEntry",
    "ParsedHeader",
    "ParsedFooter",
    "FrameReader",
    "FrameWriter",
    # codec
    "ChunkCompressor",
    "NoopCompressor",
    "ZlibCompressor",
    "ZstdCompressor",
    "LZ4Compressor",
    "SnappyCompressor",
    "BrotliCompressor",
    "compressor_for_id",
    "compressor_for_name",
    "available_compressors",
    # data sources
    "DataSource",
    "FileSource",
    "HttpFetcher",
    "DefaultHttpFetcher",
    "HttpSource",
    # writer / reader
    "Writer",
    "Reader",
    "read_header",
    "read_footer",
    "read_index",
    "read_metadata_bytes",
]
