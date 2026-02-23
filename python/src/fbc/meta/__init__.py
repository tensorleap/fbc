"""
Metadata system for the FBC (Frame Binary Container) format.

Submodules:
  base       — Metadata, FrameMetadata, FrameWriter, FrameReader, GenericMeta
  registry   — register_metadata, metadata_from_dict, metadata_from_json_bytes
  builtins   — PixelVideoMeta, DepthMapMeta, …

Container-level types (ChunkIndexEntry, ParsedHeader, ParsedFooter) live
in ``fbc.types`` and are re-exported here for convenience.
"""

from ..types import (
    ChunkIndexEntry,
    ParsedFooter,
)
from .base import (
    FrameMetadata,
    FrameReader,
    FrameWriter,
    GenericMeta,
    Metadata,
    metadata_to_json_bytes,
)
from .registry import (
    metadata_from_dict,
    metadata_from_json_bytes,
    register_metadata,
    registered_types,
)

# Import builtins so the @register_metadata decorators execute
from .builtins import (
    BoundingBoxesMeta,
    DepthMapMeta,
    EmbeddingsMeta,
    OpticalFlowMeta,
    PixelVideoMeta,
    PointTracksMeta,
    ScalarSignalsMeta,
)

__all__ = [
    # types
    "ChunkIndexEntry",
    "ParsedFooter",
    # base
    "Metadata",
    "FrameMetadata",
    "FrameWriter",
    "FrameReader",
    "GenericMeta",
    "metadata_to_json_bytes",
    # registry
    "register_metadata",
    "registered_types",
    "metadata_from_dict",
    "metadata_from_json_bytes",
    # builtins
    "PixelVideoMeta",
    "DepthMapMeta",
    "OpticalFlowMeta",
    "PointTracksMeta",
    "EmbeddingsMeta",
    "BoundingBoxesMeta",
    "ScalarSignalsMeta",
]
