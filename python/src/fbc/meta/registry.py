"""Metadata type registry and JSON deserialisation."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Type

from .base import GenericMeta, Metadata


_REGISTRY: Dict[str, Type[Metadata]] = {}


def register_metadata(type_name: str) -> Callable[[Type[Metadata]], Type[Metadata]]:
    """Class decorator: ``@register_metadata("my_type")``."""
    def _decorator(cls: Type[Metadata]) -> Type[Metadata]:
        _REGISTRY[type_name] = cls
        return cls
    return _decorator


def metadata_from_dict(d: Dict[str, Any]) -> Metadata:
    """Instantiate the right Metadata subclass from a JSON-derived dict."""
    type_name = d.get("type", "")
    cls = _REGISTRY.get(type_name)
    if cls is None:
        return GenericMeta.from_dict(d)
    return cls.from_dict(d)


def metadata_from_json_bytes(data: bytes) -> Metadata:
    return metadata_from_dict(json.loads(data))


def registered_types() -> List[str]:
    """Return all registered type names."""
    return sorted(_REGISTRY.keys())
