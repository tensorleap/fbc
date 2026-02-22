from __future__ import annotations

from dataclasses import dataclass

_VALID_CODES = {"u1", "u2", "u4", "i1", "i2", "i4", "f4", "f8"}

_ITEMSIZE = {
    "u1": 1, "i1": 1,
    "u2": 2, "i2": 2,
    "u4": 4, "i4": 4,
    "f4": 4, "f8": 8,
}

_STRUCT_CHAR = {
    "u1": "B", "i1": "b",
    "u2": "H", "i2": "h",
    "u4": "I", "i4": "i",
    "f4": "f", "f8": "d",
}


@dataclass(frozen=True)
class PrimitiveDType:
    """
    NumPy-style dtype code without endianness prefix.
    The container spec mandates LITTLE-ENDIAN for multi-byte values.
    """
    code: str  # "u1","u2","u4","i1","i2","i4","f4","f8"

    def __post_init__(self) -> None:
        if self.code not in _VALID_CODES:
            raise ValueError(f"Unsupported dtype code: {self.code!r}")

    @property
    def itemsize(self) -> int:
        return _ITEMSIZE[self.code]

    @property
    def struct_char(self) -> str:
        """Python struct format character (little-endian assumed)."""
        return _STRUCT_CHAR[self.code]

    @property
    def code_bytes2(self) -> bytes:
        b = self.code.encode("ascii")
        if len(b) != 2:
            raise ValueError("dtype code must be 2 ASCII bytes")
        return b
