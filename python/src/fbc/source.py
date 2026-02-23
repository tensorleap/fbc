"""
Data-source abstraction for the FBC reader.

A :class:`DataSource` provides positional reads over a byte stream —
local file, HTTP range requests, in-memory buffer, etc.  The
:class:`Reader` operates exclusively through this interface.
"""

from __future__ import annotations

import io
import urllib.request
from typing import BinaryIO, Optional, Protocol, runtime_checkable


@runtime_checkable
class DataSource(Protocol):
    """Minimal byte-oriented random-read interface."""

    def read_at(self, offset: int, size: int) -> bytes:
        """Read *size* bytes starting at *offset*."""
        ...

    def file_size(self) -> int:
        """Total size of the underlying data in bytes."""
        ...


@runtime_checkable
class HttpFetcher(Protocol):
    """Pluggable HTTP backend for :class:`HttpSource`.

    Implement this to use a custom HTTP client (e.g. ``requests``,
    authenticated sessions, retry wrappers).
    """

    def fetch_range(self, url: str, offset: int, size: int) -> bytes:
        """Fetch *size* bytes starting at *offset* via an HTTP Range request."""
        ...

    def fetch_size(self, url: str) -> int:
        """Return the total file size (typically via a HEAD request)."""
        ...


class DefaultHttpFetcher:
    """Default :class:`HttpFetcher` using :mod:`urllib.request` (stdlib)."""

    def fetch_range(self, url: str, offset: int, size: int) -> bytes:
        req = urllib.request.Request(
            url, headers={"Range": f"bytes={offset}-{offset + size - 1}"}
        )
        with urllib.request.urlopen(req) as resp:
            return resp.read()

    def fetch_size(self, url: str) -> int:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req) as resp:
            cl = resp.headers.get("Content-Length")
            if cl is None:
                raise ValueError("Cannot determine file size (no Content-Length)")
            return int(cl)


class FileSource:
    """DataSource backed by a seekable :class:`~typing.BinaryIO` stream."""

    def __init__(self, fp: BinaryIO) -> None:
        self._fp = fp

    def read_at(self, offset: int, size: int) -> bytes:
        self._fp.seek(offset, io.SEEK_SET)
        return self._fp.read(size)

    def file_size(self) -> int:
        cur = self._fp.tell()
        self._fp.seek(0, io.SEEK_END)
        sz = self._fp.tell()
        self._fp.seek(cur, io.SEEK_SET)
        return sz


class HttpSource:
    """DataSource backed by HTTP range requests.

    Accepts an optional :class:`HttpFetcher` to allow custom HTTP
    implementations.  Falls back to :class:`DefaultHttpFetcher` (urllib).
    """

    def __init__(self, url: str, fetcher: Optional[HttpFetcher] = None) -> None:
        self._url = url
        self._fetcher: HttpFetcher = fetcher or DefaultHttpFetcher()
        self._file_size: Optional[int] = None

    def read_at(self, offset: int, size: int) -> bytes:
        return self._fetcher.fetch_range(self._url, offset, size)

    def file_size(self) -> int:
        if self._file_size is None:
            self._file_size = self._fetcher.fetch_size(self._url)
        return self._file_size
