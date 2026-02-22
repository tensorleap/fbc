"""
Tests for the HTTP Range-request server.

Usage::

    pip install vectorfile pytest
    pytest test_http.py -v
"""

from __future__ import annotations

import io
import struct
import threading
import urllib.request
from functools import partial
from http.server import HTTPServer

import pytest

from vectorfile import (
    HEADER_SIZE,
    FOOTER_SIZE,
    FORMAT_VERSION,
    PrimitiveDType,
    Writer,
    ZlibCompressor,
    mask_video_meta,
)

from serve import RangeRequestHandler


def _write_test_file(path):
    meta = mask_video_meta(
        width=16, height=8, fps=30.0,
        dtype=PrimitiveDType("u1"), chunk_frames=4,
    )
    buf = io.BytesIO()
    with Writer(buf, meta, ZlibCompressor(level=1)) as w:
        for i in range(20):
            w.append_frame(bytes([i & 0xFF] * meta.frame_byte_size))
    path.write_bytes(buf.getvalue())


@pytest.fixture()
def http_server(tmp_path):
    file_path = tmp_path / "test.fbc"
    _write_test_file(file_path)

    handler = partial(RangeRequestHandler, directory=str(tmp_path))
    httpd = HTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", tmp_path
    httpd.shutdown()


class TestRangeServer:
    def test_full_download(self, http_server):
        base_url, tmp_path = http_server
        url = f"{base_url}/test.fbc"
        with urllib.request.urlopen(url) as resp:
            data = resp.read()
        assert len(data) > HEADER_SIZE + FOOTER_SIZE
        assert data[:4] == b"FBCF"

    def test_range_header(self, http_server):
        base_url, _ = http_server
        url = f"{base_url}/test.fbc"
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{HEADER_SIZE - 1}"})
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        assert len(data) == HEADER_SIZE
        magic, version = struct.unpack_from("<4sI", data, 0)
        assert magic == b"FBCF"
        assert version == FORMAT_VERSION

    def test_range_footer(self, http_server):
        base_url, tmp_path = http_server
        file_path = tmp_path / "test.fbc"
        file_size = file_path.stat().st_size

        url = f"{base_url}/test.fbc"
        start = file_size - FOOTER_SIZE
        end = file_size - 1
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        assert len(data) == FOOTER_SIZE
        assert data[:4] == b"FBCI"

    def test_range_metadata_then_index(self, http_server):
        """Simulate a remote reader: footer -> metadata -> index -> chunk."""
        base_url, tmp_path = http_server
        file_path = tmp_path / "test.fbc"
        file_size = file_path.stat().st_size
        url = f"{base_url}/test.fbc"

        start = file_size - FOOTER_SIZE
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{file_size - 1}"})
        with urllib.request.urlopen(req) as resp:
            footer = resp.read()

        magic, meta_off, meta_sz, idx_off, idx_sz, _ = struct.unpack("<4sQIQII", footer)
        assert magic == b"FBCI"

        req = urllib.request.Request(
            url, headers={"Range": f"bytes={meta_off}-{meta_off + meta_sz - 1}"}
        )
        with urllib.request.urlopen(req) as resp:
            meta_json = resp.read()
        assert b"schema_type" in meta_json

        req = urllib.request.Request(
            url, headers={"Range": f"bytes={idx_off}-{idx_off + idx_sz - 1}"}
        )
        with urllib.request.urlopen(req) as resp:
            index_data = resp.read()
        assert len(index_data) == idx_sz
