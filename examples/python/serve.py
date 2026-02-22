"""
HTTP server that serves FBC (.fbc) files with Range-request support.

Usage::

    python serve.py ./data --port 8080
"""

from __future__ import annotations

import argparse
import os
import sys
from functools import partial
from http import HTTPStatus
from http.server import HTTPServer, SimpleHTTPRequestHandler
from typing import Optional


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with Accept-Ranges / Range support."""

    def send_head(self) -> Optional[os.stat_result]:  # type: ignore[override]
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()  # type: ignore[return-value]

        try:
            f = open(path, "rb")  # noqa: SIM115
        except OSError:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return None

        try:
            fs = os.fstat(f.fileno())
            file_size = fs.st_size

            range_header = self.headers.get("Range")
            if range_header is None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", self._guess_type(path))
                self.send_header("Content-Length", str(file_size))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                return f  # type: ignore[return-value]

            try:
                unit, ranges = range_header.split("=", 1)
                assert unit.strip() == "bytes"
                start_str, end_str = ranges.split("-", 1)
                start = int(start_str) if start_str else 0
                end = int(end_str) if end_str else file_size - 1
            except Exception:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                f.close()
                return None

            if start >= file_size or end >= file_size or start > end:
                self.send_error(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                f.close()
                return None

            length = end - start + 1
            f.seek(start)
            data = f.read(length)
            f.close()

            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", self._guess_type(path))
            self.send_header("Content-Length", str(length))
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(data)
            return None  # type: ignore[return-value]

        except Exception:
            f.close()
            raise

    def _guess_type(self, path: str) -> str:
        if path.endswith(".fbc"):
            return "application/octet-stream"
        return self.guess_type(path)

    def log_message(self, format: str, *args: object) -> None:
        range_hdr = self.headers.get("Range", "-")
        sys.stderr.write(
            f"[fbc-serve] {self.address_string()} "
            f"{format % args}  Range: {range_hdr}\n"
        )


def run_server(directory: str, port: int = 8080, bind: str = "127.0.0.1") -> None:
    handler = partial(RangeRequestHandler, directory=directory)
    httpd = HTTPServer((bind, port), handler)
    print(f"Serving {directory!r} on http://{bind}:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve FBC files over HTTP with Range support")
    parser.add_argument("directory", nargs="?", default=".", help="Directory to serve")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--bind", default="127.0.0.1")
    args = parser.parse_args()
    run_server(args.directory, args.port, args.bind)
