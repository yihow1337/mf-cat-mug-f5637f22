#!/usr/bin/env python3
"""Entry point for the make.fun bounty.

The competition harness runs this file and reads the single image it writes
to ``$MAKEFUN_OUTPUT_DIR/entry.png`` (falling back to ``/output``).  The
picture itself is produced ahead of time by ``tools/render.py`` (which uses
Pillow + numpy) and committed to the repository as ``entry.png`` next to
this file, so that the submission is byte-for-byte identical on every run
and depends only on the Python 3 standard library at run time.

This script therefore just copies that committed PNG into the output
directory, verifying it is a well-formed 1024x1024 PNG of at most 1 MiB on
the way through.
"""

from __future__ import annotations

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "entry.png")
MAX_BYTES = 1024 * 1024


def output_dir() -> str:
    d = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(d, exist_ok=True)
    return d


def png_dimensions(data: bytes):
    """Return (width, height) from a PNG's IHDR, or None if not a PNG."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if data[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def main() -> int:
    with open(SOURCE, "rb") as fh:
        data = fh.read()

    dims = png_dimensions(data)
    if dims is None:
        raise SystemExit("entry.png is not a valid PNG")
    if dims != (1024, 1024):
        raise SystemExit(f"entry.png must be 1024x1024, got {dims[0]}x{dims[1]}")
    if len(data) > MAX_BYTES:
        raise SystemExit(f"entry.png is {len(data)} bytes, over the 1 MiB limit")

    dest = os.path.join(output_dir(), "entry.png")
    with open(dest, "wb") as fh:
        fh.write(data)

    print(f"wrote {dest} ({dims[0]}x{dims[1]}, {len(data)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
