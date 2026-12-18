#!/usr/bin/env python3
"""Build a macOS .icns from pre-rendered PNG icons when iconutil is unavailable or rejects them.

Usage: png_to_icns.py OUT.icns ICONSET_DIR
ICONSET_DIR contains standard icon_<size>x<size>[@2x].png files.
"""
import struct
import sys
from pathlib import Path

CHUNKS = [
    ("icon_16x16.png", "icp4"),
    ("icon_16x16@2x.png", "ic11"),
    ("icon_32x32.png", "icp5"),
    ("icon_32x32@2x.png", "ic12"),
    ("icon_128x128.png", "ic07"),
    ("icon_128x128@2x.png", "ic13"),
    ("icon_256x256.png", "ic08"),
    ("icon_256x256@2x.png", "ic14"),
    ("icon_512x512.png", "ic09"),
    ("icon_512x512@2x.png", "ic10"),
]


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    iconset = Path(sys.argv[2])
    body = bytearray()
    for name, kind in CHUNKS:
        png = iconset / name
        if not png.is_file():
            continue
        data = png.read_bytes()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise SystemExit("not a PNG: %s" % png)
        body += kind.encode("ascii") + struct.pack(">I", 8 + len(data)) + data
    if not body:
        raise SystemExit("no icons found in %s" % iconset)
    out.write_bytes(b"icns" + struct.pack(">I", 8 + len(body)) + bytes(body))
    return 0


if __name__ == "__main__":
    sys.exit(main())
