#!/usr/bin/env python3
"""Patch freshly translated game C for the preserved native ARM64 replacements.

The preserved MT8NativeFast.c / MT8EngineOverrides.c implementations replace a small set of hot or
engine-hub guest functions. Their original translated bodies must be renamed to mt8_orig_F_<addr> so
the wrappers can call them as a selectable fallback. This runs after `make gen` and before the C build.
"""
import argparse
import re
import sys
from pathlib import Path

HUB_FUNCS = ["F_140b68ad0", "F_140b69390", "F_140b69c80", "F_140b6a500", "F_140b6df30"]
FAST_FUNCS = ["F_14217fe50", "F_14217eb10", "F_1424b8270", "F_140c088e0"]
# Mac Tech 8 native expansion: localized-text resolver + upscaler dropdown filter overrides.
LOCALE_FUNCS = ["F_1421d7060", "F_141f796b0", "F_140c4c3e0", "F_142801ec0", "F_141f700d0", "F_140bff6a0", "F_140b18b00", "F_141d4bab0"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gen_dir", type=Path)
    args = parser.parse_args()
    gen_dir = args.gen_dir
    files = sorted(gen_dir.glob("code_*.c"))
    if not files:
        raise SystemExit("no generated code_*.c files in %s; run `make gen` first" % gen_dir)
    targets = HUB_FUNCS + FAST_FUNCS + LOCALE_FUNCS
    found = {}
    for path in files:
        text = path.read_text()
        changed = False
        for name in targets:
            original = "void %s(CPU *c) {" % name
            renamed = "void mt8_orig_%s(CPU *c) {" % name
            if renamed in text:
                found.setdefault(name, []).append((path.name, True))
                continue
            count = text.count(original)
            if count > 1:
                raise SystemExit("%s: %s is defined %d times" % (path, name, count))
            if count == 1:
                text = text.replace(original, renamed, 1)
                changed = True
                found.setdefault(name, []).append((path.name, False))
        if changed:
            path.write_text(text)
    missing = [name for name in targets if name not in found]
    if missing:
        raise SystemExit("generated code is missing required override targets: %s" % ", ".join(missing))
    for name in targets:
        entries = found[name]
        if len(entries) != 1:
            raise SystemExit("%s: expected one definition, found %s" % (name, entries))
    print("prepared %d engine override targets across %d generated files" % (len(targets), len(files)))


if __name__ == "__main__":
    sys.exit(main())
