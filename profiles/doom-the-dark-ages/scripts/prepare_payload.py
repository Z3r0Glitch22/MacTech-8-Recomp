#!/usr/bin/env python3
"""Turn the dumped Steam DRM payload into a translated local module and its adoption glue.

Steps (all local, from the user's own installation):
  1. Unrelocate/restore the dumped mapped PE into build/payload_pe.dll at its translation base 0x170000000.
  2. Translate it with the preserved MT8 translator into payload_lift/ as module "steamdrmp".
  3. Generate PayloadAdopt.c (preferred address reservation + adoption hook) and payload.mk for the build.
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

PAYLOAD_BASE = 0x170000000


def make_pe(dump_path, output_path):
    data = bytearray(dump_path.read_bytes())
    if len(data) < 0x100 or data[:2] != b"MZ":
        raise SystemExit("payload dump is not a PE image")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe:pe + 4] != b"PE\0\0":
        raise SystemExit("payload dump has no PE header")
    sections = struct.unpack_from("<H", data, pe + 6)[0]
    optional_size = struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    magic = struct.unpack_from("<H", data, optional)[0]
    if magic == 0x20B:
        dump_base = struct.unpack_from("<Q", data, optional + 24)[0]
        header_offset = 0x3C
        imagebase_offset = 0x18
    elif magic == 0x10B:
        dump_base = struct.unpack_from("<I", data, optional + 28)[0]
        header_offset = 0x3C
        imagebase_offset = 0x1C
    else:
        raise SystemExit("payload dump has an unknown PE optional header magic 0x%x" % magic)
    if dump_base != PAYLOAD_BASE:
        delta = dump_base - PAYLOAD_BASE
        struct.pack_into("<Q" if magic == 0x20B else "<I", data, optional + imagebase_offset, PAYLOAD_BASE)
        dirs = optional + (112 if magic == 0x20B else 96)
        reloc_rva, reloc_size = struct.unpack_from("<II", data, dirs + 8 * 5)
        pos = reloc_rva
        undone = 0
        while pos < reloc_rva + reloc_size:
            page, block_size = struct.unpack_from("<II", data, pos)
            if block_size < 8:
                break
            for k in range(8, block_size, 2):
                entry = struct.unpack_from("<H", data, pos + k)[0]
                kind, offset = entry >> 12, entry & 0xFFF
                if kind == 10:
                    address = page + offset
                    value = struct.unpack_from("<Q", data, address)[0]
                    struct.pack_into("<Q", data, address, (value - delta) & 0xFFFFFFFFFFFFFFFF)
                    undone += 1
                elif kind == 3:
                    address = page + offset
                    value = struct.unpack_from("<I", data, address)[0]
                    struct.pack_into("<I", data, address, (value - delta) & 0xFFFFFFFF)
                    undone += 1
            pos += block_size
        # Restore the import address table from the import name table.
        import_rva, import_size = struct.unpack_from("<II", data, dirs + 8 * 1)
        pos = import_rva
        while True:
            ilt, timestamp, forwarder, name_rva, iat = struct.unpack_from("<IIIII", data, pos)
            if not name_rva:
                break
            source = ilt or iat
            k = 0
            while struct.unpack_from("<Q", data, source + 8 * k)[0]:
                struct.pack_into("<Q", data, iat + 8 * k, struct.unpack_from("<Q", data, source + 8 * k)[0])
                k += 1
            pos += 20
        print("payload: unrelocated dump at 0x%x (%d relocations undone)" % (dump_base, undone))
    section_table = optional + optional_size
    for i in range(sections):
        entry = section_table + 40 * i
        virtual_size, virtual_address = struct.unpack_from("<II", data, entry + 8)
        struct.pack_into("<II", data, entry + 16, (virtual_size + 0xFFF) & ~0xFFF, virtual_address)
    output_path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--jobs", default=os.environ.get("MT8_JOBS", "4"))
    args = parser.parse_args()

    project = args.project.resolve()
    framework = args.framework.resolve()
    dump_path = args.dump.resolve()
    build = project / "build"
    logs = build / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pe_path = build / "payload_pe.dll"
    make_pe(dump_path, pe_path)

    lift_dir = project / "payload_lift"
    if lift_dir.exists():
        shutil.rmtree(lift_dir)
    translator = framework / "win64" / "tools" / "mt8" / "recomp64.py"
    if not translator.is_file():
        raise SystemExit("translator not found: %s" % translator)
    env = os.environ.copy()
    env["MT8_JOBS"] = str(args.jobs)
    log_path = logs / "payload-translate.log"
    with log_path.open("w") as log:
        result = subprocess.run([args.python, str(translator), str(pe_path), str(lift_dir),
                                 "--module", "steamdrmp"], cwd=str(project), env=env, stdout=log,
                                stderr=subprocess.STDOUT)
    if result.returncode != 0 or not (lift_dir / "tables.c").is_file():
        sys.stderr.write(log_path.read_text(errors="replace")[-4000:])
        raise SystemExit("Steam DRM payload translation failed (see %s)" % log_path)
    print("payload: translated Steam DRM payload module (steamdrmp)")

    adopt = project / "PayloadAdopt.c"
    result = subprocess.run([args.python, str(project / "scripts" / "gen_payload_adopt.py"), str(pe_path), str(adopt)])
    if result.returncode != 0 or not adopt.is_file():
        raise SystemExit("PayloadAdopt.c generation failed")
    code_files = sorted(p.name for p in lift_dir.glob("code_*.c"))
    if not code_files:
        raise SystemExit("payload translation produced no code files")
    sources = ["PayloadAdopt.c"] + ["payload_lift/" + name for name in code_files] + ["payload_lift/tables.c"]
    (project / "payload.mk").write_text("GAME_SRC += " + " ".join(sources) + "\n")
    print("payload: generated PayloadAdopt.c, payload.mk (%d translated chunks)" % len(code_files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
