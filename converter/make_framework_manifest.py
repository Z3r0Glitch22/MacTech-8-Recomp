#!/usr/bin/env python3
"""Generate the embedded framework revision/resource manifest during converter packaging.

The manifest records the converter version/build, the framework source revision and describe string, and a
SHA-256/size entry for every staged resource file (or symlink target). Swift uses this manifest to validate the
embedded framework, detect stale or incomplete workspace installs, and refresh them atomically.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


MANIFEST_NAME = "framework-manifest.json"
SCHEMA_VERSION = 1
REQUIRED_RESOURCES = [
    "win64/win64.mk",
    "win64/runtime/native/renderer/MT8NativeGuest.m",
    "profiles/doom-the-dark-ages/scripts/build.sh",
    "profiles/doom-the-dark-ages/scripts/capture_shaders.py",
    "profiles/doom-the-dark-ages/scripts/build_shaders.py",
    "profiles/doom-the-dark-ages/scripts/prepare_generated.py",
    "profiles/doom-the-dark-ages/src/game.c",
    "profiles/doom-the-dark-ages/vendor/libMoltenVK.1.4.3.dylib",
    "tools/mt8_guest_shaders.py",
    "tools/mt8_guest_rt_shaders.py",
    "tools/spirv_cross_metal4rt",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_value(repo, args, fallback):
    try:
        out = subprocess.check_output(["git", "-C", str(repo)] + args, stderr=subprocess.DEVNULL, timeout=10)
        value = out.decode("utf-8", "replace").strip()
        return value or fallback
    except Exception:
        return fallback


def collect_resources(framework):
    framework = Path(framework)
    resources = []
    for root, dirs, files in os.walk(str(framework)):
        dirs[:] = sorted(d for d in dirs if d not in ("__pycache__", ".git"))
        for name in sorted(files + [d for d in dirs if os.path.islink(os.path.join(root, d))]):
            full = Path(root) / name
            rel = full.relative_to(framework).as_posix()
            if rel == MANIFEST_NAME or name == ".DS_Store" or name.endswith(".pyc"):
                continue
            if full.is_symlink():
                resources.append({"path": rel, "type": "symlink", "target": os.readlink(str(full))})
            elif full.is_file():
                resources.append({
                    "path": rel,
                    "type": "file",
                    "size": full.stat().st_size,
                    "sha256": sha256_file(full),
                })
    resources.sort(key=lambda item: item["path"])
    return resources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--converter-version", required=True)
    parser.add_argument("--converter-build", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    framework = args.framework.resolve()
    repo = args.repo.resolve()
    output = args.output or (framework / MANIFEST_NAME)
    resources = collect_resources(framework)
    by_path = {item["path"]: item for item in resources}
    missing_required = [item for item in REQUIRED_RESOURCES if item not in by_path]
    if missing_required:
        raise SystemExit("framework manifest: missing required resource(s): %s" % ", ".join(missing_required))
    for required in REQUIRED_RESOURCES:
        if by_path[required].get("type") != "file":
            raise SystemExit("framework manifest: required resource %s is not a regular file" % required)

    revision = git_value(repo, ["rev-parse", "HEAD"], os.environ.get("MT8_FRAMEWORK_REVISION", "unknown"))
    describe = git_value(repo, ["describe", "--always", "--dirty", "--tags"], revision)
    status = git_value(repo, ["status", "--porcelain", "--untracked-files=no"], "")
    dirty = bool(status.strip()) or describe.endswith("-dirty")
    tree_sha = hashlib.sha256(
        json.dumps(resources, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    build_identifier = "%s+build.%s-%s-%s%s" % (
        args.converter_version, args.converter_build, revision[:12], tree_sha[:12], "-dirty" if dirty else ""
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "converter_version": args.converter_version,
        "converter_build": args.converter_build,
        "framework_source_revision": revision,
        "framework_source_describe": describe,
        "framework_source_dirty": bool(dirty),
        "framework_build_identifier": build_identifier,
        "resource_tree_sha256": tree_sha,
        "required_resources": REQUIRED_RESOURCES,
        "resource_count": len(resources),
        "resources": resources,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".tmp-%d" % os.getpid())
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    os.replace(str(tmp), str(output))
    print("framework manifest: %s resources, revision %s, build %s" %
          (len(resources), revision[:12], build_identifier))


if __name__ == "__main__":
    main()
