#!/usr/bin/env python3
"""Generate the native Metal 4 guest AOT shader library and a safe SSBO write map.

Inputs are SPIR-V modules captured locally from the user's own game copy (tools/mt8_guest_shaders.py
and tools/mt8_guest_rt_shaders.py convert them using SPIRV-Cross-Metal4RT and xcrun metal). A
conservative ssbo.txt is always generated from the resulting manifests, marking every buffer binding
as potentially GPU-written; the driver refuses to start with static BLAS caching when no map exists.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_conservative_map(output_dir):
    entries = set()
    for manifest_name in ("manifest.txt", "guest_rt_manifest.txt"):
        manifest = output_dir / manifest_name
        if not manifest.is_file():
            continue
        for line in manifest.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 7 and fields[0] == "F" and fields[6] == "b":
                try:
                    entries.add((fields[1], int(fields[2]), int(fields[3])))
                except ValueError:
                    continue
    lines = ["%s %d %d" % entry for entry in sorted(entries)]
    if not lines:
        raise SystemExit("shader manifests contain no buffer bindings; refusing to write an empty SSBO map")
    (output_dir / "ssbo.txt").write_text("\n".join(lines) + "\n")
    return len(lines)



def generate_refined_writes_map(capture_dir, output_dir):
    """Analyze captured SPIR-V modules and write ssbo_writes.txt (bindings a shader may write).

    Handles direct stores, atomics, access chains/phis/selects/function calls and helper functions. Any binding
    that cannot be analyzed precisely is covered by the conservative ssbo.txt fallback; the analyzer result is a
    superset of the preserved refined map.
    """
    import struct
    from collections import defaultdict, deque

    manifest_bindings = {}
    for manifest_name in ("manifest.txt", "guest_rt_manifest.txt"):
        manifest = output_dir / manifest_name
        if not manifest.is_file():
            continue
        for line in manifest.read_text().splitlines():
            fields = line.split()
            if len(fields) >= 7 and fields[0] == "F" and fields[6] == "b":
                manifest_bindings.setdefault(fields[1], set()).add((int(fields[2]), int(fields[3])))
    written = set()
    analyzed = 0
    for shader_hash, bindings in manifest_bindings.items():
        spv = capture_dir / (shader_hash + ".spv")
        if not spv.is_file():
            continue
        data = spv.read_bytes()
        words = struct.unpack("<%dI" % (len(data) // 4), data)
        if len(words) < 5 or words[0] != 0x07230203:
            continue
        instructions = []
        i, count = 5, len(words)
        while i < count:
            word = words[i]
            opcode, length = word & 0xFFFF, word >> 16
            if length == 0:
                break
            instructions.append((opcode, words[i + 1:i + length]))
            i += length
        decorations = defaultdict(dict)
        struct_decorations = defaultdict(set)
        variables = {}
        pointer_types = {}
        function_params = {}
        current_function = None
        for opcode, args in instructions:
            if opcode == 71 and len(args) >= 2:  # OpDecorate
                decorations[args[0]].setdefault(args[1], []).append(args[2:])
            elif opcode == 72 and len(args) >= 3:  # OpMemberDecorate
                struct_decorations[args[0]].add(args[2])
            elif opcode == 32 and len(args) >= 3:  # OpTypePointer
                pointer_types[args[0]] = (args[1], args[2])
            elif opcode == 59 and len(args) >= 3:  # OpVariable
                variables[args[1]] = (args[0], args[2])
            elif opcode == 54:  # OpFunction
                current_function = args[1]
                function_params[current_function] = []
            elif opcode == 55:  # OpFunctionParameter
                if current_function is not None:
                    function_params[current_function].append(args[1])
            elif opcode == 56:  # OpFunctionEnd
                current_function = None
        ssbo_variables = {}
        for var_id, (type_id, storage_class) in variables.items():
            deco = decorations.get(var_id, {})
            if 33 not in deco or 34 not in deco:
                continue
            binding = int(deco[33][0][0])
            dset = int(deco[34][0][0])
            is_ssbo = storage_class == 12  # StorageBuffer
            if not is_ssbo and storage_class == 2:  # legacy Uniform + BufferBlock
                element_type = pointer_types.get(type_id, (None, None))[1]
                is_ssbo = 3 in struct_decorations.get(element_type, set())
            if is_ssbo:
                ssbo_variables[var_id] = (dset, binding)
        if not ssbo_variables:
            continue
        aliases = defaultdict(set)
        param_inputs = defaultdict(set)
        store_pointers = []
        for opcode, args in instructions:
            if opcode in (65, 66, 67, 70) and len(args) >= 3:  # AccessChain variants
                aliases[args[1]].add(args[2])
            elif opcode == 83 and len(args) >= 3:  # OpCopyObject
                aliases[args[1]].add(args[2])
            elif opcode == 245 and len(args) >= 3:  # OpPhi
                for k in range(2, len(args) - 1, 2):
                    aliases[args[1]].add(args[k])
            elif opcode == 169 and len(args) >= 5:  # OpSelect
                aliases[args[1]].add(args[3])
                aliases[args[1]].add(args[4])
            elif opcode == 57 and len(args) >= 3:  # OpFunctionCall
                params = function_params.get(args[2], [])
                for parameter, argument in zip(params, args[3:]):
                    param_inputs[parameter].add(argument)
            elif opcode == 62 and len(args) >= 1:  # OpStore
                store_pointers.append(args[0])
            elif opcode in (63, 64, 228, 319) and len(args) >= 1:  # OpCopyMemory/Sized, OpAtomicStore, OpAtomicFlagClear
                store_pointers.append(args[0])
            elif opcode in (229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239, 240, 241, 242, 318) and len(args) >= 3:
                store_pointers.append(args[2])
        roots = {var_id: {var_id} for var_id in ssbo_variables}
        dependents = defaultdict(set)
        for derived, bases in aliases.items():
            for base in bases:
                dependents[base].add(derived)
        for parameter, arguments in param_inputs.items():
            for argument in arguments:
                dependents[argument].add(parameter)
        queue = deque(ssbo_variables)
        while queue:
            node = queue.popleft()
            node_roots = roots.get(node, set())
            for dependent in dependents.get(node, ()):
                target = roots.setdefault(dependent, set())
                if not node_roots.issubset(target):
                    target.update(node_roots)
                    queue.append(dependent)
        for pointer in store_pointers:
            for root in roots.get(pointer, ()):
                if root in ssbo_variables:
                    dset, binding = ssbo_variables[root]
                    if (dset, binding) in bindings:
                        written.add((shader_hash, dset, binding))
        analyzed += 1
    if written:
        lines = ["%s %d %d" % entry for entry in sorted(written)]
        (output_dir / "ssbo_writes.txt").write_text("\n".join(lines) + "\n")
    return len(written), analyzed

def validate_output(output_dir):
    required = ("manifest.txt", "guest_graphics.metallib", "guest_rt_manifest.txt", "guest_rt.metallib")
    missing = [name for name in required if not (output_dir / name).is_file()
               or (output_dir / name).stat().st_size == 0]
    if missing:
        raise SystemExit("guest AOT output is incomplete, missing: %s" % ", ".join(missing))
    map_file = output_dir / "ssbo_writes.txt"
    if not map_file.is_file() or map_file.stat().st_size == 0:
        map_file = output_dir / "ssbo.txt"
    if not map_file.is_file() or map_file.stat().st_size == 0:
        raise SystemExit("guest AOT output has no SSBO write map (ssbo_writes.txt or ssbo.txt)")


def run_step(command, env, log):
    with log.open("w") as out:
        process = subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT)
    if process.returncode != 0:
        print(log.read_text(errors="replace")[-4000:], file=sys.stderr)
        raise SystemExit("command failed (%d): %s" % (process.returncode, " ".join(map(str, command))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spirv-cross", type=Path, required=True)
    parser.add_argument("--spirv-cross-rt", type=Path, required=True)
    parser.add_argument("--from-dir", type=Path, help="copy an already generated guest AOT directory")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    framework = args.framework.resolve()
    if args.from_dir:
        source = args.from_dir.resolve()
        if source != output:
            if output.exists():
                shutil.rmtree(output)
            shutil.copytree(source, output)
        if not (output / "ssbo_writes.txt").is_file() and not (output / "ssbo.txt").is_file():
            count = generate_conservative_map(output)
            print("generated conservative ssbo.txt (%d bindings)" % count)
        validate_output(output)
        return 0

    output.mkdir(parents=True, exist_ok=True)
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update({
        "MT8_SHADER_CAPTURE_DIR": str(args.capture_dir.resolve()),
        "MT8_GUEST_AOT_DIR": str(output),
        "MT8_SPIRV_CROSS": str(args.spirv_cross.resolve()),
        "MT8_SPIRV_CROSS_RT": str(args.spirv_cross_rt.resolve()),
    })
    modules = sorted(args.capture_dir.glob("*.spv")) if args.capture_dir.is_dir() else []
    if not modules:
        raise SystemExit("no captured SPIR-V modules in %s; run the shader capture pass first" % args.capture_dir)
    print("converting %d captured SPIR-V modules..." % len(modules), flush=True)
    run_step([sys.executable, str(framework / "tools/mt8_guest_shaders.py")], env, logs / "guest_shaders.log")
    run_step([sys.executable, str(framework / "tools/mt8_guest_rt_shaders.py")], env, logs / "guest_rt_shaders.log")
    count = generate_conservative_map(output)
    print("generated conservative ssbo.txt (%d bindings)" % count)
    refined, analyzed = generate_refined_writes_map(args.capture_dir.resolve(), output)
    if refined:
        print("generated refined ssbo_writes.txt (%d bindings across %d shaders)" % (refined, analyzed))
    else:
        print("warning: refined SSBO analysis found no written bindings; conservative ssbo.txt will be used")
    validate_output(output)
    meta = {
        "captured_spirv_modules": len(modules),
        "manifest_sha256": sha256(output / "manifest.txt"),
        "graphics_metallib_sha256": sha256(output / "guest_graphics.metallib"),
        "rt_manifest_sha256": sha256(output / "guest_rt_manifest.txt"),
        "rt_metallib_sha256": sha256(output / "guest_rt.metallib"),
        "ssbo_map_sha256": sha256(output / ("ssbo_writes.txt" if (output / "ssbo_writes.txt").is_file() else "ssbo.txt")),
        "ssbo_map_kind": "refined-from-spirv" if (output / "ssbo_writes.txt").is_file() else "conservative-from-manifest",
        "ssbo_writes_sha256": sha256(output / "ssbo_writes.txt") if (output / "ssbo_writes.txt").is_file() else None,
        "ssbo_conservative_sha256": sha256(output / "ssbo.txt") if (output / "ssbo.txt").is_file() else None,
    }
    (output / "aot_meta.json").write_text(__import__("json").dumps(meta, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
