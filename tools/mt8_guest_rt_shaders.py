#!/usr/bin/env python3
"""Convert captured SPIR-V ray-tracing stages to Metal 4 RT-emulation MSL + AOT metallib.

Uses an external SPIRV-Cross-Metal4RT CLI with pipeline emulation, device argument buffers,
decoration bindings and the local int64 atomic lock-table patch. Every RT stage is rewritten
to a single canonical argument-buffer field layout per descriptor set (union of all bindings
used by any RT stage, sorted by Vulkan binding / hidden metadata slot id) so the opaques
spvRayTracingDispatch.descriptorSetN pointers can be shared by raygen/hit/miss stages.

Environment:
  MT8_SHADER_CAPTURE_DIR  directory of captured <hash16>.spv modules (default: guest-shaders)
  MT8_GUEST_AOT_DIR       output directory (default: build/guest-aot)
  MT8_SPIRV_CROSS_RT      SPIRV-Cross-Metal4RT CLI (default: tools/spirv_cross_metal4rt)
  MT8_SHADER_BATCH        shaders per Metal compile batch (default: 4)

Outputs guest_rt.metallib and guest_rt_manifest.txt using the same manifest syntax as
manifest.txt:
  S <hash16> r <qualifiedEntry> guest_rt.metallib
  F <hash16> <set> <binding> <offset> <count> <kind>
  T <hash16> <set> <bufferIndex> <setSize>
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = os.environ.get('MT8_SPIRV_CROSS_RT', os.path.join(ROOT, 'tools/spirv_cross_metal4rt'))
CAP = os.environ.get('MT8_SHADER_CAPTURE_DIR', os.path.join(ROOT, 'guest-shaders'))
OUT = os.environ.get('MT8_GUEST_AOT_DIR', os.path.join(ROOT, 'build/guest-aot'))
RT_MODES = ('rgen', 'rchit', 'rahit', 'rmiss', 'rint', 'rcall')


def drop_lines(msl):
    drop = re.compile(r'^\s*(#include\s*<[^>]+>|#pragma clang diagnostic.*|#if __METAL_VERSION__.*|#endif\s*$|using namespace metal(::raytracing)?;\s*)$')
    return '\n'.join(l for l in msl.split('\n') if not drop.match(l))


def hoist_descriptor_sets(msl):
    """SPIRV-Cross RT-emulation emits local spvDescriptorSetN aliases after hoisted
    spvDescriptorArray locals. Move the aliases to the top of each visible/kernel body."""
    lines = msl.split('\n')
    out = []
    i = 0
    n = len(lines)
    decl_re = re.compile(r'^\s*(?:const\s+)?device\s+(?:auto|const\s+spvDescriptorSetBuffer\d+)\s*&\s*spvDescriptorSet(\d+)\s*=')
    start_re = re.compile(r'^(?:\[\[visible\]\]\s+void|kernel\s+void)\s')
    while i < n:
        if start_re.match(lines[i]):
            j = i + 1
            while j < n and lines[j].strip() != '{':
                j += 1
            if j < n:
                k = j + 1
                while k < n and lines[k] != '}':
                    k += 1
                body = lines[j + 1:k]
                decls = [l for l in body if decl_re.match(l)]
                if decls:
                    rest = [l for l in body if not decl_re.match(l)]
                    out.extend(lines[i:j + 1])
                    out.extend(decls)
                    out.extend(rest)
                    out.append('}')
                    i = k + 1
                    continue
        out.append(lines[i])
        i += 1
    return '\n'.join(out)


def reflect_vars(j):
    """vid -> (set, binding, kind) using reflected resource lists."""
    var = {}
    for k, kind in (('ubos', 'b'), ('ssbos', 'b'), ('textures', 't'), ('separate_images', 't'),
                    ('separate_samplers', 's'), ('images', 't'), ('acceleration_structures', 'a')):
        for v in j.get(k, []):
            m = re.search(r'(\d+)$', v.get('name', ''))
            if m:
                var[m.group(1)] = (v.get('set', 0), v.get('binding', 0), kind)
    return var


def parse_struct_fields(msl, var):
    """Return {set: {id: (line, kind, logical_binding)}}."""
    out = {}
    for m in re.finditer(r'struct spvDescriptorSetBuffer(\d+)\s*\{(.*?)\};', msl, re.S):
        si = int(m.group(1))
        fields = {}
        for raw in m.group(2).split('\n'):
            if '[[id(' not in raw:
                continue
            im = re.search(r'\[\[id\((\d+)\)\]\]', raw)
            if not im:
                continue
            fid = int(im.group(1))
            line = raw.rstrip()
            fm = re.search(r'\bm_(\d+)(Smplr)?\b', line)
            kind = None
            binding = fid
            if fm and fm.group(1) in var:
                vs, vb, k = var[fm.group(1)]
                kind = k
                if fm.group(2):
                    kind = 's'
                binding = vb
                if vs != si:
                    print('  WARN field %d set mismatch %d vs %d' % (fid, si, vs), file=sys.stderr)
            elif 'device uint2*' in line and fid >= 4096:
                kind = 'x'
                binding = fid - 4096
            else:
                # Unknown member (e.g. combined-sampler sampler half). Infer from declaration.
                if 'sampler' in line:
                    kind = 's'
                elif 'texture' in line:
                    kind = 't'
                elif 'acceleration_structure' in line:
                    kind = 'a'
                else:
                    kind = 'b'
            existing = fields.get(fid)
            if existing and existing[1] != kind:
                print('  WARN conflicting kind set %d id %d: %s vs %s' % (si, fid, existing[1], kind), file=sys.stderr)
            fields[fid] = (line, kind, binding)
        out[si] = fields
    return out


def canonicalize_msl(msl, union):
    """Rewrite spvDescriptorSetBufferN structs to union layout (sorted by id, 8-byte fields)."""
    def repl(m):
        si = int(m.group(1))
        if si not in union:
            return m.group(0)
        existing = {}
        for raw in m.group(2).split('\n'):
            if '[[id(' not in raw:
                continue
            im = re.search(r'\[\[id\((\d+)\)\]\]', raw)
            if im:
                existing[int(im.group(1))] = raw.rstrip()
        lines = ['struct spvDescriptorSetBuffer%d' % si, '{']
        for fid, (kind, binding) in sorted(union[si].items()):
            if fid in existing:
                lines.append(existing[fid])
            else:
                name = 'm_pad_s%d_%d' % (si, fid)
                if kind == 'b':
                    decl = 'const device ulong*'
                elif kind == 't':
                    decl = 'texture2d<float>'
                elif kind == 's':
                    decl = 'sampler'
                elif kind == 'a':
                    decl = 'raytracing::acceleration_structure<raytracing::instancing>'
                else:
                    decl = 'const device uint2*'
                lines.append('    %s %s [[id(%d)]];' % (decl, name, fid))
        lines.append('};')
        return '\n'.join(lines)
    return re.sub(r'struct spvDescriptorSetBuffer(\d+)\s*\{(.*?)\};', repl, msl, flags=re.S)


def convert_stage(path, canonicalize=False, union=None):
    h = int(os.path.basename(path)[:-4], 16)
    r = subprocess.run([SP, path, '--reflect'], capture_output=True, text=True)
    if r.returncode:
        return h, None, 'reflect: ' + r.stderr.strip()[:160]
    j = json.loads(r.stdout)
    ep = j['entryPoints'][0]
    mode = ep.get('mode')
    if mode not in RT_MODES:
        return h, {'skip': mode}, None
    fname = 's_%016x' % h
    entry = 'n%016x::%s' % (h, fname)
    cmd = [SP, path, '--msl', '--msl-version', '30000', '--msl-argument-buffers',
           '--msl-argument-buffer-tier', '2', '--msl-enable-ray-tracing-pipeline-emulation',
           '--msl-decoration-binding', '--msl-enable-int64-atomic-lock-table', '24',
           '--rename-entry-point', ep['name'], fname, mode]
    for ds in range(8):
        cmd += ['--msl-device-argument-buffer', str(ds)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        return h, None, 'msl: ' + r.stderr.strip()[:200]
    msl = hoist_descriptor_sets(r.stdout)
    var = reflect_vars(j)
    structs = parse_struct_fields(msl, var)
    if canonicalize:
        msl = canonicalize_msl(msl, union)
    binds = []
    km = re.search(r'kernel void\s+s_%016x\s*\((.*?)\)\s*\n\s*\{' % h, msl, re.S)
    if km:
        for bm in re.finditer(r'(?:constant|device)\s+spvDescriptorSetBuffer(\d+)&\s+\w+\s*\[\[buffer\((\d+)\)\]\]', km.group(1)):
            binds.append((int(bm.group(1)), int(bm.group(2))))
    return h, {'mode': mode, 'entry': entry, 'msl': msl, 'binds': binds, 'structs': structs}, None


def wrap_batch(items):
    out = ['#include <metal_stdlib>', '#include <simd/simd.h>', '#include <metal_raytracing>',
           'using namespace metal;', 'using namespace metal::raytracing;', '']
    for h, msl in items:
        out.append('namespace n%016x {' % h)
        out.append(drop_lines(msl))
        out.append('} // n%016x' % h)
        out.append('')
    return '\n'.join(out)


def main():
    files = sorted(glob.glob(os.path.join(CAP, '*.spv')))
    os.makedirs(os.path.join(OUT, 'rt_msl'), exist_ok=True)
    fails = []
    counts = {}
    stages = {}
    # Pass 1: convert all RT stages and compute the canonical union field layout per set.
    with cf.ThreadPoolExecutor(os.cpu_count() or 8) as ex:
        futs = {ex.submit(convert_stage, f): f for f in files}
        for fut in cf.as_completed(futs):
            h, meta, err = fut.result()
            if err:
                fails.append((os.path.basename(futs[fut]), err))
                continue
            if 'skip' in meta:
                continue
            stages[h] = meta
            counts[meta['mode']] = counts.get(meta['mode'], 0) + 1
    # union[set][id] = (kind, logical_binding)
    union = {}
    for h, meta in stages.items():
        for si, fields in meta['structs'].items():
            us = union.setdefault(si, {})
            for fid, (line, kind, binding) in fields.items():
                if fid in us and us[fid][0] != kind:
                    print('  WARN union conflict set %d id %d: %s vs %s' % (si, fid, us[fid][0], kind), file=sys.stderr)
                us[fid] = (kind, binding)
    # Ensure every acceleration-structure binding has its hidden metadata slot in the union.
    for si in list(union):
        accel_bindings = sorted({b for (k, b) in union[si].values() if k == 'a'})
        for b in accel_bindings:
            hid = b + 4096
            if hid not in union[si]:
                union[si][hid] = ('x', b)
    print('rt union sets:', {s: len(u) for s, u in sorted(union.items())},
          'sizes:', {s: 8 * len(u) for s, u in sorted(union.items())})

    # Pass 2: convert again with canonical structs (reflect data cached trivially from pass 1 is
    # not reusable because MSL must be rewritten; re-run conversion for deterministic output).
    items = []
    manifest = []
    with cf.ThreadPoolExecutor(os.cpu_count() or 8) as ex:
        futs = {ex.submit(convert_stage, f, True, union): f for f in files}
        for fut in cf.as_completed(futs):
            h, meta, err = fut.result()
            if err or 'skip' in meta:
                continue
            items.append((h, meta))
    items.sort()
    print('rt items', len(items), 'counts', counts, 'fails', len(fails))
    for f in fails[:10]:
        print('  FAIL', f)
    if fails and not items:
        sys.exit(1)
    for h, meta in items:
        open(os.path.join(OUT, 'rt_msl', '%016x.metal' % h), 'w').write(meta['msl'])
        manifest.append('S %016x r %s guest_rt.metallib' % (h, meta['entry']))
        for si in sorted(union):
            for fid, (kind, binding) in sorted(union[si].items()):
                off = 8 * sorted(union[si]).index(fid)
                manifest.append('F %016x %d %d %d 1 %s' % (h, si, binding, off, kind))
        for si, bidx in sorted(set(meta['binds'])):
            size = 8 * len(union.get(si, {}))
            if size:
                manifest.append('T %016x %d %d %d' % (h, si, bidx, size))
    batch_size = int(os.environ.get('MT8_SHADER_BATCH', '4'))
    tmp = tempfile.mkdtemp(prefix='mt8_guest_rt_')
    jobs = []
    for bi in range(0, len(items), batch_size):
        chunk = items[bi:bi + batch_size]
        src = os.path.join(tmp, 'rt_%03d.metal' % (bi // batch_size))
        air = os.path.join(tmp, 'rt_%03d.air' % (bi // batch_size))
        open(src, 'w').write(wrap_batch([(h, m['msl']) for h, m in chunk]))
        jobs.append((src, air))

    def compile_batch(job):
        src, air = job
        r = subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.2', '-mmacosx-version-min=15.0',
                            '-O2', '-w', '-c', src, '-o', air], capture_output=True, text=True)
        return src, air, r.returncode, r.stderr[-3000:]

    ok = True
    with cf.ThreadPoolExecutor(min(len(jobs), max(1, (os.cpu_count() or 8) // 2))) as ex:
        for src, air, rc, err in ex.map(compile_batch, jobs):
            if rc != 0:
                print('BATCH FAIL', os.path.basename(src), err)
                ok = False
    if not ok:
        print('tmp', tmp)
        sys.exit(1)
    outlib = os.path.join(OUT, 'guest_rt.metallib')
    helper_src = os.path.join(tmp, 'helper.metal')
    helper_air = os.path.join(tmp, 'helper.air')
    open(helper_src, 'w').write(r'''#include <metal_stdlib>
using namespace metal;
struct mt8_indirect_sanitize_params { uint maxCount; uint strideWords; };
kernel void mt8_sanitize_indirect_args(device uint* args [[buffer(0)]],
                                       device const uint* count [[buffer(1)]],
                                       constant mt8_indirect_sanitize_params& p [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.maxCount) return;
    uint n = count[0];
    if (n > p.maxCount) n = p.maxCount;
    if (gid < n) return;
    device uint* d = args + (ulong)gid * p.strideWords;
    for (uint i = 0; i < p.strideWords; i++) d[i] = 0u;
}
struct mt8_clear_depth_out { float depth [[depth(any)]]; };
vertex float4 mt8_clear_vs(uint vid [[vertex_id]]) {
    float2 p = float2((vid & 1u) ? 3.0 : -1.0, (vid & 2u) ? 3.0 : -1.0);
    return float4(p, 0.0, 1.0);
}
fragment float4 mt8_clear_color_fs(constant float4& c [[buffer(28)]]) {
    return c;
}
fragment mt8_clear_depth_out mt8_clear_depth_fs(constant float& d [[buffer(28)]]) {
    mt8_clear_depth_out o;
    o.depth = d;
    return o;
}
struct mt8_tlas_ref_pair { ulong token; ulong rid; };
struct mt8_tlas_convert_params { uint count; uint stride; uint refCount; uint arrayOfPointers; };
struct mt8_tlas_metal_instance {
    float cols[12];
    uint options;
    uint mask;
    uint iftOffset;
    uint userId;
    ulong accelID;
};
kernel void mt8_convert_tlas_instances(device const uchar* src [[buffer(0)]],
                                       device mt8_tlas_metal_instance* dst [[buffer(1)]],
                                       device uint2* meta [[buffer(2)]],
                                       device const mt8_tlas_ref_pair* pairs [[buffer(3)]],
                                       constant mt8_tlas_convert_params& p [[buffer(4)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    device const uchar* rec;
    if (p.arrayOfPointers != 0) {
        ulong ptr = *reinterpret_cast<device const ulong*>(src + (ulong)gid * 8ul);
        rec = reinterpret_cast<device const uchar*>(ptr);
    } else {
        rec = src + (ulong)gid * p.stride;
    }
    const device float* m = reinterpret_cast<const device float*>(rec);
    uint d1 = *reinterpret_cast<const device uint*>(rec + 48);
    uint d2 = *reinterpret_cast<const device uint*>(rec + 52);
    ulong ref = *reinterpret_cast<const device ulong*>(rec + 56);
    uint custom = d1 & 0xffffffu;
    uint mask = d1 >> 24;
    uint sbt = d2 & 0xffffffu;
    uint flags = d2 >> 24;
    ulong rid = 0;
    if (ref != 0 && p.refCount > 0) {
        uint lo = 0, hi = p.refCount;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            ulong t = pairs[mid].token;
            if (t < ref) lo = mid + 1; else hi = mid;
        }
        if (lo < p.refCount && pairs[lo].token == ref) rid = pairs[lo].rid;
    }
    if (rid == 0) mask = 0;
    device mt8_tlas_metal_instance& o = dst[gid];
    o.cols[0] = m[0]; o.cols[1] = m[4]; o.cols[2] = m[8];
    o.cols[3] = m[1]; o.cols[4] = m[5]; o.cols[5] = m[9];
    o.cols[6] = m[2]; o.cols[7] = m[6]; o.cols[8] = m[10];
    o.cols[9] = m[3]; o.cols[10] = m[7]; o.cols[11] = m[11];
    o.options = flags; o.mask = mask; o.iftOffset = sbt; o.userId = custom; o.accelID = rid;
    meta[gid] = uint2(custom, sbt);
}
struct mt8_icb_container { command_buffer cb [[id(0)]]; };
struct mt8_icb_params {
    ulong argsAddr;
    ulong countAddr;
    ulong rangeAddr;
    ulong indexBufAddr;
    ulong indexOffset;
    uint stride;
    uint maxCount;
    uint primType;
    uint indexType;
    uint sliceBase;
    uint indexed;
    uint rangeCount;
};
kernel void mt8_encode_icb_draws(device mt8_icb_container* icb [[buffer(0)]],
                                 constant mt8_icb_params& p [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= p.maxCount) return;
    device const uint* countPtr = reinterpret_cast<device const uint*>(p.countAddr);
    uint cnt = countPtr[0];
    if (cnt > p.maxCount) cnt = p.maxCount;
    if (gid == 0u) {
        device uint2* rng = reinterpret_cast<device uint2*>(p.rangeAddr);
        rng[0] = uint2(p.sliceBase, cnt);
    }
    if (gid >= cnt) return;
    render_command cmd(icb->cb, p.sliceBase + gid);
    if (p.indexed != 0) {
        device const uint* a = reinterpret_cast<device const uint*>(p.argsAddr + (ulong)gid * (ulong)p.stride);
        uint indexCount = a[0], instanceCount = a[1], firstIndex = a[2], firstInstance = a[4];
        int vertexOffset = (int)a[3];
        if (indexCount == 0u || instanceCount == 0u) { cmd.reset(); return; }
        if (p.indexType == 0u) {
            device const ushort* ib = reinterpret_cast<device const ushort*>(p.indexBufAddr + p.indexOffset + (ulong)firstIndex * 2ul);
            if (p.primType == 3u) cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 4u) cmd.draw_indexed_primitives(primitive_type::triangle_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 0u) cmd.draw_indexed_primitives(primitive_type::point, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 1u) cmd.draw_indexed_primitives(primitive_type::line, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 2u) cmd.draw_indexed_primitives(primitive_type::line_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);
        } else {
            device const uint* ib = reinterpret_cast<device const uint*>(p.indexBufAddr + p.indexOffset + (ulong)firstIndex * 4ul);
            if (p.primType == 3u) cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 4u) cmd.draw_indexed_primitives(primitive_type::triangle_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 0u) cmd.draw_indexed_primitives(primitive_type::point, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 1u) cmd.draw_indexed_primitives(primitive_type::line, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else if (p.primType == 2u) cmd.draw_indexed_primitives(primitive_type::line_strip, indexCount, ib, instanceCount, vertexOffset, firstInstance);
            else cmd.draw_indexed_primitives(primitive_type::triangle, indexCount, ib, instanceCount, vertexOffset, firstInstance);
        }
    } else {
        device const uint* a = reinterpret_cast<device const uint*>(p.argsAddr + (ulong)gid * (ulong)p.stride);
        uint vertexCount = a[0], instanceCount = a[1], vertexStart = a[2], firstInstance = a[3];
        if (vertexCount == 0u || instanceCount == 0u) { cmd.reset(); return; }
        if (p.primType == 3u) cmd.draw_primitives(primitive_type::triangle, vertexStart, vertexCount, instanceCount, firstInstance);
        else if (p.primType == 4u) cmd.draw_primitives(primitive_type::triangle_strip, vertexStart, vertexCount, instanceCount, firstInstance);
        else if (p.primType == 0u) cmd.draw_primitives(primitive_type::point, vertexStart, vertexCount, instanceCount, firstInstance);
        else if (p.primType == 1u) cmd.draw_primitives(primitive_type::line, vertexStart, vertexCount, instanceCount, firstInstance);
        else if (p.primType == 2u) cmd.draw_primitives(primitive_type::line_strip, vertexStart, vertexCount, instanceCount, firstInstance);
        else cmd.draw_primitives(primitive_type::triangle, vertexStart, vertexCount, instanceCount, firstInstance);
    }
}
''')
    r = subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.2', '-mmacosx-version-min=15.0',
                        '-O2', '-w', '-c', helper_src, '-o', helper_air], capture_output=True, text=True)
    if r.returncode != 0:
        print('HELPER FAIL', r.stderr[-2000:])
        sys.exit(1)
    airs = [j[1] for j in jobs] + [helper_air]
    r = subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib'] + airs + ['-o', outlib], capture_output=True, text=True)
    if r.returncode != 0:
        print('metallib link failed', r.stderr[-2000:])
        sys.exit(1)
    open(os.path.join(OUT, 'guest_rt_manifest.txt'), 'w').write('\n'.join(manifest) + '\n')
    print('wrote', outlib, os.path.getsize(outlib), 'manifest', len(manifest))
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
