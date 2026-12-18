#!/usr/bin/env python3
"""Convert captured SPIR-V shaders to native Metal 4 guest-driver AOT data.

Environment:
  MT8_SHADER_CAPTURE_DIR  directory of captured <hash16>.spv modules (default: guest-shaders)
  MT8_GUEST_AOT_DIR       output directory (default: build/guest-aot)
  MT8_SPIRV_CROSS         SPIRV-Cross-Metal4RT CLI (default: tools/spirv_cross_metal4rt)
  MT8_LEGACY_AOT_DIR      optional existing AOT directory (native_pipeline_manifest.json + metallibs)
  MT8_OLD_SHADER_CAPTURE_DIR  optional legacy capture directory paired with MT8_LEGACY_AOT_DIR

Outputs under the output directory:
  libs/*.metallib          optional reused compute AOT target metallibs (copied)
  guest_graphics.metallib  batched graphics/compute shaders compiled from generated MSL
  manifest.txt             runtime shader descriptor/argument-buffer manifest

Manifest lines:
  S <hash16> <stage> <entry> <libfile>
  T <hash> <set> <bufferIndex> <setSize>
  F <hash> <set> <binding> <offset> <count> <kind>   kind: b buffer, t texture, s sampler, a accel
  P <hash> <bufferIndex>                             push constants live at this [[buffer(n)]]
  W <hash> <x> <y> <z>                               compute threadgroup size
"""
import concurrent.futures as cf
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = os.environ.get('MT8_SPIRV_CROSS', os.path.join(ROOT, 'tools/spirv_cross_metal4rt'))
CAP = os.environ.get('MT8_SHADER_CAPTURE_DIR', os.path.join(ROOT, 'guest-shaders'))
OLD_CAP = os.environ.get('MT8_OLD_SHADER_CAPTURE_DIR', os.path.join(ROOT, 'old-shader-capture'))
OLD_MANIFEST = os.path.join(os.environ.get('MT8_LEGACY_AOT_DIR', os.path.join(ROOT, 'legacy-aot')), 'native_pipeline_manifest.json')
OUT = os.environ.get('MT8_GUEST_AOT_DIR', os.path.join(ROOT, 'build/guest-aot'))
LIMIT = int(os.environ.get('MT8_SHADER_LIMIT', '0'))

STAGE_MAP = {'vert': 'v', 'frag': 'f', 'comp': 'c', 'rgen': 'rgen', 'rchit': 'rchit', 'rahit': 'rahit', 'rmiss': 'rmiss'}
MSL_STAGE = {'vert': 'vertex', 'frag': 'fragment', 'comp': 'kernel'}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def parse_msl_manifest(msl, j):
    var = {}
    for k, kind in (('ubos', 'b'), ('ssbos', 'b'), ('textures', 't'), ('separate_images', 't'),
                    ('separate_samplers', 's'), ('images', 't'), ('acceleration_structures', 'a')):
        for v in j.get(k, []):
            m = re.search(r'(\d+)$', v.get('name', ''))
            if m:
                var[m.group(1)] = (v.get('set', 0), v.get('binding', 0), kind)
    lines = []
    sets = {}
    for m in re.finditer(r'struct spvDescriptorSetBuffer(\d+)\s*\{(.*?)\};', msl, re.S):
        s = int(m.group(1))
        cur = 0
        for fl in m.group(2).split('\n'):
            if '[[id(' not in fl:
                continue
            fm = re.search(r'(?:^|\s)m_(\d+)(Smplr)?(?:\s*\[(\d+)\])?\s*\[\[id\((\d+)\)\]\]', fl)
            am = re.search(r'array<.*,\s*(\d+)>', fl)
            bm = re.search(r'\bm_\d+(?:Smplr)?\s*\[\s*(\d+)\s*\]', fl)
            cnt = 1
            if am:
                cnt = int(am.group(1))
            elif fm and fm.group(3):
                cnt = int(fm.group(3))
            elif bm:
                cnt = int(bm.group(1))
            if fm:
                vid, smplr = fm.group(1), fm.group(2)
                if vid in var:
                    vs, vb, kind = var[vid]
                    if smplr:
                        kind = 's'
                    elif kind == 't' and ('access::write' in fl or 'access::read_write' in fl):
                        kind = 't'
                    elif kind == 'b' and re.match(r'\s*device\s', fl):
                        kind = 'b'
                    lines.append('F %s %d %d %d %d %s' % ('{h}', vs, vb, cur, cnt, kind))
            cur += 8 * cnt
        sets[s] = cur
    # set buffer index and push constant index from entry signature
    sig = re.search(r'\b(?:vertex|fragment|kernel)\s+[^\n]*?\bs_\{h\}\s*\((.*?)\)\s*\n?', msl, re.S)
    # generic: find function with our entry name (for existing compute entry is main_mvk...)
    return lines, sets, var


def manifest_for_msl(msl, j, h, entry_name):
    var = {}
    for k, kind in (('ubos', 'b'), ('ssbos', 'b'), ('textures', 't'), ('separate_images', 't'),
                    ('separate_samplers', 's'), ('images', 't'), ('acceleration_structures', 'a')):
        for v in j.get(k, []):
            m = re.search(r'(\d+)$', v.get('name', ''))
            if m:
                var[m.group(1)] = (v.get('set', 0), v.get('binding', 0), kind)
    lines = []
    sets = {}
    field_count = 0
    for m in re.finditer(r'struct spvDescriptorSetBuffer(\d+)\s*\{(.*?)\};', msl, re.S):
        s = int(m.group(1))
        cur = 0
        hidden = []
        for fl in m.group(2).split('\n'):
            if '[[id(' not in fl:
                continue
            fm = re.search(r'(?:^|\s)m_(\d+)(Smplr)?(?:\s*\[(\d+)\])?\s*\[\[id\((\d+)\)\]\]', fl)
            am = re.search(r'array<.*,\s*(\d+)>', fl)
            bm = re.search(r'\bm_\d+(?:Smplr)?\s*\[\s*(\d+)\s*\]', fl)
            cnt = 1
            if am:
                cnt = int(am.group(1))
            elif fm and fm.group(3):
                cnt = int(fm.group(3))
            elif bm:
                cnt = int(bm.group(1))
            if fm:
                vid, smplr = fm.group(1), fm.group(2)
                if vid in var:
                    vs, vb, kind = var[vid]
                    if smplr:
                        kind = 's'
                    elif kind == 'b' and re.match(r'\s*device\s', fl):
                        kind = 'b'
                    lines.append('F %016x %d %d %d %d %s' % (h, vs, vb, cur, cnt, kind))
                    field_count += 1
                elif 'device uint2*' in fl and re.search(r'\bm_\d+', fl):
                    # Hidden per-acceleration-structure instance metadata pointer injected by
                    # SPIRV-Cross-Metal4RT for ray-query SBT record offset queries.
                    hidden.append((cur, cnt))
                else:
                    print('  WARN %016x unmatched field m_%s in set %d at %s' % (h, vid, s, fl.strip()[:80]), file=sys.stderr)
            cur += 8 * cnt
        if hidden:
            accels = sorted((vb, vs) for (vs, vb, k) in var.values() if k == 'a' and vs == s)
            if len(accels) == 1:
                for off, cnt in hidden:
                    lines.append('F %016x %d %d %d %d x' % (h, s, accels[0][0], off, cnt))
                    field_count += 1
            else:
                print('  WARN %016x hidden metadata fields=%d accel_bindings=%s set %d' % (h, len(hidden), accels, s), file=sys.stderr)
        sets[s] = cur
    # function signature: entry point name may have namespace qualifier; locate the line containing entry_name + '('
    sig = None
    for m in re.finditer(r'(?:vertex|fragment|kernel)\s+[\w:<>,\s\*]+?\b' + re.escape(entry_name) + r'\s*\((.*?)\)\s*(?:\n|\{)', msl, re.S):
        sig = m.group(1)
        break
    set_index = {}
    push_index = -1
    if sig:
        for pm in re.finditer(r'(?:constant|device)\s+spvDescriptorSetBuffer(\d+)&\s+\w+\s*\[\[buffer\((\d+)\)\]\]', sig):
            set_index[int(pm.group(1))] = int(pm.group(2))
        for pm in re.finditer(r'constant\s+(?!spvDescriptorSetBuffer)(\w+)&\s+\w+\s*\[\[buffer\((\d+)\)\]\]', sig):
            push_index = int(pm.group(2))
    out = list(lines)
    for s in sorted(sets):
        if s in set_index and sets[s] > 0:
            out.append('T %016x %d %d %d' % (h, s, set_index[s], sets[s]))
    if push_index >= 0:
        out.append('P %016x %d' % (h, push_index))
    return out, field_count, sets, set_index, push_index


def convert_one(path, old_by_sha=None):
    h = int(os.path.basename(path)[:-4], 16)
    r = subprocess.run([SP, path, '--reflect'], capture_output=True, text=True)
    if r.returncode != 0:
        return h, None, 'reflect: ' + r.stderr.strip()[:160]
    try:
        j = json.loads(r.stdout)
    except Exception as e:
        return h, None, 'reflect json: %s' % e
    ep = j['entryPoints'][0]
    mode = ep.get('mode')
    if mode not in MSL_STAGE:
        return h, {'skip': mode, 'sha': sha256_file(path)}, None
    entry = 's_%016x' % h
    cmd = [SP, path, '--msl', '--msl-version', '30000', '--msl-argument-buffers',
           '--msl-argument-buffer-tier', '2', '--rename-entry-point', ep['name'], entry, mode]
    if os.environ.get('MT8_NO_DEVICE_ARG', '0') != '1':
        for ds in range(8):
            cmd += ['--msl-device-argument-buffer', str(ds)]
    if mode == 'vert':
        cmd.append('--flip-vert-y')
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return h, None, 'msl: ' + r.stderr.strip()[:200]
    msl = r.stdout
    lines, nf, sets, set_index, push_index = manifest_for_msl(msl, j, h, entry)
    meta = {'stage': STAGE_MAP[mode], 'entry': entry, 'msl': msl, 'lines': lines,
            'fields': nf, 'sets': sets, 'set_index': set_index, 'push': push_index,
            'wg': ep.get('workgroup_size', [1, 1, 1]), 'sha': sha256_file(path), 'mode': mode}
    return h, meta, None


def wrap_batch(items):
    out = ['#include <metal_stdlib>', '#include <metal_atomic>', '#include <simd/simd.h>',
           'using namespace metal;', '']
    drop = re.compile(r'^\s*(#include <[a-z_/.]+>|using namespace metal;)\s*$')
    for h, msl in items:
        body = '\n'.join(l for l in msl.split('\n') if not drop.match(l))
        out.append('namespace n%016x {' % h)
        out.append(body)
        out.append('} // n%016x' % h)
        out.append('')
    return '\n'.join(out)


def main():
    os.makedirs(os.path.join(OUT, 'libs'), exist_ok=True)
    old = json.load(open(OLD_MANIFEST)) if os.path.exists(OLD_MANIFEST) else {'targets': []}
    old_by_sha = {t['spirv_sha256']: t for t in old['targets']}
    old_cap = {}
    cm = os.path.join(OLD_CAP, 'capture_manifest.jsonl')
    if os.path.exists(cm):
        for l in open(cm):
            if not l.strip():
                continue
            row = json.loads(l)
            old_cap[row['spirv_sha256']] = row
    files = sorted(glob.glob(os.path.join(CAP, '*.spv')))
    if LIMIT:
        files = files[:LIMIT]
    print('shaders', len(files))
    manifest = []
    libs_copied = set()
    new_items = []
    counts = {}
    fails = []
    skipped = {}
    existing_entries = {}
    with cf.ThreadPoolExecutor(os.cpu_count() or 8) as ex:
        futs = {ex.submit(convert_one, f, old_by_sha): f for f in files}
        for fut in cf.as_completed(futs):
            h, meta, err = fut.result()
            if err:
                # maybe existing compute shader we can use via sha
                sha = sha256_file(futs[fut])
                t = old_by_sha.get(sha)
                if t and t.get('msl_entry') and t.get('metallib'):
                    meta = {'existing': t, 'sha': sha, 'h': h, 'skip': 'existing'}
                else:
                    fails.append((os.path.basename(futs[fut]), err))
                    continue
            if 'skip' in meta:
                if meta['skip'] == 'existing' or meta['skip'] in MSL_STAGE:
                    pass
                if isinstance(meta.get('skip'), str) and meta['skip'] in ('rgen', 'rchit', 'rahit', 'rmiss'):
                    skipped[h] = meta['skip']
                    sr = old_by_sha.get(meta['sha'])
                    continue
                if meta['skip'] == 'existing':
                    pass
                else:
                    continue
            sha = meta['sha']
            if 'existing' in meta:
                t = meta['existing']
                row = old_cap.get(sha)
                msl_file = row['msl_file'] if row else t.get('msl_file')
                msl_path = os.path.join(OLD_CAP, msl_file) if msl_file else None
                if not msl_path or not os.path.exists(msl_path):
                    fails.append((os.path.basename(futs[fut]), 'missing old msl'))
                    continue
                msl = open(msl_path).read()
                j = json.loads(subprocess.run([SP, os.path.join(CAP, '%016x.spv' % h), '--reflect'], capture_output=True, text=True).stdout)
                entry = t['msl_entry']
                lines, nf, sets, set_index, push_index = manifest_for_msl(msl, j, h, entry)
                lib = os.path.basename(t['metallib'])
                if lib not in libs_copied:
                    src = os.path.join(os.environ.get('MT8_LEGACY_AOT_DIR', os.path.join(ROOT, 'legacy-aot')), lib)
                    if os.path.exists(src):
                        shutil.copy2(src, os.path.join(OUT, 'libs', lib))
                        libs_copied.add(lib)
                manifest.append('S %016x c %s libs/%s' % (h, entry, lib))
                manifest.extend(lines)
                wg = j['entryPoints'][0].get('workgroup_size', [1, 1, 1])
                manifest.append('W %016x %d %d %d' % (h, wg[0], wg[1], wg[2]))
                counts['c_existing'] = counts.get('c_existing', 0) + 1
                if not lines:
                    print('  WARN existing compute no fields %016x' % h)
                continue
            stage = meta['stage']
            if stage == 'c':
                # new compute not in existing AOT: compile it with graphics batch too
                pass
            new_items.append((h, meta))
            manifest.append('S %016x %s n%016x::%s guest_graphics.metallib' % (h, stage, h, meta['entry']))
            manifest.extend(meta['lines'])
            if stage == 'c':
                manifest.append('W %016x %d %d %d' % (h, meta['wg'][0], meta['wg'][1], meta['wg'][2]))
            elif meta['push'] >= 0:
                pass
            counts[stage] = counts.get(stage, 0) + 1
    print('new items', len(new_items), 'counts', counts, 'skipped rt', len(skipped), 'fails', len(fails))
    if fails:
        for f in fails[:20]:
            print('  FAIL', f)
    # write generated MSL and batch compile
    msl_dir = os.path.join(OUT, 'msl')
    os.makedirs(msl_dir, exist_ok=True)
    for h, meta in new_items:
        open(os.path.join(msl_dir, '%016x.metal' % h), 'w').write(meta['msl'])
    batch_size = int(os.environ.get('MT8_SHADER_BATCH', '40'))
    tmp = tempfile.mkdtemp(prefix='mt8_guest_aot_')
    airs = []
    jobs = []
    for bi in range(0, len(new_items), batch_size):
        chunk = new_items[bi:bi + batch_size]
        src = os.path.join(tmp, 'batch_%03d.metal' % (bi // batch_size))
        air = os.path.join(tmp, 'batch_%03d.air' % (bi // batch_size))
        open(src, 'w').write(wrap_batch([(h, m['msl']) for h, m in chunk]))
        jobs.append((src, air))
        airs.append(air)

    def compile_batch(job):
        src, air = job
        r = subprocess.run(['xcrun', '-sdk', 'macosx', 'metal', '-std=metal3.0', '-mmacosx-version-min=15.0',
                            '-O2', '-w', '-c', src, '-o', air], capture_output=True, text=True)
        return src, air, r.returncode, r.stderr[-1200:]

    if jobs and os.environ.get('MT8_CONVERT_ONLY') == '1':
        print('convert-only: skipping batch compile, batches', len(jobs), 'shaders', len(new_items))
        jobs = []
        airs = []
    if jobs:
        print('compiling', len(jobs), 'batches...')
        with cf.ThreadPoolExecutor(min(len(jobs), os.cpu_count() or 8)) as ex:
            for src, air, rc, err in ex.map(compile_batch, jobs):
                if rc != 0:
                    print('BATCH FAIL', os.path.basename(src), err)
                    sys.exit(1)
        outlib = os.path.join(OUT, 'guest_graphics.metallib')
        r = subprocess.run(['xcrun', '-sdk', 'macosx', 'metallib'] + airs + ['-o', outlib], capture_output=True, text=True)
        if r.returncode != 0:
            print('metallib link failed:', r.stderr[-1500:])
            sys.exit(1)
        print('wrote', outlib)
    open(os.path.join(OUT, 'manifest.txt'), 'w').write('\n'.join(manifest) + '\n')
    print('manifest lines', len(manifest), 'dir', OUT)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
