#!/usr/bin/env python3
"""Run a local Vulkan capture pass with the preserved MoltenVK strict Metal 4 library.

The translated game executable is started in historical/Vulkan mode with the bundled libMoltenVK directly as the
Vulkan implementation (not the native guest driver, which needs the shader manifest this pass generates).
MT8_SHADER_DUMP_DIR makes the runtime save every distinct SPIR-V module under its FNV-1a hash. A scripted key
sequence advances the intro, photosensitivity notice and title/menu screens so the engine creates its shader
pipelines; the pass keeps running briefly after GAME_STATE_INGAME (or until the captured set stops growing).

Every capture attempt keeps its own console log, fresh runtime log and status JSON in build/logs. Failures keep
the subprocess return code (including decoded signals), launch exceptions with errno, elapsed time, time to the
first captured shader and whether the process exited before runtime initialization. Retries are classified:
deterministic preflight/dependency/launch failures are not launched again, while signal terminations and
runtime-starting early exits may retry once. Existing compatibility log names (capture.log, capture-console.log,
capture-runtime.log) are maintained as summaries/copies of the latest attempt.
"""
import argparse
import errno
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


SCHEMA_VERSION = 1
SUPPORTED_GAME_EXE_SHA = "80ae52b96b0060122a8b4ea402490b838e5b791c5d5d2f161d970556e3d86d6f"
SUPPORTED_BINK_SHA = "87ded62da5cedb9083016833dc7149af1f4c14aeebc25d91f3ea60ce7130e338"
MIN_FREE_BYTES = 1024 * 1024 * 1024  # 1 GiB headroom for SPIR-V capture, logs and temporary files.
# RT_LOGTIME=1 prefixes lines with a seconds timestamp (e.g. "   0.000 [boot] ..."); accept that and plain output.
RUNTIME_INITIALIZED_RE = re.compile(r"(?m)^\s*(?:\d+(?:\.\d+)?\s+)?\[(?:boot|rt|steam|vulkan)\]\s")
DEFAULT_STABILIZE_SECONDS = 18.0
DEFAULT_GAMEPLAY_GRACE_SECONDS = 25.0
TRANSIENT_ERRNOS = {errno.EAGAIN, errno.ENOMEM, errno.EMFILE, errno.ENFILE, errno.ETXTBSY, errno.EINTR}

DEFAULT_INPUT_SCRIPT = ",".join([
    # The intro logos and photosensitivity notice run unattended for about 50 s; the title screen then waits for
    # Enter. From there: title -> main menu, main menu -> Campaign slots, slots -> chapter select, chapter -> load.
    "60000:enter", "3500:enter", "3500:enter", "4000:enter",
    "6000:space", "6000:enter", "4000:space", "4000:enter",
])
INPUT_NAMES = {"esc", "enter", "up", "down", "left", "right", "tab", "space", "backspace"}
EXIT_PREFLIGHT = 2
EXIT_CAPTURE = 1


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def monotonic_seconds():
    return time.monotonic_ns() / 1_000_000_000.0


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    tmp.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n")
    os.replace(str(tmp), str(path))


def unique_path(base):
    base = Path(base)
    if not base.exists():
        return base
    for index in range(1, 10000):
        candidate = base.with_name(base.name + ".%d" % index)
        if not candidate.exists():
            return candidate
    return base.with_name(base.name + "." + uuid.uuid4().hex)


def decode_returncode(returncode):
    """Return a JSON-friendly description of a Python subprocess return code."""
    if returncode is None:
        return {"return_code": None, "description": "not terminated"}
    if returncode < 0:
        number = -returncode
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = "SIG%d" % number
        return {
            "return_code": returncode,
            "signal": number,
            "signal_name": name,
            "description": "terminated by signal %d (%s)" % (number, name),
        }
    return {
        "return_code": returncode,
        "exit_code": returncode,
        "description": "exited with code %d" % returncode,
    }


def parse_input_script(script):
    """Validate RT_INPUT_SCRIPT syntax and return normalized entries; raises ValueError."""
    if not script or not isinstance(script, str):
        raise ValueError("input script is empty")
    entries = []
    for raw in script.split(","):
        item = raw.strip()
        if not item:
            raise ValueError("input script contains an empty item")
        if ":" not in item:
            raise ValueError("input script item %r is missing ':'" % item)
        delay, action = item.split(":", 1)
        if not re.fullmatch(r"\d+", delay):
            raise ValueError("input script delay %r is not a non-negative integer" % delay)
        if not action:
            raise ValueError("input script action is empty")
        if action.startswith("shot="):
            if len(action) <= 5:
                raise ValueError("input script screenshot action has no path")
        elif action not in INPUT_NAMES and not re.fullmatch(r"\d+", action):
            raise ValueError("input script action %r is not supported" % action)
        entries.append((int(delay), action))
    return entries


def build_capture_env(args, output):
    env = os.environ.copy()
    for key in (
        "SteamAppId", "SteamGameId", "SteamOverlayGameId", "MT8_GUEST_AOT_DIR",
        "MT8_HISTORICAL_METAL4_LIBRARY", "MT8_DUMP_PROTECT_REGION", "MT8_NATIVE_RENDERER_ONLY",
        "MAGE_MVK_ALLOW_UNSUPPORTED_FEATURES", "MVK_CONFIG_FAKE_GEOMETRY_SHADER",
        "MVK_CONFIG_FAKE_SHADER_BUFFER_INT64_ATOMICS", "MVK_CONFIG_FAKE_SHADER_CULL_DISTANCE",
        "MAGE_MVK_ENABLE_PRIVATE_SPARSE_BUFFERS", "MT8_STEAM_OFFLINE", "MT8_STEAM_API",
        "RT_GRAPHICS", "MT8_NATIVE_GUEST", "MT8_RENDERER_MODE",
    ):
        env.pop(key, None)
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
    env.update({
        "MT8_RENDERER_MODE": "historical",
        "MT8_NATIVE_GUEST": "0",
        "MT8_VULKAN_DIRECT_LIBRARY": str(args.moltenvk.resolve()),
        "MT8_SHADER_DUMP_DIR": str(output.resolve()),
        "MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING": "1",
        "MAGE_MVK_ALLOW_UNSUPPORTED_FEATURES": "1",
        "MAGE_MVK_RGB9E5_BLEND": "1",
        "MAGE_MVK_ENABLE_PRIVATE_SPARSE_BUFFERS": "1",
        "RT_LOGTIME": "1",
        "RT_INPUT_SCRIPT": args.input_script,
    })
    return env


def validate_capture_config(args, output, boot, run_dir):
    issues = []
    if args.seconds <= 0:
        issues.append("--seconds must be positive")
    if args.attempts < 1:
        issues.append("--attempts must be at least 1")
    if args.min_modules < 1:
        issues.append("--min-modules must be at least 1")
    if args.stable_modules < args.min_modules:
        issues.append("--stable-modules must be >= --min-modules")
    try:
        parse_input_script(args.input_script)
    except ValueError as exc:
        issues.append("RT_INPUT_SCRIPT is invalid: %s" % exc)
    if output.resolve() == run_dir.resolve():
        issues.append("capture output directory and run directory must differ")
    env = build_capture_env(args, output)
    expected = {
        "MT8_RENDERER_MODE": "historical",
        "MT8_NATIVE_GUEST": "0",
        "MT8_VULKAN_DIRECT_LIBRARY": str(args.moltenvk.resolve()),
        "MT8_SHADER_DUMP_DIR": str(output.resolve()),
    }
    for key, value in expected.items():
        if env.get(key) != value:
            issues.append("capture environment %s=%r (expected %r)" % (key, env.get(key), value))
    for forbidden in (
        "SteamAppId", "SteamGameId", "SteamOverlayGameId", "MT8_GUEST_AOT_DIR",
        "MT8_HISTORICAL_METAL4_LIBRARY", "MT8_DUMP_PROTECT_REGION", "MT8_STEAM_OFFLINE",
        "MT8_STEAM_API", "RT_GRAPHICS",
    ):
        if forbidden in env:
            issues.append("capture environment still contains conflicting variable %s" % forbidden)
    if boot.resolve() == args.game.resolve() / "DOOMTheDarkAges.exe":
        issues.append("capture executable must be the bootstrap build/boot, not the guest game executable")
    return issues


def run_tool(command, timeout=30):
    try:
        completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
                                   universal_newlines=True)
        return completed.returncode, completed.stdout or "", completed.stderr or ""
    except OSError as exc:
        return None, "", "%s (errno %s)" % (exc, getattr(exc, "errno", None))
    except subprocess.TimeoutExpired:
        return None, "", "timed out after %s s" % timeout


def lipo_archs(path):
    rc, out, err = run_tool(["/usr/bin/lipo", "-archs", str(path)])
    if rc != 0:
        return None, (err or out).strip() or "lipo failed"
    return [part for part in out.split() if part], ""


def otool_install_name(path):
    rc, out, err = run_tool(["/usr/bin/otool", "-D", str(path)])
    if rc != 0:
        return None
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if len(lines) >= 2:
        return lines[1]
    return None


def otool_dependencies(path):
    rc, out, err = run_tool(["/usr/bin/otool", "-L", str(path)])
    if rc != 0:
        return None, (err or out).strip() or "otool failed"
    own_name = otool_install_name(path)
    deps = []
    lines = out.splitlines()
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        dep = line.split(" (", 1)[0].strip()
        if dep and dep != own_name:
            deps.append(dep)
    return deps, ""


def otool_rpaths(path):
    rc, out, err = run_tool(["/usr/bin/otool", "-l", str(path)])
    if rc != 0:
        return []
    rpaths = []
    lines = out.splitlines()
    for index, line in enumerate(lines):
        if "cmd LC_RPATH" in line:
            for follow in lines[index + 1:index + 6]:
                match = re.search(r"path\s+(.+?)\s+\(offset", follow)
                if match:
                    rpaths.append(match.group(1))
                    break
    return rpaths


SYSTEM_DYLIB_PREFIXES = (
    "/usr/lib/",
    "/System/Library/",
    "/System/iOSSupport/",
    "/Library/Apple/System/Library/",
)


def resolve_dependency(dep, executable, rpaths):
    exe_dir = executable.parent
    candidates = []
    if dep.startswith(SYSTEM_DYLIB_PREFIXES):
        # macOS system libraries live in the dyld shared cache and normally have no file on disk.
        return Path(dep), ""
    if dep.startswith("/"):
        candidates.append(Path(dep))
    elif dep.startswith("@loader_path/"):
        candidates.append(exe_dir / dep[len("@loader_path/"):])
    elif dep.startswith("@executable_path/"):
        candidates.append(exe_dir / dep[len("@executable_path/"):])
    elif dep.startswith("@rpath/"):
        tail = dep[len("@rpath/"):]
        for rpath in rpaths:
            base = rpath
            base = base.replace("@loader_path", str(exe_dir)).replace("@executable_path", str(exe_dir))
            if not base.startswith("/"):
                base = str(exe_dir / base)
            candidates.append(Path(base) / tail)
    else:
        candidates.append(exe_dir / dep)
    for candidate in candidates:
        if candidate.is_file():
            return candidate, ""
    return None, "missing dependency %s (tried %s)" % (dep, ", ".join(str(c) for c in candidates) or "no candidates")


def verify_architecture(path, host_arch, label):
    archs, err = lipo_archs(path)
    if archs is None:
        return False, "%s architecture could not be read: %s" % (label, err)
    wanted = host_arch
    if host_arch in ("arm64", "arm64e"):
        wanted = "arm64"
    if wanted not in archs:
        return False, "%s architecture %s is not compatible with host %s" % (label, ",".join(archs), host_arch)
    return True, "%s architecture %s matches host %s" % (label, ",".join(archs), host_arch)


def verify_dependencies(path, label):
    deps, err = otool_dependencies(path)
    if deps is None:
        return False, "%s dynamic libraries could not be read: %s" % (label, err)
    rpaths = otool_rpaths(path)
    missing = []
    for dep in deps:
        resolved, reason = resolve_dependency(dep, path, rpaths)
        if resolved is None:
            missing.append(reason)
    if missing:
        return False, "%s missing required dynamic librar%s: %s" % (label, "y" if len(missing) == 1 else "ies",
                                                                     "; ".join(missing))
    return True, "%s has %d resolvable dynamic libraries" % (label, len(deps))


def verify_signature(path, label):
    rc, out, err = run_tool(["/usr/bin/codesign", "--verify", "--strict", "--verbose=2", str(path)])
    if rc != 0:
        detail = (err or out).strip().splitlines()[-1] if (err or out).strip() else "codesign failed"
        return False, "%s code signature is invalid: %s" % (label, detail)
    return True, "%s code signature is valid" % label


def writable_dir(path, label):
    path = Path(path)
    if path.exists() and not path.is_dir():
        return False, "%s path %s is not a directory" % (label, path)
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return False, "%s directory %s cannot be created: %s" % (label, path, exc)
    if not path.is_dir():
        return False, "%s path %s is not a directory" % (label, path)
    try:
        fd, probe = tempfile.mkstemp(prefix=".mt8-write-probe-", dir=str(path))
        os.close(fd)
        os.unlink(probe)
    except OSError as exc:
        return False, "%s directory %s is not writable: %s" % (label, path, exc)
    return True, "%s directory %s is writable" % (label, path)


def nearest_existing_parent(path):
    path = Path(path).resolve()
    for candidate in [path] + list(path.parents):
        if candidate.exists():
            return candidate
    return Path("/")


def steam_paths():
    steam = Path.home() / "Library/Application Support/Steam"
    app = steam / "Steam.AppBundle/Steam/Contents/MacOS"
    return {
        "steam": steam,
        "steamclient": app / "steamclient.dylib",
        "steam_api": app / "Frameworks/Steam Helper.app/Contents/MacOS/libsteam_api.dylib",
    }


def steam_running():
    for pattern in ("Steam.AppBundle/Steam/Contents/MacOS/steam_osx", "steam_osx"):
        rc, out, err = run_tool(["/usr/bin/pgrep", "-f", pattern], timeout=5)
        if rc == 0 and out.strip():
            return True, "Steam is running (pids %s)" % out.strip().replace("\n", ",")
    return False, "Steam process steam_osx is not running"


def run_preflight(args, boot, output, log_dir, run_dir, runtime_log):
    """Validate every deterministic capture prerequisite. Returns a JSON-serializable report."""
    checks = []

    def add(name, ok, detail, action=None):
        entry = {"name": name, "ok": bool(ok), "detail": detail}
        if not ok and action:
            entry["action"] = action
        checks.append(entry)
        return bool(ok)

    host_arch = platform.machine()
    boot_ok = add("build/boot exists", boot.is_file(), "found %s" % boot if boot.is_file()
                  else "missing capture executable %s" % boot,
                  "Run the conversion build step that compiles build/boot before capturing shaders.")
    if boot_ok:
        add("build/boot is executable", os.access(str(boot), os.X_OK), "executable" if os.access(str(boot), os.X_OK)
            else "build/boot is not executable", "Check file permissions on %s." % boot)
        ok, detail = verify_architecture(boot, host_arch, "build/boot")
        add("build/boot architecture", ok, detail, "Rebuild build/boot for %s." % host_arch)
        ok, detail = verify_dependencies(boot, "build/boot")
        add("build/boot dynamic libraries", ok, detail, "Install or rebuild the missing build/boot dependency.")
        ok, detail = verify_signature(boot, "build/boot")
        add("build/boot signature", ok, detail, "Rebuild/sign build/boot on this Mac.")

    moltenvk = args.moltenvk.resolve()
    mv_ok = add("MoltenVK exists", moltenvk.is_file(), "found %s" % moltenvk if moltenvk.is_file()
                else "missing bundled MoltenVK library %s" % moltenvk,
                "Restore the bundled libMoltenVK.1.4.3.dylib or rebuild the converter app.")
    if mv_ok:
        ok, detail = verify_architecture(moltenvk, host_arch, "MoltenVK")
        add("MoltenVK architecture", ok, detail, "Replace the bundled MoltenVK with an Apple Silicon arm64 build.")
        ok, detail = verify_dependencies(moltenvk, "MoltenVK")
        add("MoltenVK dependencies", ok, detail, "Restore missing MoltenVK system dependencies.")
        ok, detail = verify_signature(moltenvk, "MoltenVK")
        add("MoltenVK signature", ok, detail, "Re-sign or replace the bundled MoltenVK library.")

    game = args.game.resolve()
    exe = game / "DOOMTheDarkAges.exe"
    bink = game / "bink2w64.dll"
    game_ok = add("game executable exists", game.is_dir() and exe.is_file(), "found %s" % exe if exe.is_file()
                  else "missing DOOMTheDarkAges.exe under %s" % game,
                  "Select the DOOM: The Dark Ages folder containing DOOMTheDarkAges.exe.")
    if game_ok:
        try:
            exe_sha = sha256_file(exe)
        except OSError as exc:
            exe_sha = None
            add("game executable hash", False, "could not read %s: %s" % (exe, exc),
                "Check file permissions and restart Steam if the game is still updating.")
        if exe_sha is not None:
            add("game executable hash", exe_sha == SUPPORTED_GAME_EXE_SHA,
                "DOOMTheDarkAges.exe SHA-256 %s" % exe_sha if exe_sha == SUPPORTED_GAME_EXE_SHA
                else "unsupported DOOMTheDarkAges.exe SHA-256 %s (expected %s)" % (exe_sha, SUPPORTED_GAME_EXE_SHA),
                "Verify the Steam installation for build 27066359 in Steam > Properties > Installed Files.")
    bink_ok = add("game bink2w64.dll exists", bink.is_file(), "found %s" % bink if bink.is_file()
                  else "missing bink2w64.dll under %s" % game,
                  "Verify the Steam installation for DOOM: The Dark Ages.")
    if bink_ok:
        try:
            bink_sha = sha256_file(bink)
            add("game bink2w64.dll hash", bink_sha == SUPPORTED_BINK_SHA,
                "bink2w64.dll SHA-256 %s" % bink_sha if bink_sha == SUPPORTED_BINK_SHA
                else "unsupported bink2w64.dll SHA-256 %s (expected %s)" % (bink_sha, SUPPORTED_BINK_SHA),
                "Verify the Steam installation for build 27066359 in Steam > Properties > Installed Files.")
        except OSError as exc:
            add("game bink2w64.dll hash", False, "could not read %s: %s" % (bink, exc),
                "Check file permissions on the game folder.")

    ok, detail = writable_dir(output, "capture output")
    add("capture output writable", ok, detail, "Choose a writable capture output directory.")
    ok, detail = writable_dir(log_dir, "capture log")
    add("capture log directory writable", ok, detail, "Ensure the converter build workspace is writable.")
    ok, detail = writable_dir(run_dir, "capture run")
    add("capture run directory writable", ok, detail, "Ensure the converter build workspace is writable.")
    ok, detail = writable_dir(runtime_log.parent, "runtime log")
    add("runtime log directory writable", ok, detail,
        "Ensure ~/Library/Logs (or the configured runtime log directory) is writable.")

    disk_parent = nearest_existing_parent(output)
    try:
        free_bytes = shutil.disk_usage(str(disk_parent)).free
        add("available disk space", free_bytes >= MIN_FREE_BYTES,
            "%d MiB free at %s (need at least %d MiB)" % (free_bytes // (1024 * 1024), disk_parent,
                                                          MIN_FREE_BYTES // (1024 * 1024)),
            "Free disk space before capturing shaders.")
    except OSError as exc:
        add("available disk space", False, "could not determine free space: %s" % exc,
            "Check that the capture output volume is mounted and accessible.")

    steam_ok, steam_detail = steam_running()
    add("Steam client running", steam_ok, steam_detail,
        "Start Steam for Mac, sign in to the account that owns DOOM: The Dark Ages and retry.")
    paths = steam_paths()
    for key, label, action in (
        ("steamclient", "Steam client library (steamclient.dylib)", "Repair/update the Steam client installation."),
        ("steam_api", "Steam ownership library (libsteam_api.dylib)", "Repair/update the Steam client installation."),
    ):
        lib = paths[key]
        lib_ok = add(label + " exists", lib.is_file(), "found %s" % lib if lib.is_file()
                     else "missing %s" % lib, action)
        if lib_ok:
            ok, detail = verify_architecture(lib, host_arch, label)
            add(label + " architecture", ok, detail, action)
    add("Steam ownership mode", "MT8_STEAM_OFFLINE" not in os.environ and "MT8_STEAM_API" not in os.environ,
        "ownership verification is active (offline/override variables are stripped for capture)",
        "Unset MT8_STEAM_OFFLINE/MT8_STEAM_API so Steam ownership verification can run.")

    config_issues = validate_capture_config(args, output, boot, run_dir)
    add("historical capture runtime configuration", not config_issues,
        "renderer=historical, native_guest=0, direct MoltenVK library and dump directory are set consistently"
        if not config_issues else "; ".join(config_issues),
        "Fix the capture configuration/environment variables listed above.")

    report = {
        "schema_version": SCHEMA_VERSION,
        "checked_at": now_iso(),
        "ok": all(item["ok"] for item in checks),
        "host_architecture": host_arch,
        "checks": checks,
        "errors": [item for item in checks if not item["ok"]],
    }
    return report


def preflight_text(report):
    lines = []
    for item in report.get("checks", []):
        prefix = "OK  " if item.get("ok") else "ERR "
        line = prefix + item.get("name", "check") + ": " + item.get("detail", "")
        if not item.get("ok") and item.get("action"):
            line += " -> " + item["action"]
        lines.append(line)
    return "\n".join(lines)


def file_signature(path):
    try:
        st = os.stat(path)
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def read_fresh_runtime_log(runtime_log, pre_signature, dest_path):
    """Copy only output produced by this attempt; never copy a stale pre-existing log."""
    runtime_log = Path(runtime_log)
    dest_path = Path(dest_path)
    if not runtime_log.is_file():
        dest_path.write_bytes(b"")
        return False, ""
    post = file_signature(runtime_log)
    if post is None or (pre_signature is not None and post == pre_signature):
        dest_path.write_bytes(b"")
        return False, ""
    try:
        raw = runtime_log.read_bytes()
    except OSError:
        dest_path.write_bytes(b"")
        return False, ""
    if pre_signature is not None and post[0] == pre_signature[0] and post[1] == pre_signature[1] \
            and post[2] >= pre_signature[2] and pre_signature[2] <= len(raw):
        fresh = raw[pre_signature[2]:]
    else:
        fresh = raw
    dest_path.write_bytes(fresh)
    return True, fresh.decode("utf-8", errors="replace")


def preserve_preexisting_runtime_log(runtime_log, log_dir):
    runtime_log = Path(runtime_log)
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if not runtime_log.is_file():
        return None, None
    saved = unique_path(log_dir / "capture-preexisting-runtime.log")
    try:
        shutil.copyfile(str(runtime_log), str(saved))
    except OSError:
        return None, file_signature(runtime_log)
    return str(saved), file_signature(runtime_log)


def archive_previous_capture_logs(log_dir):
    """Keep earlier capture diagnostics when a new capture run starts in the same workspace."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for pattern in ("capture-attempt-*", "capture-summary.json", "capture.log", "capture-console.log",
                    "capture-runtime.log", "capture-preflight.json"):
        names.extend(log_dir.glob(pattern))
    existing = sorted(set(p for p in names if p.is_file()))
    if not existing:
        return None
    archive = log_dir / "capture-archive" / time.strftime("%Y%m%d-%H%M%S", time.gmtime()) / ("pid%d" % os.getpid())
    archive = unique_path(archive)
    archive.mkdir(parents=True, exist_ok=True)
    for path in existing:
        try:
            shutil.move(str(path), str(archive / path.name))
        except OSError:
            pass
    return str(archive)


def runtime_content_initialized(text):
    return bool(RUNTIME_INITIALIZED_RE.search(text or ""))


def attempt_paths(log_dir, attempt):
    stem = "capture-attempt-%02d" % attempt
    return {
        "console": Path(log_dir) / (stem + "-console.log"),
        "runtime": Path(log_dir) / (stem + "-runtime.log"),
        "status": Path(log_dir) / (stem + "-status.json"),
    }


def capture_attempt(args, attempt, project, boot, output, log_dir, runtime_log):
    """Launch one capture attempt, preserving its complete diagnostics and return status."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = attempt_paths(log_dir, attempt)
    game_log = runtime_log
    run_dir = project / "build" / "capture-run"
    if run_dir.exists():
        shutil.rmtree(str(run_dir), ignore_errors=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "steam_appid.txt").write_text("3017860")
    command = [str(boot), str(args.game.resolve() / "DOOMTheDarkAges.exe"), str(args.game.resolve()),
               "+logFile", "0"]

    # Preserve any pre-existing runtime log once in main(); for every attempt record only its
    # starting signature so stale output is never mistaken for this attempt's runtime output.
    pre_attempt_sig = file_signature(game_log)
    pre_existing_log = None
    start_wall = time.time()
    start_mono = time.monotonic_ns()
    launch_exception = None
    process = None
    stdout_handle = None
    env = build_capture_env(args, output)
    started_iso = now_iso()
    termination_signals = []
    stop_reason = "unknown"
    ingame_epoch = None
    first_shader_observed_mono = None

    try:
        stdout_handle = open(str(paths["console"]), "wb")
        try:
            process = subprocess.Popen(command, cwd=str(run_dir), env=env, stdin=subprocess.DEVNULL,
                                       stdout=stdout_handle, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            launch_exception = {
                "errno": getattr(exc, "errno", None),
                "errno_name": errno.errorcode.get(getattr(exc, "errno", None), None),
                "message": str(exc),
            }
            try:
                stdout_handle.write(("launch exception: %s\n" % exc).encode("utf-8", errors="replace"))
            except OSError:
                pass
            try:
                stdout_handle.flush()
            except OSError:
                pass

        last_count = 0
        last_change = start_mono
        if process is not None:
            poll_interval = max(0.02, float(args.poll_interval))
            while True:
                now_mono = time.monotonic_ns()
                elapsed = (now_mono - start_mono) / 1_000_000_000.0
                if process.poll() is not None:
                    stop_reason = "process_exited"
                    break
                spv_files = sorted(output.glob("*.spv"))
                count = len(spv_files)
                if count > 0 and first_shader_observed_mono is None:
                    first_shader_observed_mono = now_mono
                if count != last_count:
                    last_count = count
                    last_change = now_mono
                if ingame_epoch is None and game_log.is_file():
                    try:
                        tail = game_log.read_text(errors="replace")[-250000:]
                        if "GAME_STATE_INGAME" in tail:
                            ingame_epoch = time.time()
                            print("capture: attempt %d reached GAME_STATE_INGAME after %.2f s; allowing %.0f s "
                                  "for gameplay shaders" % (attempt, time.time() - start_wall,
                                                            args.gameplay_grace), flush=True)
                    except OSError:
                        pass
                if ingame_epoch is not None and time.time() - ingame_epoch > args.gameplay_grace:
                    stop_reason = "reached_gameplay"
                    break
                if ingame_epoch is None and count >= args.stable_modules \
                        and (now_mono - last_change) / 1_000_000_000.0 > args.stabilize_seconds:
                    stop_reason = "shader_set_stabilized"
                    print("capture: attempt %d shader set stabilized at %d modules after %.2f s" %
                          (attempt, count, elapsed), flush=True)
                    break
                if elapsed >= args.seconds:
                    stop_reason = "time_limit"
                    break
                time.sleep(min(poll_interval, max(0.01, args.seconds - elapsed)))

            if process.poll() is None:
                termination_signals.append("SIGTERM")
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=args.terminate_timeout)
                except subprocess.TimeoutExpired:
                    termination_signals.append("SIGKILL")
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
        else:
            stop_reason = "launch_exception"
    finally:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if stdout_handle is not None:
            try:
                stdout_handle.close()
            except OSError:
                pass

    elapsed_seconds = (time.monotonic_ns() - start_mono) / 1_000_000_000.0
    finished_iso = now_iso()
    returncode = process.returncode if process is not None else None
    converter_terminated = bool(termination_signals) and process is not None and process.poll() is not None
    launched = process is not None and launch_exception is None
    natural_termination = launched and not converter_terminated and returncode is not None
    decoded = decode_returncode(returncode)
    modules = sorted(output.glob("*.spv"))
    module_count = len(modules)

    # Time to first shader: use the earliest observed poll or the earliest fresh file mtime, clamped to the attempt.
    time_to_first = None
    if module_count > 0:
        candidates = []
        if first_shader_observed_mono is not None:
            candidates.append((first_shader_observed_mono - start_mono) / 1_000_000_000.0)
        for module in modules:
            try:
                delta = module.stat().st_mtime - start_wall
                if -0.05 <= delta <= elapsed_seconds + 0.05:
                    candidates.append(max(0.0, delta))
            except OSError:
                pass
        if candidates:
            time_to_first = round(max(0.0, min(min(candidates), elapsed_seconds)), 6)

    fresh_present, runtime_text = read_fresh_runtime_log(game_log, pre_attempt_sig, paths["runtime"])
    runtime_initialized = fresh_present and runtime_content_initialized(runtime_text)
    exited_before_init = bool(launched and natural_termination and not runtime_initialized)
    if launch_exception:
        returncode_meaning = "launch exception"
    elif converter_terminated:
        returncode_meaning = decoded["description"] + " after converter-requested termination"
    else:
        returncode_meaning = decoded["description"]

    status = {
        "schema_version": SCHEMA_VERSION,
        "attempt": attempt,
        "started_at": started_iso,
        "finished_at": finished_iso,
        "elapsed_seconds": round(elapsed_seconds, 6),
        "started_monotonic": start_mono,
        "command": command,
        "cwd": str(run_dir),
        "launched": launched,
        "launch_exception": launch_exception,
        "return_code": returncode,
        "return_code_description": returncode_meaning,
        "exit_code": decoded.get("exit_code"),
        "signal": decoded.get("signal"),
        "signal_name": decoded.get("signal_name"),
        "converter_terminated": bool(converter_terminated),
        "termination_signals_sent": termination_signals,
        "natural_termination": bool(natural_termination),
        "stop_reason": stop_reason,
        "runtime_initialized": bool(runtime_initialized),
        "exited_before_runtime_initialization": bool(exited_before_init),
        "runtime_log_fresh": bool(fresh_present),
        "shader_modules_captured": module_count,
        "time_to_first_shader_seconds": time_to_first,
        "reached_gameplay": bool(ingame_epoch is not None),
        "console_log": str(paths["console"]),
        "runtime_log": str(paths["runtime"]),
        "pre_existing_runtime_log": pre_existing_log,
        "output_directory": str(output),
    }
    write_json_atomic(paths["status"], status)
    return status


def classify_attempt(status, success):
    """Classify an attempt and decide whether a retry is potentially useful."""
    if success:
        return {"category": "success", "retryable": False, "reason": "capture succeeded"}
    exception = status.get("launch_exception")
    if exception:
        retryable = exception.get("errno") in TRANSIENT_ERRNOS
        return {
            "category": "launch_exception",
            "retryable": bool(retryable),
            "errno": exception.get("errno"),
            "reason": "capture executable launch failed: %s [errno %s/%s]" %
                      (exception.get("message"), exception.get("errno"), exception.get("errno_name")),
        }
    returncode = status.get("return_code")
    if returncode is not None and returncode < 0 and not status.get("converter_terminated"):
        return {
            "category": "terminated_by_signal",
            "retryable": True,
            "reason": "capture process terminated by %s" % status.get("signal_name"),
        }
    if status.get("converter_terminated"):
        if not status.get("runtime_initialized"):
            return {
                "category": "terminated_before_runtime_initialization",
                "retryable": False,
                "reason": "capture process was terminated (%s) before runtime initialization" %
                          ",".join(status.get("termination_signals_sent") or []),
            }
        return {
            "category": "terminated_%s" % status.get("stop_reason", "by_converter"),
            "retryable": True,
            "reason": "capture pass ended after %.2f s (%s) with only %d modules" %
                      (status.get("elapsed_seconds", 0.0), status.get("stop_reason"),
                       status.get("shader_modules_captured", 0)),
        }
    if not status.get("runtime_initialized"):
        return {
            "category": "exited_before_runtime_initialization",
            "retryable": False,
            "reason": "capture executable %s before runtime initialization" %
                      (status.get("return_code_description") or "exited"),
        }
    return {
        "category": "runtime_initialized_early_exit",
        "retryable": True,
        "reason": "capture runtime %s after %.2f s with only %d modules" %
                  (status.get("return_code_description"), status.get("elapsed_seconds", 0.0),
                   status.get("shader_modules_captured", 0)),
    }


def describe_attempt(status):
    if status.get("launch_exception"):
        exc = status["launch_exception"]
        return "launch failed: %s [errno %s/%s]" % (exc.get("message"), exc.get("errno"), exc.get("errno_name"))
    desc = "attempt %d: %s in %.3f s" % (status.get("attempt", 0), status.get("return_code_description", "?"),
                                         status.get("elapsed_seconds", 0.0))
    if status.get("converter_terminated"):
        desc += " (converter requested %s)" % ",".join(status.get("termination_signals_sent") or [])
    desc += "; modules=%d" % status.get("shader_modules_captured", 0)
    if status.get("time_to_first_shader_seconds") is not None:
        desc += "; first_shader=%.3fs" % status["time_to_first_shader_seconds"]
    else:
        desc += "; first_shader=none"
    desc += "; runtime_initialized=%s" % ("yes" if status.get("runtime_initialized") else "no")
    if status.get("exited_before_runtime_initialization"):
        desc += "; exited_before_runtime_initialization=yes"
    if status.get("reached_gameplay"):
        desc += "; reached_gameplay=yes"
    return desc


def write_compat_logs(log_dir, summary, latest_status=None):
    log_dir = Path(log_dir)
    attempts = summary.get("attempts", [])
    lines = []
    lines.append("Mac Tech 8 shader capture summary")
    lines.append("started_at=%s finished_at=%s elapsed=%.3fs" %
                 (summary.get("started_at"), summary.get("finished_at"), summary.get("elapsed_seconds", 0.0)))
    lines.append("outcome=%s" % summary.get("outcome"))
    if summary.get("failure_category"):
        lines.append("failure_category=%s" % summary["failure_category"])
    if summary.get("failure_message"):
        lines.append("failure_message=%s" % summary["failure_message"])
    if summary.get("preflight_archived"):
        lines.append("preflight_archived=%s" % summary["preflight_archived"])
    lines.append("pre_existing_runtime_log=%s" % summary.get("pre_existing_runtime_log"))
    for index, attempt in enumerate(attempts, 1):
        lines.append("")
        lines.append("[attempt %d]" % index)
        lines.append(describe_attempt(attempt))
        if attempt.get("classification"):
            lines.append("classification=%s retryable=%s reason=%s" %
                         (attempt["classification"].get("category"), attempt["classification"].get("retryable"),
                          attempt["classification"].get("reason")))
        lines.append("console_log=%s" % attempt.get("console_log"))
        lines.append("runtime_log=%s" % attempt.get("runtime_log"))
        lines.append("status_json=%s" % attempt.get("status_json"))
        lines.append("command=%s" % " ".join(attempt.get("command") or []))
    preflight = summary.get("preflight")
    if preflight:
        lines.append("")
        lines.append("[preflight] ok=%s" % preflight.get("ok"))
        for item in preflight.get("checks", []):
            prefix = "OK  " if item.get("ok") else "ERR "
            lines.append(prefix + item.get("name", "check") + ": " + item.get("detail", ""))
    text = "\n".join(lines) + "\n"
    console_dest = log_dir / "capture-console.log"
    if latest_status and Path(latest_status.get("console_log", "")).is_file():
        shutil.copyfile(latest_status["console_log"], str(console_dest))
    elif not console_dest.exists():
        console_dest.write_bytes(b"preflight failed; capture process was not launched\n" if summary.get("outcome") == "preflight_failed" else b"")
    runtime_dest = log_dir / "capture-runtime.log"
    if latest_status and Path(latest_status.get("runtime_log", "")).is_file():
        shutil.copyfile(latest_status["runtime_log"], str(runtime_dest))
    elif not runtime_dest.exists():
        runtime_dest.write_bytes(b"")
    (log_dir / "capture.log").write_text(text)
    return text


def build_summary(args, started_at, started_mono, preflight, pre_existing_log, archive_dir):
    return {
        "schema_version": SCHEMA_VERSION,
        "started_at": started_at,
        "finished_at": now_iso(),
        "elapsed_seconds": round((time.monotonic_ns() - started_mono) / 1_000_000_000.0, 6),
        "project": str(args.project.resolve()),
        "game": str(args.game.resolve()),
        "output": str(args.output.resolve()),
        "moltenvk": str(args.moltenvk.resolve()),
        "preflight": preflight,
        "attempt_limit": args.attempts,
        "attempts": [],
        "final_shader_modules": 0,
        "total_shader_modules": 0,
        "outcome": "in_progress",
        "failure_category": None,
        "failure_message": None,
        "pre_existing_runtime_log": pre_existing_log,
        "previous_capture_archive": archive_dir,
        "legacy_logs": {
            "capture.log": str(Path(args.project.resolve()) / "build/logs/capture.log"),
            "capture-console.log": str(Path(args.project.resolve()) / "build/logs/capture-console.log"),
            "capture-runtime.log": str(Path(args.project.resolve()) / "build/logs/capture-runtime.log"),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--moltenvk", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seconds", type=int, default=int(os.environ.get("MT8_CAPTURE_SECONDS", "200")))
    parser.add_argument("--input-script", default=os.environ.get("MT8_CAPTURE_INPUT_SCRIPT", DEFAULT_INPUT_SCRIPT))
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--runtime-log", type=Path, default=Path.home() / "Library/Logs/MacTech8.log",
                        help="runtime log path (default: ~/Library/Logs/MacTech8.log)")
    parser.add_argument("--min-modules", type=int, default=100)
    parser.add_argument("--stable-modules", type=int, default=500)
    parser.add_argument("--stabilize-seconds", type=float, default=DEFAULT_STABILIZE_SECONDS)
    parser.add_argument("--gameplay-grace", type=float, default=DEFAULT_GAMEPLAY_GRACE_SECONDS)
    parser.add_argument("--poll-interval", type=float, default=0.25)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--terminate-timeout", type=float, default=10.0)
    args = parser.parse_args(argv)

    project = args.project.resolve()
    args.project = project
    args.game = args.game.resolve()
    args.output = args.output.resolve()
    args.moltenvk = args.moltenvk.resolve()
    boot = project / "build" / "boot"
    output = args.output
    log_dir = project / "build" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    runtime_log = args.runtime_log
    run_dir = project / "build" / "capture-run"

    started_at = now_iso()
    started_mono = time.monotonic_ns()
    archive_dir = archive_previous_capture_logs(log_dir)
    pre_existing_log, _ = preserve_preexisting_runtime_log(runtime_log, log_dir)

    preflight = run_preflight(args, boot, output, log_dir, run_dir, runtime_log)
    write_json_atomic(log_dir / "capture-preflight.json", preflight)
    summary = build_summary(args, started_at, started_mono, preflight, pre_existing_log, archive_dir)
    summary["preflight_archived"] = archive_dir
    if not preflight.get("ok"):
        text = preflight_text(preflight)
        summary["outcome"] = "preflight_failed"
        summary["failure_category"] = "preflight"
        summary["failure_message"] = "; ".join("%s: %s" % (e["name"], e["detail"]) for e in preflight["errors"])
        write_compat_logs(log_dir, summary, None)
        write_json_atomic(log_dir / "capture-summary.json", summary)
        print("capture: preflight failed; no capture process was launched.", file=sys.stderr)
        for line in text.splitlines():
            if line.startswith("ERR "):
                print(line, file=sys.stderr)
        return EXIT_PREFLIGHT

    last_status = None
    final_modules = 0
    for attempt in range(1, max(1, args.attempts) + 1):
        if attempt > 1 and args.retry_delay > 0:
            time.sleep(args.retry_delay)
        if output.exists():
            shutil.rmtree(str(output), ignore_errors=True)
        output.mkdir(parents=True, exist_ok=True)
        status = capture_attempt(args, attempt, project, boot, output, log_dir, runtime_log)
        success = (status["shader_modules_captured"] >= args.min_modules and
                   (status.get("reached_gameplay") or status["shader_modules_captured"] >= args.stable_modules))
        classification = classify_attempt(status, success)
        status["status_json"] = str(attempt_paths(log_dir, attempt)["status"])
        status["classification"] = classification
        # Rewrite the attempt status after classification is known.
        write_json_atomic(attempt_paths(log_dir, attempt)["status"], status)
        summary["attempts"].append(status)
        final_modules = status["shader_modules_captured"]
        summary["final_shader_modules"] = final_modules
        summary["total_shader_modules"] = sum(a.get("shader_modules_captured", 0) for a in summary["attempts"])
        summary["finished_at"] = now_iso()
        summary["elapsed_seconds"] = round((time.monotonic_ns() - started_mono) / 1_000_000_000.0, 6)
        print("capture: " + describe_attempt(status) + "; classification=" + classification["category"], flush=True)
        last_status = status
        write_compat_logs(log_dir, summary, last_status)
        if success:
            summary["outcome"] = "success"
            summary["failure_category"] = None
            summary["failure_message"] = None
            summary["finished_at"] = now_iso()
            summary["elapsed_seconds"] = round((time.monotonic_ns() - started_mono) / 1_000_000_000.0, 6)
            write_compat_logs(log_dir, summary, last_status)
            write_json_atomic(log_dir / "capture-summary.json", summary)
            print("capture: saved %d distinct SPIR-V modules" % final_modules, flush=True)
            return 0
        if not classification.get("retryable") or attempt >= args.attempts:
            break
        print("capture: attempt %d failed transiently (%s); retrying with a clean directory..." %
              (attempt, classification["reason"]), flush=True)
        write_json_atomic(log_dir / "capture-summary.json", summary)

    summary["outcome"] = "failed"
    summary["failure_category"] = last_status.get("classification", {}).get("category", "capture_failed")
    summary["failure_message"] = last_status.get("classification", {}).get("reason", "capture failed")
    summary["finished_at"] = now_iso()
    summary["elapsed_seconds"] = round((time.monotonic_ns() - started_mono) / 1_000_000_000.0, 6)
    write_compat_logs(log_dir, summary, last_status)
    write_json_atomic(log_dir / "capture-summary.json", summary)
    print("capture: FAILED (%s): %s" % (summary["failure_category"], summary["failure_message"]), file=sys.stderr)
    if last_status:
        print("capture: final attempt: " + describe_attempt(last_status), file=sys.stderr)
        print("capture: logs: %s, %s, %s" %
              (last_status.get("console_log"), last_status.get("runtime_log"), last_status.get("status_json")),
              file=sys.stderr)
        for label, path in (("console", last_status.get("console_log")), ("runtime", last_status.get("runtime_log"))):
            try:
                tail = Path(path).read_text(errors="replace")[-2000:]
            except OSError:
                tail = ""
            if tail.strip():
                print("capture: --- last %s log ---\n%s" % (label, tail), file=sys.stderr)
    return EXIT_CAPTURE


if __name__ == "__main__":
    sys.exit(main())
