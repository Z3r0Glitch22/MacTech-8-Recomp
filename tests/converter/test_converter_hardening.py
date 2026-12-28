#!/usr/bin/env python3
"""Regression tests for converter capture diagnostics, preflight, framework management and diagnostics export.

Run with:
    PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 tests/converter/test_converter_hardening.py -v

Mock subprocesses (tiny Python/shell scripts) make capture failure tests deterministic. Swift workspace/export tests
compile converter/MacTech8Converter.swift once with xcrun swiftc and drive it through headless test hooks.
"""
import contextlib
import hashlib
import io
import json
import os
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "profiles" / "doom-the-dark-ages" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import capture_shaders as capture  # noqa: E402

MOLTENVK = ROOT / "profiles/doom-the-dark-ages/vendor/libMoltenVK.1.4.3.dylib"
MANIFEST_TOOL = ROOT / "converter/make_framework_manifest.py"

SWIFT_REQUIRED = [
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


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_boot(path, python_body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/usr/bin/env python3\n" + python_body)
    path.chmod(0o755)


def make_capture_args(project, game, output, runtime_log, extra=None, moltenvk=None):
    args = [
        "--framework", str(ROOT),
        "--game", str(game),
        "--output", str(output),
        "--moltenvk", str(moltenvk or MOLTENVK),
        "--project", str(project),
        "--runtime-log", str(runtime_log),
        "--poll-interval", "0.05",
        "--retry-delay", "0",
        "--terminate-timeout", "0.5",
        "--stabilize-seconds", "0.2",
        "--gameplay-grace", "0.2",
    ]
    if extra:
        args.extend(extra)
    return args


class CaptureDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mt8 capture test ")
        self.project = Path(self.tmp.name) / "project with spaces"
        self.game = Path(self.tmp.name) / "game with spaces"
        self.output = self.project / "build" / "shader-capture"
        self.runtime_log = Path(self.tmp.name) / "MacTech8-runtime.log"
        self.logs = self.project / "build" / "logs"
        self.game.mkdir(parents=True)
        self.logs.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self, boot_body, extra=None, preflight_ok=True):
        boot = self.project / "build" / "boot"
        if boot_body is not None:
            write_boot(boot, boot_body)
        report = {"schema_version": 1, "checked_at": "test", "ok": preflight_ok, "checks": [], "errors": []}
        argv = make_capture_args(self.project, self.game, self.output, self.runtime_log, extra)
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(capture, "run_preflight", return_value=report), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = capture.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def read_json(self, name):
        return json.loads((self.logs / name).read_text())

    def test_silent_exit_records_return_code_and_does_not_retry(self):
        counter = self.project / "counter.txt"
        body = f"""
import sys
from pathlib import Path
p = Path({str(counter)!r})
n = int(p.read_text()) + 1 if p.exists() else 1
p.write_text(str(n))
sys.exit(0)
"""
        rc, out, err = self.run_main(body, ["--attempts", "2"], preflight_ok=True)
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        self.assertEqual(counter.read_text(), "1", "deterministic silent exit must not be relaunched")
        status = self.read_json("capture-attempt-01-status.json")
        self.assertEqual(status["return_code"], 0)
        self.assertEqual(status["exit_code"], 0)
        self.assertTrue(status["natural_termination"])
        self.assertFalse(status["converter_terminated"])
        self.assertFalse(status["runtime_initialized"])
        self.assertTrue(status["exited_before_runtime_initialization"])
        self.assertGreater(status["elapsed_seconds"], 0.0)
        self.assertIsNone(status["time_to_first_shader_seconds"])
        self.assertEqual(status["classification"]["category"], "exited_before_runtime_initialization")
        self.assertFalse(status["classification"]["retryable"])
        summary = self.read_json("capture-summary.json")
        self.assertEqual(summary["outcome"], "failed")
        self.assertEqual(len(summary["attempts"]), 1)
        self.assertFalse((self.logs / "capture-attempt-02-console.log").exists())
        self.assertIn("exited with code 0", err)
        self.assertNotIn("too few modules", err)
        self.assertTrue((self.logs / "capture.log").exists())
        self.assertTrue((self.logs / "capture-console.log").exists())
        self.assertTrue((self.logs / "capture-runtime.log").exists())

    def test_runtime_initialization_detection_accepts_logtime_prefix(self):
        self.assertTrue(capture.runtime_content_initialized("   0.000 [boot] game folder /tmp/game\n"))
        self.assertTrue(capture.runtime_content_initialized("[rt] game files match the translation\n"))
        self.assertFalse(capture.runtime_content_initialized("   0.000 [debug] just a debug line\n"))

    def test_signal_termination_decodes_signal(self):
        body = "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n"
        rc, out, err = self.run_main(body, ["--attempts", "1"])
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        status = self.read_json("capture-attempt-01-status.json")
        self.assertEqual(status["return_code"], -11)
        self.assertEqual(status["signal"], 11)
        self.assertEqual(status["signal_name"], "SIGSEGV")
        self.assertIn("SIGSEGV", status["return_code_description"])
        self.assertTrue(status["natural_termination"])
        self.assertFalse(status["converter_terminated"])
        self.assertTrue(status["exited_before_runtime_initialization"])
        self.assertEqual(status["classification"]["category"], "terminated_by_signal")
        self.assertTrue(status["classification"]["retryable"])

    def test_converter_requested_termination_is_distinguished(self):
        body = f"""
import os, time
from pathlib import Path
with open({str(self.runtime_log)!r}, "a") as f:
    f.write("[boot] image at 0x140000000 (mock)\\n")
Path(os.environ["MT8_SHADER_DUMP_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["MT8_SHADER_DUMP_DIR"], "aaaaaaaaaaaaaaaa.spv").write_bytes(b"spv")
time.sleep(30)
"""
        self.runtime_log.write_text("stale pre-existing line\\n")
        rc, out, err = self.run_main(body, ["--seconds", "1", "--attempts", "1"])
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        status = self.read_json("capture-attempt-01-status.json")
        self.assertTrue(status["converter_terminated"])
        self.assertFalse(status["natural_termination"])
        self.assertEqual(status["termination_signals_sent"], ["SIGTERM"])
        self.assertEqual(status["stop_reason"], "time_limit")
        self.assertLess(status["return_code"], 0)
        self.assertTrue(status["runtime_initialized"])
        self.assertFalse(status["exited_before_runtime_initialization"])
        self.assertIsNotNone(status["time_to_first_shader_seconds"])
        self.assertEqual(status["classification"]["category"], "terminated_time_limit")
        self.assertTrue(status["classification"]["retryable"])
        saved = list(self.logs.glob("capture-preexisting-runtime.log*"))
        self.assertTrue(saved and "stale pre-existing line" in saved[0].read_text())
        # Fresh runtime log must not contain the stale pre-existing output.
        self.assertNotIn("stale pre-existing line", (self.logs / "capture-attempt-01-runtime.log").read_text())

    def test_first_attempt_diagnostics_preserved_before_silent_second_failure(self):
        counter = self.project / "counter.txt"
        body = f"""
import os, sys
from pathlib import Path
p = Path({str(counter)!r})
n = int(p.read_text()) + 1 if p.exists() else 1
p.write_text(str(n))
if n == 1:
    print("attempt one console diagnostics", flush=True)
    with open({str(self.runtime_log)!r}, "a") as f:
        f.write("[boot] image at 0x140000000 (attempt1)\\n")
    Path(os.environ["MT8_SHADER_DUMP_DIR"], "aaaaaaaaaaaaaaaa.spv").write_bytes(b"spv")
    sys.exit(1)
else:
    sys.exit(0)
"""
        self.runtime_log.write_text("stale pre-existing line\\n")
        rc, out, err = self.run_main(body, ["--attempts", "2"])
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        self.assertEqual(counter.read_text(), "2")
        first = self.read_json("capture-attempt-01-status.json")
        second = self.read_json("capture-attempt-02-status.json")
        self.assertTrue(first["runtime_initialized"])
        self.assertFalse(first["exited_before_runtime_initialization"])
        self.assertEqual(first["classification"]["category"], "runtime_initialized_early_exit")
        self.assertTrue(first["classification"]["retryable"])
        self.assertTrue(second["exited_before_runtime_initialization"])
        self.assertEqual(second["classification"]["category"], "exited_before_runtime_initialization")
        self.assertFalse(second["classification"]["retryable"])
        self.assertEqual(second["return_code"], 0)
        first_console = (self.logs / "capture-attempt-01-console.log").read_text()
        self.assertIn("attempt one console diagnostics", first_console)
        self.assertTrue((self.logs / "capture-attempt-01-runtime.log").read_text().strip())
        self.assertNotIn("stale pre-existing line", (self.logs / "capture-attempt-01-runtime.log").read_text())
        self.assertTrue((self.logs / "capture-attempt-01-console.log").exists())
        self.assertTrue((self.logs / "capture-attempt-02-status.json").exists())
        summary = self.read_json("capture-summary.json")
        self.assertEqual(summary["outcome"], "failed")
        self.assertEqual(len(summary["attempts"]), 2)
        self.assertEqual(summary["final_shader_modules"], 0)
        self.assertEqual(summary["failure_category"], "exited_before_runtime_initialization")
        self.assertIn("attempt 1", (self.logs / "capture.log").read_text())
        self.assertIn("attempt 2", (self.logs / "capture.log").read_text())
        saved = list(self.logs.glob("capture-preexisting-runtime.log*"))
        self.assertTrue(saved and "stale pre-existing line" in saved[0].read_text())

    def test_launch_exception_records_errno_without_retry(self):
        boot = self.project / "build" / "boot"
        if boot.exists():
            boot.unlink()
        rc, out, err = self.run_main(None, ["--attempts", "2"])
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        status = self.read_json("capture-attempt-01-status.json")
        self.assertFalse(status["launched"])
        self.assertEqual(status["launch_exception"]["errno"], 2)
        self.assertEqual(status["launch_exception"]["errno_name"], "ENOENT")
        self.assertIsNone(status["return_code"])
        self.assertEqual(status["classification"]["category"], "launch_exception")
        self.assertFalse(status["classification"]["retryable"])
        self.assertEqual(len(self.read_json("capture-summary.json")["attempts"]), 1)
        self.assertIn("launch failed", err)

    def test_success_records_first_shader_time_and_archives_previous_attempt_logs(self):
        body = f"""
import os
from pathlib import Path
with open({str(self.runtime_log)!r}, "a") as f:
    f.write("[boot] image at 0x140000000 (success)\\n")
Path(os.environ["MT8_SHADER_DUMP_DIR"], "bbbbbbbbbbbbbbbb.spv").write_bytes(b"spv")
"""
        rc, out, err = self.run_main(body, ["--attempts", "1", "--min-modules", "1", "--stable-modules", "1"])
        self.assertEqual(rc, 0)
        status = self.read_json("capture-attempt-01-status.json")
        self.assertEqual(status["return_code"], 0)
        self.assertTrue(status["natural_termination"])
        self.assertTrue(status["runtime_initialized"])
        self.assertIsNotNone(status["time_to_first_shader_seconds"])
        self.assertGreaterEqual(status["time_to_first_shader_seconds"], 0.0)
        self.assertEqual(status["classification"]["category"], "success")
        summary = self.read_json("capture-summary.json")
        self.assertEqual(summary["outcome"], "success")
        self.assertEqual(summary["final_shader_modules"], 1)
        self.assertTrue((self.logs / "capture-console.log").exists())
        self.assertTrue((self.logs / "capture-runtime.log").exists())
        self.assertIn("saved 1 distinct SPIR-V modules", out)
        # A second run archives the previous attempt diagnostics instead of overwriting them.
        rc2, _, _ = self.run_main(body, ["--attempts", "1", "--min-modules", "1", "--stable-modules", "1"])
        self.assertEqual(rc2, 0)
        archive_root = self.logs / "capture-archive"
        archived = list(archive_root.rglob("capture-attempt-01-status.json"))
        self.assertEqual(len(archived), 1)
        self.assertIn("success", archived[0].read_text())


class CapturePreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mt8 preflight test ")
        root = Path(self.tmp.name)
        self.project = root / "project"
        self.game = root / "game"
        self.output = root / "capture output"
        self.runtime_log = root / "MacTech8.log"
        self.log_dir = self.project / "build/logs"
        self.run_dir = self.project / "build/capture-run"
        self.game.mkdir(parents=True)
        (self.game / "DOOMTheDarkAges.exe").write_bytes(b"exe-fixture")
        (self.game / "bink2w64.dll").write_bytes(b"bink-fixture")
        self.exe_sha = sha256_bytes(b"exe-fixture")
        self.bink_sha = sha256_bytes(b"bink-fixture")
        self.boot = self.project / "build/boot"
        write_boot(self.boot, "print('unused mock boot')\n")
        self.moltenvk = root / "libMoltenVK.dylib"
        self.moltenvk.write_bytes(b"moltenvk-fixture")
        self.steam_libs = root / "steamlibs"
        self.steam_libs.mkdir()
        (self.steam_libs / "steamclient.dylib").write_bytes(b"x")
        (self.steam_libs / "libsteam_api.dylib").write_bytes(b"x")
        self.args = SimpleNamespace(
            project=self.project, game=self.game, output=self.output, moltenvk=self.moltenvk,
            input_script=capture.DEFAULT_INPUT_SCRIPT, seconds=10, attempts=1, min_modules=100,
            stable_modules=500, stabilize_seconds=0.2, gameplay_grace=0.2, poll_interval=0.05,
            retry_delay=0, terminate_timeout=1.0,
        )
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.stack.close)
        self.arch_map = {}
        self.stack.enter_context(mock.patch.object(capture, "lipo_archs",
            side_effect=lambda path: (self.arch_map.get(Path(path).name, ["arm64"]), "")))
        self.stack.enter_context(mock.patch.object(capture, "otool_dependencies", return_value=([], "")))
        self.stack.enter_context(mock.patch.object(capture, "otool_rpaths", return_value=[]))
        self.stack.enter_context(mock.patch.object(capture, "verify_signature", return_value=(True, "valid")))
        self.stack.enter_context(mock.patch.object(capture, "steam_running", return_value=(True, "Steam running")))
        self.stack.enter_context(mock.patch.object(capture, "steam_paths", return_value={
            "steam": self.steam_libs, "steamclient": self.steam_libs / "steamclient.dylib",
            "steam_api": self.steam_libs / "libsteam_api.dylib"}))
        self.stack.enter_context(mock.patch.object(capture, "SUPPORTED_GAME_EXE_SHA", self.exe_sha))
        self.stack.enter_context(mock.patch.object(capture, "SUPPORTED_BINK_SHA", self.bink_sha))

    def preflight(self):
        return capture.run_preflight(self.args, self.boot, self.output, self.log_dir, self.run_dir, self.runtime_log)

    def check(self, report, name):
        return next(item for item in report["checks"] if item["name"] == name)

    def test_baseline_preflight_passes(self):
        report = self.preflight()
        self.assertTrue(report["ok"], [e for e in report["errors"]])
        self.assertTrue(self.check(report, "build/boot exists")["ok"])
        self.assertTrue(self.check(report, "MoltenVK architecture")["ok"])
        self.assertTrue(self.check(report, "historical capture runtime configuration")["ok"])

    def test_actual_repo_moltenvk_checks_pass(self):
        self.assertTrue(capture.verify_architecture(MOLTENVK, "arm64", "MoltenVK")[0])
        self.assertTrue(capture.verify_dependencies(MOLTENVK, "MoltenVK")[0])
        self.assertTrue(capture.verify_signature(MOLTENVK, "MoltenVK")[0])

    def test_boot_dependency_failure_is_rejected(self):
        self.stack.enter_context(mock.patch.object(capture, "otool_dependencies",
            side_effect=lambda path: (["/missing/libbootdep.dylib"], "") if Path(path).name == "boot" else ([], "")))
        report = self.preflight()
        item = self.check(report, "build/boot dynamic libraries")
        self.assertFalse(item["ok"])
        self.assertIn("/missing/libbootdep.dylib", item["detail"])

    def test_missing_boot_reports_actionable_error(self):
        self.boot.unlink()
        report = self.preflight()
        self.assertFalse(report["ok"])
        item = self.check(report, "build/boot exists")
        self.assertFalse(item["ok"])
        self.assertIn("missing capture executable", item["detail"])
        self.assertIn("action", item)

    def test_non_executable_boot_is_rejected(self):
        self.boot.chmod(0o644)
        report = self.preflight()
        self.assertFalse(self.check(report, "build/boot is executable")["ok"])

    def test_incompatible_boot_architecture_is_rejected(self):
        self.arch_map["boot"] = ["x86_64"]
        report = self.preflight()
        item = self.check(report, "build/boot architecture")
        self.assertFalse(item["ok"])
        self.assertIn("not compatible with host", item["detail"])

    def test_missing_moltenvk_reports_actionable_error_and_blocks_launch(self):
        marker = Path(self.tmp.name) / "boot-launched"
        write_boot(self.boot, f"from pathlib import Path\nPath({str(marker)!r}).write_text('launched')\n")
        self.moltenvk.unlink()
        report = self.preflight()
        self.assertFalse(report["ok"])
        item = self.check(report, "MoltenVK exists")
        self.assertFalse(item["ok"])
        self.assertIn("libMoltenVK.dylib", item["detail"])
        self.assertIn("Restore the bundled", item["action"])
        out, err = io.StringIO(), io.StringIO()
        argv = make_capture_args(self.project, self.game, self.output, self.runtime_log, moltenvk=self.moltenvk)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = capture.main(argv)
        self.assertEqual(rc, capture.EXIT_PREFLIGHT)
        self.assertFalse(marker.exists(), "preflight failure must not launch the executable")
        summary = json.loads((self.log_dir / "capture-summary.json").read_text())
        self.assertEqual(summary["outcome"], "preflight_failed")
        self.assertEqual(summary["attempts"], [])
        self.assertTrue((self.log_dir / "capture-preflight.json").exists())
        self.assertIn("preflight failed", err.getvalue())

    def test_incompatible_moltenvk_architecture_is_rejected(self):
        self.arch_map["libMoltenVK.dylib"] = ["x86_64"]
        report = self.preflight()
        item = self.check(report, "MoltenVK architecture")
        self.assertFalse(item["ok"])
        self.assertIn("not compatible with host arm64", item["detail"])

    def test_missing_moltenvk_dependency_is_rejected(self):
        self.stack.enter_context(mock.patch.object(capture, "otool_dependencies",
            side_effect=lambda path: (["/missing/libvk.dylib"], "") if Path(path).name == "libMoltenVK.dylib" else ([], "")))
        report = self.preflight()
        item = self.check(report, "MoltenVK dependencies")
        self.assertFalse(item["ok"])
        self.assertIn("/missing/libvk.dylib", item["detail"])

    def test_invalid_moltenvk_signature_is_rejected(self):
        self.stack.enter_context(mock.patch.object(capture, "verify_signature",
            side_effect=lambda path, label: (False, "MoltenVK code signature is invalid: bad seal")
            if label == "MoltenVK" else (True, "valid")))
        report = self.preflight()
        item = self.check(report, "MoltenVK signature")
        self.assertFalse(item["ok"])
        self.assertIn("bad seal", item["detail"])

    def test_unsupported_game_exe_is_rejected(self):
        (self.game / "DOOMTheDarkAges.exe").write_bytes(b"modified")
        report = self.preflight()
        item = self.check(report, "game executable hash")
        self.assertFalse(item["ok"])
        self.assertIn("unsupported DOOMTheDarkAges.exe SHA-256", item["detail"])

    def test_steam_not_running_and_offline_override_are_rejected(self):
        self.stack.enter_context(mock.patch.object(capture, "steam_running",
            return_value=(False, "Steam process steam_osx is not running")))
        with mock.patch.dict(os.environ, {"MT8_STEAM_OFFLINE": "1"}):
            report = self.preflight()
        self.assertFalse(self.check(report, "Steam client running")["ok"])
        self.assertFalse(self.check(report, "Steam ownership mode")["ok"])
        env = capture.build_capture_env(self.args, self.output)
        self.assertNotIn("MT8_STEAM_OFFLINE", env)

    def test_insufficient_disk_space_is_rejected(self):
        self.stack.enter_context(mock.patch.object(capture.shutil, "disk_usage",
            return_value=SimpleNamespace(total=0, used=0, free=0)))
        report = self.preflight()
        item = self.check(report, "available disk space")
        self.assertFalse(item["ok"])
        self.assertIn("need at least", item["detail"])

    def test_unwritable_output_path_is_rejected(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text("not a directory")
        report = self.preflight()
        item = self.check(report, "capture output writable")
        self.assertFalse(item["ok"])
        self.assertIn("not a directory", item["detail"])

    def test_bad_input_script_is_rejected_as_configuration_error(self):
        self.args.input_script = "not-a-valid-script"
        report = self.preflight()
        item = self.check(report, "historical capture runtime configuration")
        self.assertFalse(item["ok"])
        self.assertIn("RT_INPUT_SCRIPT is invalid", item["detail"])


class SwiftWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compile_dir = tempfile.TemporaryDirectory(prefix="mt8 swift bin ")
        cls.binary = Path(cls.compile_dir.name) / "mt8_converter_test"
        cmd = [
            "/usr/bin/xcrun", "swiftc", "-parse-as-library", "-O", "-swift-version", "5",
            "-framework", "SwiftUI", "-framework", "AppKit", "-framework", "CryptoKit",
            str(ROOT / "converter/MacTech8Converter.swift"), "-o", str(cls.binary),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError("swiftc failed: %s\n%s" % (proc.stdout, proc.stderr))

    @classmethod
    def tearDownClass(cls):
        cls.compile_dir.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="mt8 workspace test ")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def make_framework(self, name="framework space", tag="v1", build_script=None):
        fw = self.base / name
        for rel in SWIFT_REQUIRED:
            path = fw / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            content = "fixture %s %s\n" % (rel, tag)
            if rel == "profiles/doom-the-dark-ages/scripts/build.sh":
                content = build_script if build_script is not None else (
                    "#!/bin/bash\nset -euo pipefail\necho 'mock build input=%s tag=%s' \"$1\"\n" % ("$1", tag)
                )
            path.write_text(content)
        for rel in ("profiles/doom-the-dark-ages/Makefile", "profiles/doom-the-dark-ages/modules.mk",
                    "profiles/doom-the-dark-ages/recomp.json"):
            path = fw / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture %s %s\n" % (rel, tag))
        (fw / "profiles/doom-the-dark-ages/scripts/build.sh").chmod(0o755)
        (fw / "tools/spirv_cross_metal4rt").chmod(0o755)
        proc = subprocess.run([
            "/usr/bin/python3", str(MANIFEST_TOOL), "--framework", str(fw), "--repo", str(ROOT),
            "--converter-version", "1.4", "--converter-build", "5",
        ], capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError("manifest tool failed: %s %s" % (proc.stdout, proc.stderr))
        return fw

    def run_converter(self, args, env=None, timeout=60):
        proc = subprocess.run([str(self.binary), "--headless"] + args, capture_output=True, text=True,
                              timeout=timeout, env=env)
        return proc

    def prepare(self, work, framework, clean=False, extra=None):
        args = ["--prepare-only", "--work", str(work), "--bundled-framework", str(framework)]
        if not clean:
            args.append("--reuse")
        if extra:
            args.extend(extra)
        return self.run_converter(args)

    def manifest(self, framework):
        return json.loads((framework / "framework-manifest.json").read_text())

    def test_fresh_workspace_and_paths_with_spaces(self):
        work = self.base / "work space" / "converter workspace"
        work.mkdir(parents=True)
        sentinel = work / "user-notes keep.txt"
        sentinel.write_text("do not touch")
        fw = self.make_framework("embedded framework space", "fresh")
        proc = self.prepare(work, fw)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("WORKSPACE_READY", proc.stdout)
        installed = work / "framework" / "framework-manifest.json"
        self.assertTrue(installed.is_file())
        self.assertEqual(installed.read_bytes(), (fw / "framework-manifest.json").read_bytes())
        state = json.loads((work / ".converter-workspace-state.json").read_text())
        self.assertEqual(state["framework_build_identifier"], self.manifest(fw)["framework_build_identifier"])
        self.assertTrue(state["generated_artifacts_invalidated"])
        self.assertTrue((work / "DoomTheDarkAges-Recomp/scripts/build.sh").is_file())
        self.assertEqual(Path(os.readlink(str(work / "DoomTheDarkAges-Recomp/framework"))).resolve(), (work / "framework").resolve())
        self.assertEqual(sentinel.read_text(), "do not touch")

    def test_upgrade_from_older_workspace_archives_logs_and_invalidates_caches(self):
        work = self.base / "old workspace"
        old_fw = work / "framework"
        (old_fw / "win64").mkdir(parents=True)
        (old_fw / "win64/win64.mk").write_text("old framework without manifest")
        old_project = work / "DoomTheDarkAges-Recomp"
        for rel, content in {
            "gen/old.c": "old generated",
            "build/shader-capture/old.spv": "old shader",
            "build/guest-aot/manifest.txt": "old aot",
            "build/logs/capture.log": "old capture log diagnostic\n",
        }.items():
            path = old_project / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        sentinel = work / "user-settings-keep.txt"
        sentinel.write_text("keep me")
        fw = self.make_framework("new framework", "upgrade")
        proc = self.prepare(work, fw)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("invalidated=1", proc.stdout)
        self.assertEqual((work / "framework/framework-manifest.json").read_bytes(),
                         (fw / "framework-manifest.json").read_bytes())
        for rel in ("gen/old.c", "build/shader-capture/old.spv", "build/guest-aot/manifest.txt"):
            self.assertFalse((old_project / rel).exists(), rel)
        archives = list((work / "logs-archive").rglob("capture.log"))
        self.assertEqual(len(archives), 1)
        self.assertIn("old capture log diagnostic", archives[0].read_text())
        self.assertEqual(sentinel.read_text(), "keep me")

    def test_valid_existing_shader_cache_is_reused(self):
        work = self.base / "reuse workspace"
        fw = self.make_framework("reuse framework", "reuse")
        first = self.prepare(work, fw)
        self.assertEqual(first.returncode, 0, first.stderr)
        project = work / "DoomTheDarkAges-Recomp"
        cache = project / "build/shader-capture/keep.spv"
        aot = project / "build/guest-aot/marker.txt"
        cache.parent.mkdir(parents=True, exist_ok=True)
        aot.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("cached shader")
        aot.write_text("cached aot")
        second = self.prepare(work, fw)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("invalidated=0", second.stdout)
        self.assertEqual(cache.read_text(), "cached shader")
        self.assertEqual(aot.read_text(), "cached aot")

    def test_incompatible_shader_cache_is_invalidated_on_framework_update(self):
        work = self.base / "update workspace"
        fw1 = self.make_framework("fw v1", "v1")
        first = self.prepare(work, fw1)
        self.assertEqual(first.returncode, 0, first.stderr)
        id1 = self.manifest(fw1)["framework_build_identifier"]
        project = work / "DoomTheDarkAges-Recomp"
        cache = project / "build/shader-capture/stale.spv"
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text("stale cache")
        fw2 = self.make_framework("fw v2", "v2 changed content")
        id2 = self.manifest(fw2)["framework_build_identifier"]
        self.assertNotEqual(id1, id2)
        second = self.prepare(work, fw2)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("invalidated=1", second.stdout)
        state = json.loads((work / ".converter-workspace-state.json").read_text())
        self.assertEqual(state["framework_build_identifier"], id2)
        self.assertFalse(cache.exists())
        self.assertEqual((work / "framework/framework-manifest.json").read_bytes(),
                         (fw2 / "framework-manifest.json").read_bytes())

    def test_interrupted_framework_update_recovers_atomically(self):
        work = self.base / "interrupted workspace"
        fw = self.make_framework("recovery framework", "recover")
        self.assertEqual(self.prepare(work, fw).returncode, 0)
        # Simulate a crashed update: installed framework incomplete plus stale staging/backup directories.
        (work / "framework/framework-manifest.json").unlink()
        (work / "framework/win64/win64.mk").write_text("corrupt")
        stale_stage = work / ".framework-staging-deadbeef"
        stale_backup = work / ".framework-backup-deadbeef"
        stale_stage.mkdir()
        stale_backup.mkdir()
        (stale_stage / "partial").write_text("partial")
        (stale_backup / "backup").write_text("backup")
        project = work / "DoomTheDarkAges-Recomp"
        stale_cache = project / "build/shader-capture/cache.spv"
        stale_cache.parent.mkdir(parents=True, exist_ok=True)
        stale_cache.write_text("cache")
        sentinel = work / "keep-user-data.txt"
        sentinel.write_text("precious")
        proc = self.prepare(work, fw)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("invalidated=1", proc.stdout)
        self.assertEqual((work / "framework/framework-manifest.json").read_bytes(),
                         (fw / "framework-manifest.json").read_bytes())
        self.assertFalse(stale_stage.exists())
        self.assertFalse(stale_backup.exists())
        self.assertFalse(stale_cache.exists())
        self.assertEqual(sentinel.read_text(), "precious")

    def test_mock_fresh_conversion_with_spaces(self):
        game = self.base / "game folder with spaces"
        game.mkdir()
        (game / "DOOMTheDarkAges.exe").write_bytes(b"mock")
        build_script = """#!/bin/bash
set -euo pipefail
mkdir -p "build/DOOM The Dark Ages.app/Contents/MacOS"
cat > "build/DOOM The Dark Ages.app/Contents/MacOS/DoomTheDarkAges" <<'MOCK'
#!/bin/sh
exit 0
MOCK
chmod +x "build/DOOM The Dark Ages.app/Contents/MacOS/DoomTheDarkAges"
echo "mock conversion input=$1"
"""
        fw = self.make_framework("build framework space", "mockbuild", build_script=build_script)
        work = self.base / "conversion workspace space"
        proc = self.run_converter(["--work", str(work), "--game", str(game), "--bundled-framework", str(fw)])
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertIn("APP=", proc.stdout)
        self.assertTrue((work / "DoomTheDarkAges-Recomp/build/DOOM The Dark Ages.app/Contents/MacOS/DoomTheDarkAges").exists())
        self.assertIn("mock conversion input=" + str(game), proc.stdout)

    def test_diagnostics_export_sanitizes_and_excludes_binaries_and_shaders(self):
        work = self.base / "diag workspace"
        fw = self.make_framework("diag framework", "diag")
        self.assertEqual(self.prepare(work, fw).returncode, 0)
        project = work / "DoomTheDarkAges-Recomp"
        logs = project / "build/logs"
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "capture-attempt-01-console.log").write_text(
            "path=/Users/crimson/secret/file token=supersecret123 SteamID 76561198448019998\n"
            "   8.119 [steam] SteamAPI_Init: online as \"Crimson\" (Steam ID 76561198448019998, logged on 1)\n"
            "   8.119 [debug] Steam initialized for Crimson\n"
            "  12.163 [debug] idSignInManager::TriggerLocalUserSignInEvent - User 'Crimson' signed in - 3119269280\n"
            " 199.276 [debug] idSignInManager::DemoteMasterLocalUser - User 'Crimson' demoted - 2691852080\n"
            "   0.000 account 3119269280\n")
        (logs / "capture-attempt-01-status.json").write_text(json.dumps({"attempt": 1, "return_code": -11}))
        (logs / "capture-summary.json").write_text(json.dumps({
            "outcome": "failed", "attempts": [{"attempt": 1}], "final_shader_modules": 1,
            "failure_category": "terminated_by_signal"}))
        cap = project / "build/shader-capture"
        cap.mkdir(parents=True, exist_ok=True)
        (cap / "aaaaaaaaaaaaaaaa.spv").write_bytes(b"SPIRV-BINARY-DO-NOT-EXPORT")
        crash_dir = self.base / "crash reports"
        crash_dir.mkdir()
        (crash_dir / "DoomTheDarkAges-2026-12-28.ips").write_text(
            "crash token=crashsecret account 76561198448019998 /Users/crimson/game\n")
        (crash_dir / "unrelated-notes.ips").write_text("unrelated personal crash")
        game = self.base / "diag game"
        game.mkdir()
        (game / "DOOMTheDarkAges.exe").write_bytes(b"fake game binary")
        archive = self.base / "diagnostics export.zip"
        env = dict(os.environ)
        env.update({
            "MT8_DIAGNOSTICS_CRASH_DIR": str(crash_dir),
            "MT8_FOOBAR": "visible-value",
            "MT8_TEST_TOKEN": "supersecret-env",
            "SECRET_VALUE": "hidden-env",
        })
        proc = self.run_converter(["--export-diagnostics", str(archive), "--work", str(work),
                                   "--game", str(game), "--bundled-framework", str(fw)], env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue(archive.is_file())
        with zipfile.ZipFile(str(archive)) as zf:
            names = zf.namelist()
            self.assertTrue(any(n.endswith("summary.json") for n in names))
            self.assertTrue(any(n.endswith("system-info.txt") for n in names))
            self.assertTrue(any(n.endswith("dependency-validation.txt") for n in names))
            self.assertTrue(any(n.endswith("environment.json") for n in names))
            self.assertTrue(any(n.endswith("capture-attempt-01-console.log") for n in names))
            self.assertTrue(any(n.endswith("DoomTheDarkAges-2026-12-28.ips") for n in names))
            self.assertFalse(any(n.endswith(".spv") for n in names))
            self.assertFalse(any(n.endswith("DOOMTheDarkAges.exe") for n in names))
            self.assertFalse(any("unrelated-notes" in n for n in names))
            summary = json.loads(zf.read(next(n for n in names if n.endswith("summary.json"))).decode())
            self.assertTrue(summary["system"].get("macos_version"))
            self.assertTrue(summary["system"].get("macos_build"))
            self.assertTrue(summary["system"].get("cpu_brand"))
            self.assertIn("framework", summary)
            self.assertEqual(summary["framework"]["embedded_build_identifier"],
                             self.manifest(fw)["framework_build_identifier"])
            self.assertEqual(summary["shader_capture"]["captured_spirv_file_count"], 1)
            self.assertIn("capture-attempt-01-console.log", summary["capture_logs_copied"])
            self.assertIn("capture-attempt-01-status.json", summary["capture_logs_copied"])
            self.assertIn("capture-summary.json", summary["capture_logs_copied"])
            self.assertTrue(any(n.endswith("capture-attempt-01-console.log") for n in names))
            env_json = json.loads(zf.read(next(n for n in names if n.endswith("environment.json"))).decode())
            self.assertEqual(env_json.get("MT8_FOOBAR"), "visible-value")
            self.assertNotIn("MT8_TEST_TOKEN", env_json)
            self.assertNotIn("SECRET_VALUE", env_json)
            all_text = ""
            for name in names:
                if name.endswith("/"):
                    continue
                data = zf.read(name)
                if b"SPIRV-BINARY-DO-NOT-EXPORT" in data:
                    self.fail("SPIR-V shader was exported: " + name)
                if name.endswith((".log", ".json", ".txt", ".ips")):
                    all_text += data.decode("utf-8", "replace")
            self.assertIn("<redacted>", all_text)
            self.assertNotIn("supersecret123", all_text)
            self.assertNotIn("crashsecret", all_text)
            self.assertNotIn("76561198448019998", all_text)
            self.assertNotIn("/Users/crimson", all_text)
            self.assertNotIn("Crimson", all_text)
            self.assertNotIn("3119269280", all_text)
            self.assertNotIn("2691852080", all_text)
            self.assertIn('online as "<redacted>"', all_text)
            self.assertIn("Steam initialized for <redacted>", all_text)
            self.assertIn("User '<redacted>' signed in - <redacted>", all_text)
            self.assertIn("User '<redacted>' demoted - <steamid>", all_text)
            self.assertIn("account <steamid>", all_text)


    def test_diagnostics_export_covers_simulated_capture_failures(self):
        """Silent exit, signal termination and missing-dependency preflight all export actionable, sanitized diagnostics."""
        crash_dir = self.base / "empty crash dir"
        crash_dir.mkdir()

        def make_scenario(label):
            work = self.base / ("diag scenario " + label)
            fw = self.make_framework("diag fw " + label, label)
            prepared = self.prepare(work, fw)
            self.assertEqual(prepared.returncode, 0, prepared.stderr + prepared.stdout)
            project = work / "DoomTheDarkAges-Recomp"
            game = self.base / ("diag game " + label)
            game.mkdir(exist_ok=True)
            (game / "DOOMTheDarkAges.exe").write_bytes(b"fixture")
            (game / "bink2w64.dll").write_bytes(b"fixture")
            return work, fw, project, game

        def export(work, fw, game, label):
            archive = self.base / ("diag " + label + ".zip")
            env = dict(os.environ)
            env["MT8_DIAGNOSTICS_CRASH_DIR"] = str(crash_dir)
            env["MT8_TEST_TOKEN"] = "env-secret-not-exported"
            proc = self.run_converter(["--export-diagnostics", str(archive), "--work", str(work),
                                       "--bundled-framework", str(fw), "--game", str(game)], env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertTrue(archive.is_file())
            with zipfile.ZipFile(str(archive)) as zf:
                names = zf.namelist()
                summary = json.loads(zf.read(next(n for n in names if n.endswith("/summary.json"))).decode())
                text_files = {}
                all_text = ""
                for name in names:
                    if name.endswith("/"):
                        continue
                    data = zf.read(name)
                    self.assertFalse(name.lower().endswith((".spv", ".exe", ".dll", ".metallib")), name)
                    if name.endswith((".log", ".json", ".txt", ".ips")):
                        txt = data.decode("utf-8", "replace")
                        text_files[name] = txt
                        all_text += txt
                self.assertNotIn("supersecret123", all_text)
                self.assertNotIn("76561198448019998", all_text)
                self.assertNotIn("/Users/crimson", all_text)
                self.assertNotIn("Crimson", all_text)
                self.assertNotIn("env-secret-not-exported", all_text)
                self.assertNotIn("MT8_TEST_TOKEN", all_text)
                return summary, text_files, names

        # 1. Simulated silent exit before runtime initialization.
        work, fw, project, game = make_scenario("silent")
        write_boot(project / "build/boot", "import sys\nprint('token=supersecret123 SteamID 76561198448019998', flush=True)\nsys.exit(0)\n")
        ok_report = {"schema_version": 1, "checked_at": "test", "ok": True, "checks": [], "errors": []}
        out, err = io.StringIO(), io.StringIO()
        argv = make_capture_args(project, game, project / "build/shader-capture", self.base / "silent-runtime.log",
                                 ["--attempts", "1"])
        with mock.patch.object(capture, "run_preflight", return_value=ok_report), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = capture.main(argv)
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        summary, texts, names = export(work, fw, game, "silent")
        self.assertEqual(summary["shader_capture"]["capture_summary"]["outcome"], "failed")
        self.assertEqual(summary["shader_capture"]["capture_summary"]["failure_category"],
                         "exited_before_runtime_initialization")
        self.assertIn("capture-attempt-01-status.json", summary["capture_logs_copied"])
        status_text = next(v for k, v in texts.items() if k.endswith("capture-attempt-01-status.json"))
        status = json.loads(status_text)
        self.assertEqual(status["return_code"], 0)
        self.assertFalse(status["runtime_initialized"])
        self.assertTrue(status["exited_before_runtime_initialization"])
        self.assertEqual(status["classification"]["category"], "exited_before_runtime_initialization")
        self.assertIn("<redacted>", texts[next(k for k, v in texts.items() if k.endswith("capture-attempt-01-console.log"))])

        # 2. Simulated signal termination (SIGSEGV) during capture.
        work, fw, project, game = make_scenario("signal")
        write_boot(project / "build/boot", "import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n")
        out, err = io.StringIO(), io.StringIO()
        argv = make_capture_args(project, game, project / "build/shader-capture", self.base / "signal-runtime.log",
                                 ["--attempts", "1"])
        with mock.patch.object(capture, "run_preflight", return_value=ok_report), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = capture.main(argv)
        self.assertEqual(rc, capture.EXIT_CAPTURE)
        summary, texts, names = export(work, fw, game, "signal")
        self.assertEqual(summary["shader_capture"]["capture_summary"]["failure_category"], "terminated_by_signal")
        status = json.loads(next(v for k, v in texts.items() if k.endswith("capture-attempt-01-status.json")))
        self.assertEqual(status["return_code"], -11)
        self.assertEqual(status["signal"], 11)
        self.assertEqual(status["signal_name"], "SIGSEGV")
        self.assertEqual(status["classification"]["category"], "terminated_by_signal")

        # 3. Simulated missing/incompatible MoltenVK dependency preflight failure.
        work, fw, project, game = make_scenario("deps")
        write_boot(project / "build/boot", "print('must not be launched')\n")
        bad_check = {"name": "MoltenVK dependencies", "ok": False,
                     "detail": "MoltenVK missing required dynamic libraries: missing dependency /missing/libvk.dylib",
                     "action": "Restore missing MoltenVK system dependencies."}
        bad_report = {"schema_version": 1, "checked_at": "test", "ok": False, "host_architecture": "arm64",
                      "checks": [bad_check], "errors": [bad_check]}
        out, err = io.StringIO(), io.StringIO()
        argv = make_capture_args(project, game, project / "build/shader-capture", self.base / "deps-runtime.log")
        with mock.patch.object(capture, "run_preflight", return_value=bad_report), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = capture.main(argv)
        self.assertEqual(rc, capture.EXIT_PREFLIGHT)
        summary, texts, names = export(work, fw, game, "deps")
        self.assertEqual(summary["shader_capture"]["capture_summary"]["outcome"], "preflight_failed")
        self.assertIn("capture-preflight.json", summary["capture_logs_copied"])
        preflight = json.loads(next(v for k, v in texts.items() if k.endswith("capture-preflight.json")))
        self.assertFalse(preflight["ok"])
        self.assertIn("missing dependency /missing/libvk.dylib", preflight["checks"][0]["detail"])
        self.assertFalse(any(n.endswith("capture-attempt-01-status.json") for n in names))


if __name__ == "__main__":
    unittest.main(verbosity=2)
