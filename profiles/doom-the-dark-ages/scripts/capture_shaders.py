#!/usr/bin/env python3
"""Run a local Vulkan capture pass with the preserved MoltenVK strict Metal 4 library.

The translated game executable is started in historical/Vulkan mode with the bundled libMoltenVK directly as the
Vulkan implementation (not the native guest driver, which needs the shader manifest this pass generates).
MT8_SHADER_DUMP_DIR makes the runtime save every distinct SPIR-V module under its FNV-1a hash. A scripted key
sequence advances the intro, photosensitivity notice and title/menu screens so the engine creates its shader
pipelines; the pass keeps running briefly after GAME_STATE_INGAME (or until the captured set stops growing).
A transient failure of the historical MoltenVK library is retried once with a clean capture directory.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_INPUT_SCRIPT = ",".join([
    # The intro logos and photosensitivity notice run unattended for about 50 s; the title screen then waits for
    # Enter. From there: title -> main menu, main menu -> Campaign slots, slots -> chapter select, chapter -> load.
    "60000:enter", "3500:enter", "3500:enter", "4000:enter",
    "6000:space", "6000:enter", "4000:space", "4000:enter",
])


def capture_once(args, project, boot, output, console_log, game_log):
    env = os.environ.copy()
    for key in ("SteamAppId", "SteamGameId", "SteamOverlayGameId", "MT8_GUEST_AOT_DIR",
                "MT8_HISTORICAL_METAL4_LIBRARY", "MT8_DUMP_PROTECT_REGION", "MT8_NATIVE_RENDERER_ONLY",
                "MAGE_MVK_ALLOW_UNSUPPORTED_FEATURES", "MVK_CONFIG_FAKE_GEOMETRY_SHADER",
                "MVK_CONFIG_FAKE_SHADER_BUFFER_INT64_ATOMICS", "MVK_CONFIG_FAKE_SHADER_CULL_DISTANCE",
                "MAGE_MVK_ENABLE_PRIVATE_SPARSE_BUFFERS"):
        env.pop(key, None)
    env["PATH"] = "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:/usr/local/bin"
    env.update({
        "MT8_RENDERER_MODE": "historical",
        "MT8_NATIVE_GUEST": "0",
        "MT8_VULKAN_DIRECT_LIBRARY": str(args.moltenvk.resolve()),
        "MT8_SHADER_DUMP_DIR": str(output),
        "MVK_CONFIG_ENABLE_EXPERIMENTAL_RAY_TRACING": "1",
        "MAGE_MVK_ALLOW_UNSUPPORTED_FEATURES": "1",
        "MAGE_MVK_RGB9E5_BLEND": "1",
        "MAGE_MVK_ENABLE_PRIVATE_SPARSE_BUFFERS": "1",
        "RT_LOGTIME": "1",
        "RT_INPUT_SCRIPT": args.input_script,
    })
    run_dir = project / "build" / "capture-run"
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    (run_dir / "steam_appid.txt").write_text("3017860")
    command = [str(boot), str(args.game.resolve() / "DOOMTheDarkAges.exe"), str(args.game.resolve()),
               "+logFile", "0"]
    try:
        if game_log.exists():
            game_log.unlink()
    except OSError:
        pass
    started = time.time()
    ingame_at = None
    last_count = 0
    last_change = started
    with console_log.open("wb") as console:
        process = subprocess.Popen(command, cwd=run_dir, env=env, stdin=subprocess.DEVNULL,
                                   stdout=console, stderr=console, start_new_session=True)
        while time.time() - started < args.seconds:
            time.sleep(2)
            count = sum(1 for _ in output.glob("*.spv"))
            if count != last_count:
                last_count = count
                last_change = time.time()
            rc = process.poll()
            if rc is not None:
                break
            if ingame_at is None and game_log.is_file():
                try:
                    tail = game_log.read_text(errors="replace")[-250000:]
                    if "GAME_STATE_INGAME" in tail:
                        ingame_at = time.time()
                        print("capture: reached GAME_STATE_INGAME after %.0f s; allowing 25 s for gameplay shaders" %
                              (ingame_at - started), flush=True)
                except OSError:
                    pass
            if ingame_at is not None and time.time() - ingame_at > 25:
                break
            # With no save slot the scripted sequence can stay on the menu; the full shader set is still created
            # while the menu/load resources initialize, so finish once the captured count has stabilized.
            if ingame_at is None and count >= 500 and time.time() - last_change > 18:
                print("capture: shader set stabilized at %d modules after %.0f s" % (count, time.time() - started),
                      flush=True)
                break
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
    if game_log.is_file():
        shutil.copyfile(game_log, project / "build" / "logs" / "capture-runtime.log")
    modules = sorted(output.glob("*.spv"))
    return len(modules), time.time() - started, ingame_at is not None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--moltenvk", type=Path, required=True)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seconds", type=int, default=int(os.environ.get("MT8_CAPTURE_SECONDS", "200")))
    parser.add_argument("--input-script", default=os.environ.get("MT8_CAPTURE_INPUT_SCRIPT", DEFAULT_INPUT_SCRIPT))
    parser.add_argument("--attempts", type=int, default=2)
    args = parser.parse_args()

    project = args.project.resolve()
    boot = project / "build" / "boot"
    if not boot.is_file():
        raise SystemExit("build/boot not found; compile the project before capturing shaders")
    output = args.output.resolve()
    log_dir = project / "build" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    console_log = log_dir / "capture-console.log"
    game_log = Path.home() / "Library" / "Logs" / "MacTech8.log"
    total_modules = 0
    total_seconds = 0.0
    for attempt in range(1, max(1, args.attempts) + 1):
        if output.exists():
            shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True, exist_ok=True)
        count, elapsed, reached_ingame = capture_once(args, project, boot, output, console_log, game_log)
        total_modules += count
        total_seconds += elapsed
        print("capture: attempt %d saved %d distinct SPIR-V modules in %.0f s%s" %
              (attempt, count, elapsed, " (reached gameplay)" if reached_ingame else ""), flush=True)
        if count >= 100 and (reached_ingame or count >= 500):
            print("capture: saved %d distinct SPIR-V modules" % count, flush=True)
            return 0
        if attempt < args.attempts:
            print("capture: capture pass ended early; retrying with a clean directory...", flush=True)
            time.sleep(2)
    tail = console_log.read_text(errors="replace")[-3000:] if console_log.exists() else ""
    if tail:
        print(tail, file=sys.stderr)
    raise SystemExit("shader capture produced too few modules (%d); see %s" % (total_modules, console_log))


if __name__ == "__main__":
    sys.exit(main())
