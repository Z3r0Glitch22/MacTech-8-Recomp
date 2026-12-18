#!/usr/bin/env python3
"""Run the bootstrap build once to dump the Steam DRM payload image from the user's own game.

The translated game starts normally through the Steam DRM entry stub. The runtime's
MT8_DUMP_PROTECT_REGION hook writes the manually mapped payload image to a local build file just before the
stub calls into it; the bootstrap then aborts at the unknown (not yet translated) entry point, which is
expected. The dump stays in the local build directory and is translated by prepare_payload.py.
"""
import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def runtime_log_path():
    return Path.home() / "Library" / "Logs" / "MacTech8.log"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--boot", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=int(os.environ.get("MT8_DUMP_SECONDS", "45")))
    args = parser.parse_args()

    project = args.project.resolve()
    boot = args.boot.resolve()
    game = args.game.resolve()
    output = args.output.resolve()
    logs = project / "build" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    console_log = logs / "payload-dump-console.log"
    runtime_log_copy = logs / "payload-dump-runtime.log"
    if output.exists():
        output.unlink()
    output.parent.mkdir(parents=True, exist_ok=True)
    run_dir = project / "build" / "payload-dump-run"
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    (run_dir / "steam_appid.txt").write_text("3017860")

    env = os.environ.copy()
    for key in ("SteamAppId", "SteamGameId", "SteamOverlayGameId", "MT8_GUEST_AOT_DIR",
                "MT8_SHADER_DUMP_DIR", "MT8_VULKAN_DIRECT_LIBRARY", "MT8_HISTORICAL_METAL4_LIBRARY"):
        env.pop(key, None)
    env.update({
        "MT8_RENDERER_MODE": "native",
        "MT8_NATIVE_GUEST": "1",
        "MT8_DUMP_PROTECT_REGION": str(output),
        "RT_LOGTIME": "1",
    })
    log = runtime_log_path()
    try:
        if log.exists():
            log.unlink()
    except OSError:
        pass
    command = [str(boot), str(game / "DOOMTheDarkAges.exe"), str(game), "+logFile", "0"]
    started = time.time()
    with console_log.open("wb") as console:
        process = subprocess.Popen(command, cwd=run_dir, env=env, stdin=subprocess.DEVNULL,
                                   stdout=console, stderr=console, start_new_session=True)
        while time.time() - started < args.seconds:
            time.sleep(0.2)
            if process.poll() is not None:
                break
            if output.is_file() and output.stat().st_size >= 0x1000:
                # The bootstrap is about to abort at the unknown payload entry; let it finish.
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                break
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    if log.exists():
        shutil.copyfile(log, runtime_log_copy)
    if not output.is_file() or output.stat().st_size < 0x1000:
        sys.stderr.write("Payload dump was not produced. The game must start far enough to reach its Steam DRM "
                         "entry stub, which requires the Steam client to be running and signed in to the account "
                         "that owns DOOM: The Dark Ages.\n")
        for label, path in (("runtime log", runtime_log_copy), ("console log", console_log)):
            if path.exists():
                sys.stderr.write("--- %s ---\n%s\n" % (label, path.read_text(errors="replace")[-2500:]))
        return 1
    print("payload: dumped %d bytes from the Steam DRM image" % output.stat().st_size, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
