#!/usr/bin/env python3
"""Continuously monitor a DOOM: The Dark Ages Mac Tech 8 playtest.

Tails the game log for rendered frame DIAG samples, game state, haptics STAT/EVENT/ERROR lines and
haptic events, samples game/host process CPU and memory, and writes:
  <out-dir>/samples.csv   per-DIAG rendered frame + periodic process/haptics columns
  <out-dir>/summary.json  live/final statistics (updated every 2 s and on stop)

Rendered FPS is derived from the game's own frame pacing (DIAG wall_ms per frame); it is distinct from
the display refresh rate. No generated frames are implied.

The monitor runs until SIGINT/SIGTERM or until <out-dir>/STOP exists (so only the operator decides when
the gameplay test is complete).
"""
import argparse
import csv
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone


TS_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s+(.*)$")
DIAG_RE = re.compile(
    r"DIAG pn=(\d+) wall_ms=([\d.]+) submit_ms=([\d.]+) res_ms=([\d.]+) exec_ms=([\d.]+) gpu_ms=([\d.]+)"
)
STAT_RE = re.compile(r"\[haptics\] STAT (.*)")
KV_RE = re.compile(r"([A-Za-z0-9_]+)=(\"[^\"]*\"|[^\s]+)")
BACKEND_RE = re.compile(r"\[haptics\] slot=(\d+) backend=(\S+) name=\"([^\"]*)\" haptics=(\S+) independent=(\S+) .*reason=\"([^\"]*)\"")
EVENT_RE = re.compile(r"\[haptics\] EVENT seq=(\d+) slot=(\d+) t_ms=([\d.]+) left=(\d+) right=(\d+) backend=(\S+) left_mag=(\d+) right_mag=(\d+)")
GAMEPAD_RE = re.compile(r"\[gamepad\] (.*)")
XINPUT_RE = re.compile(r"\[xinput\] (.*)")


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def median(values):
    return statistics.median(values) if values else None


def percentile(sorted_values, p):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


def round_or_none(value, digits=2):
    return None if value is None else round(value, digits)


class SampleStats:
    def __init__(self):
        self.wall = []
        self.gpu = []
        self.fps = []
        self.pn = []
        self.state_ingame = False
        self.first_ingame_time = None
        self.ingame_reached = False
        self.samples = 0

    def add(self, wall_ms, gpu_ms, frames, pn, time_s):
        wall_frame = wall_ms / frames if frames > 0 else wall_ms / 2.0
        gpu_frame = gpu_ms / frames if frames > 0 else gpu_ms / 2.0
        fps = 1000.0 / wall_frame if wall_frame > 0 else 0.0
        self.wall.append(wall_frame)
        self.gpu.append(gpu_frame)
        self.fps.append(fps)
        self.pn.append(pn)
        self.samples += 1
        return wall_frame, gpu_frame, fps

    def summary(self):
        wall_sorted = sorted(self.wall)
        gpu_sorted = sorted(self.gpu)
        fps_sorted = sorted(self.fps)
        return {
            "samples_after_ingame": self.samples,
            "game_state_ingame_seen": self.ingame_reached,
            "first_ingame_time_s": self.first_ingame_time,
            "rendered_fps_note": "Derived from DIAG wall_ms per rendered frame (2-frame DIAG window). Distinct from display refresh; no generated frames.",
            "rendered_fps_median": round_or_none(median(self.fps)),
            "rendered_fps_mean": round_or_none(statistics.mean(self.fps) if self.fps else None),
            "rendered_fps_p05": round_or_none(percentile(fps_sorted, 5)),
            "rendered_fps_min": round_or_none(min(self.fps) if self.fps else None),
            "rendered_fps_max": round_or_none(max(self.fps) if self.fps else None),
            "frame_ms_wall_median": round_or_none(median(self.wall)),
            "frame_ms_wall_mean": round_or_none(statistics.mean(self.wall) if self.wall else None),
            "frame_ms_wall_p95": round_or_none(percentile(wall_sorted, 95)),
            "frame_ms_wall_p99": round_or_none(percentile(wall_sorted, 99)),
            "frame_ms_wall_max": round_or_none(max(self.wall) if self.wall else None),
            "frame_ms_gpu_median": round_or_none(median(self.gpu)),
            "frame_ms_gpu_p95": round_or_none(percentile(gpu_sorted, 95)),
            "frame_ms_gpu_max": round_or_none(max(self.gpu) if self.gpu else None),
        }


class Monitor:
    def __init__(self, args):
        self.args = args
        self.out_dir = args.out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.summary_path = os.path.join(self.out_dir, "summary.json")
        self.csv_path = os.path.join(self.out_dir, "samples.csv")
        self.stop_path = os.path.join(self.out_dir, "STOP")
        self.log_path = os.path.expanduser(args.log)
        self.pid_file = args.pid_file
        self.offset = 0
        self.inode = None
        self.start_wall = time.time()
        self.start_utc = now_utc()
        self.stop_requested = False
        self.stats = SampleStats()
        self.last_pn = None
        self.game_pid = None
        self.last_pid_lookup = 0.0
        self.game_cpu_pct = None
        self.game_rss_mb = None
        self.game_elapsed_cpu = None
        self.gamecontrollerd_cpu_pct = None
        self.gamecontrollerd_pid = None
        self.last_gamecontrollerd_lookup = 0.0
        self.ps_cpu_total = None
        self.last_ps_cpu_total = 0.0
        self.last_process_sample = 0.0
        self.last_summary_write = 0.0
        self.last_csv_flush = 0.0
        self.process_cpu_samples = []
        self.process_rss_samples = []
        self.daemon_cpu_samples = []
        self.gamecontrollerd_ps_samples = []
        self.started_run_utc = self.start_utc
        self.started_run_wall = self.start_wall
        self.haptics = {}
        self.backend_history = []
        self.haptic_error_lines = []
        self.haptic_error_count = 0
        self.event_count = 0
        self.event_last = None
        self.event_slots = {}
        self.general_lines = []
        self.csv_file = None
        self.csv_writer = None
        self.last_time_s = 0.0
        self.state = "unknown"
        self.saw_ingame_state = False
        self.last_ingame_wall = None
        self.log_missing_warned = False
        self._open_csv()
        self._signals()

    def _open_csv(self):
        exists = os.path.exists(self.csv_path)
        self.csv_file = open(self.csv_path, "a", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        if not exists:
            self.csv_writer.writerow([
                "wall_clock_utc", "monotonic_wall_s", "log_time_s", "phase",
                "diag_pn", "diag_wall_ms", "diag_gpu_ms", "frames_in_diag", "frame_ms_wall",
                "frame_ms_gpu", "rendered_fps", "game_pid", "game_cpu_pct", "game_rss_mb",
                "gamecontrollerd_pid", "gamecontrollerd_cpu_pct_ps",
                "haptics_slot1_backend", "haptics_slot1_errors", "haptics_slot1_core_errors",
                "haptics_slot1_events", "haptics_slot1_sent", "haptics_slot1_coalesced",
                "haptics_slot1_daemon_cpu", "haptics_error_lines",
            ])
            self.csv_file.flush()

    def _signals(self):
        def handler(signum, frame):
            self.stop_requested = True
        signal.signal(signal.SIGINT, handler)
        signal.signal(signal.SIGTERM, handler)

    def _ps_rows(self):
        try:
            proc = subprocess.run(["/bin/ps", "-Ao", "pid=,ppid=,%cpu=,rss=,comm="],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2.0)
            out = proc.stdout.decode("utf-8", "replace")
            rows = []
            for line in out.splitlines():
                parts = line.split(None, 4)
                if len(parts) < 5:
                    continue
                try:
                    pid = int(parts[0])
                    ppid = int(parts[1])
                    cpu = float(parts[2])
                    rss_kb = int(parts[3])
                except ValueError:
                    continue
                rows.append((pid, ppid, cpu, rss_kb, parts[4]))
            return rows
        except Exception:
            return []

    def _lookup_game_pid_from_file(self):
        if not self.pid_file:
            return None
        try:
            with open(self.pid_file, "r") as f:
                pid = int(f.read().strip())
            # Validate that the pid exists and looks like the game binary.
            with open(f"/proc/{pid}/comm", "r") as f:
                pass
        except Exception:
            pass
        # macOS has no /proc; validate via ps instead in sample_processes.

    def sample_processes(self, now):
        if now - self.last_process_sample < self.args.process_interval:
            return
        self.last_process_sample = now
        rows = self._ps_rows()
        if not rows:
            return
        total_cpu = sum(r[2] for r in rows if "/MacOS/" not in r[4] or "Steam" in r[4])
        self.ps_cpu_total = round(total_cpu, 1)
        # Game process: prefer pid file.
        wanted_pid = None
        if self.pid_file and os.path.exists(self.pid_file):
            try:
                wanted_pid = int(open(self.pid_file).read().strip())
            except Exception:
                wanted_pid = None
        def is_game_path(path):
            # comm is a filesystem path that may contain spaces ("DOOM The Dark Ages.app").
            p = path.strip()
            return p.endswith("/DoomTheDarkAges") or p == "DoomTheDarkAges"
        game_rows = [r for r in rows if is_game_path(r[4])]
        chosen = None
        if wanted_pid is not None:
            for r in game_rows:
                if r[0] == wanted_pid:
                    chosen = r
                    break
            if chosen is None:
                for r in rows:
                    if r[0] == wanted_pid and is_game_path(r[4]):
                        chosen = r
                        break
        if chosen is None and game_rows:
            chosen = game_rows[0]
        if chosen is not None:
            self.game_pid = chosen[0]
            self.game_cpu_pct = round(chosen[2], 1)
            self.game_rss_mb = round(chosen[3] / 1024.0, 1)
            self.process_cpu_samples.append(self.game_cpu_pct)
            self.process_rss_samples.append(self.game_rss_mb)
        else:
            # Keep pid if running under shim; otherwise clear only if pid file missing.
            if self.game_pid is not None:
                still = next((r for r in rows if r[0] == self.game_pid), None)
                if still is not None:
                    self.game_cpu_pct = round(still[2], 1)
                    self.game_rss_mb = round(still[3] / 1024.0, 1)
                else:
                    self.game_pid = None
                    self.game_cpu_pct = None
                    self.game_rss_mb = None
        # gamecontrollerd CPU (via ps; the haptics STAT line also reports proc_pid_rusage percent).
        gc_rows = [r for r in rows
                   if r[4].strip().endswith("/gamecontrollerd") or r[4].strip() == "gamecontrollerd"]
        if gc_rows:
            self.gamecontrollerd_pid = gc_rows[0][0]
            self.gamecontrollerd_cpu_pct = round(gc_rows[0][2], 1)
            self.gamecontrollerd_ps_samples.append(self.gamecontrollerd_cpu_pct)
        else:
            self.gamecontrollerd_pid = None
            self.gamecontrollerd_cpu_pct = None

    def _read_new_lines(self):
        if not os.path.exists(self.log_path):
            if not self.log_missing_warned:
                self.log_missing_warned = True
            return []
        try:
            st = os.stat(self.log_path)
        except OSError:
            return []
        if self.inode != st.st_ino:
            self.inode = st.st_ino
            self.offset = 0
            # New game run: reset per-run state but keep CSV/summary files (append).
            self._reset_run_state()
        if st.st_size < self.offset:
            self.offset = 0
            self._reset_run_state()
        if st.st_size == self.offset:
            return []
        try:
            with open(self.log_path, "rb") as f:
                f.seek(self.offset)
                data = f.read()
                self.offset = f.tell()
        except OSError:
            return []
        text = data.decode("utf-8", "replace")
        # Keep incomplete last line for next read.
        if not text.endswith("\n"):
            lines = text.split("\n")
            if lines:
                self.offset -= len(lines[-1].encode("utf-8", "replace"))
                text = "\n".join(lines[:-1])
        return [ln for ln in text.splitlines() if ln]

    def _reset_run_state(self):
        self.stats = SampleStats()
        self.last_pn = None
        self.haptics = {}
        self.haptic_error_lines = []
        self.haptic_error_count = 0
        self.event_count = 0
        self.event_last = None
        self.event_slots = {}
        self.backend_history = []
        self.process_cpu_samples = []
        self.process_rss_samples = []
        self.daemon_cpu_samples = []
        self.gamecontrollerd_ps_samples = []
        self.game_pid = None
        self.game_cpu_pct = None
        self.game_rss_mb = None
        self.state = "unknown"
        self.saw_ingame_state = False
        self.last_ingame_wall = None
        self.started_run_wall = time.time()
        self.started_run_utc = now_utc()

    def _apply_kv(self, slot, text):
        entry = self.haptics.setdefault(slot, {})
        for k, v in KV_RE.findall(text):
            if v.startswith('"') and v.endswith('"'):
                v = v[1:-1]
            if k in ("slot", "haptics", "disabled", "tripped", "active"):
                try:
                    entry[k] = int(v)
                except ValueError:
                    entry[k] = v
            elif k.lower().endswith("errors") or k in ("calls", "events", "sent", "coalesced", "max_latency_us"):
                try:
                    entry[k] = int(v)
                except ValueError:
                    entry[k] = v
            else:
                entry[k] = v
        if "events" in entry and isinstance(entry["events"], int):
            entry["events_total_queued"] = max(entry.get("events_total_queued", 0), entry["events"])
        return entry

    def process_line(self, raw_line, wall_now):
        time_s = None
        line = raw_line
        m = TS_RE.match(raw_line)
        if m:
            try:
                time_s = float(m.group(1))
                line = m.group(2)
            except ValueError:
                pass
        if time_s is None:
            time_s = wall_now - self.start_wall
        self.last_time_s = time_s

        if "GAME_STATE_INGAME" in line:
            if not self.saw_ingame_state:
                self.saw_ingame_state = True
                self.stats.ingame_reached = True
                self.stats.first_ingame_time = round(time_s, 3)
            self.state = "ingame"
            self.last_ingame_wall = wall_now
        elif "GAME_STATE_MAIN_MENU" in line:
            self.state = "main_menu"
        elif "GAME_STATE_LOADING" in line:
            self.state = "loading"

        dm = DIAG_RE.search(line)
        if dm:
            try:
                pn = int(dm.group(1))
                wall_ms = float(dm.group(2))
                gpu_ms = float(dm.group(6))
            except ValueError:
                dm = None
        if dm:
            frames = 2
            if self.last_pn is not None and pn > self.last_pn and 0 < (pn - self.last_pn) <= 8:
                frames = pn - self.last_pn
            self.last_pn = pn
            in_game = self.saw_ingame_state
            if in_game:
                wall_frame, gpu_frame, fps = self.stats.add(wall_ms, gpu_ms, frames, pn, time_s)
                if self.csv_writer:
                    slot1 = self.haptics.get("1", {})
                    self.csv_writer.writerow([
                        now_utc(), round(wall_now - self.start_wall, 3), round(time_s, 3), self.state,
                        pn, wall_ms, gpu_ms, frames, round(wall_frame, 3), round(gpu_frame, 3),
                        round(fps, 2), self.game_pid or "", self.game_cpu_pct if self.game_cpu_pct is not None else "",
                        self.game_rss_mb if self.game_rss_mb is not None else "",
                        self.gamecontrollerd_pid or "",
                        self.gamecontrollerd_cpu_pct if self.gamecontrollerd_cpu_pct is not None else "",
                        slot1.get("backend", ""), slot1.get("errors", ""), slot1.get("core_errors", ""),
                        slot1.get("events", ""), slot1.get("sent", ""), slot1.get("coalesced", ""),
                        slot1.get("daemon_cpu", ""), self.haptic_error_count,
                    ])
            return

        sm = STAT_RE.search(line)
        if sm:
            text = sm.group(1)
            km = re.search(r"slot=(\d+)", text)
            if km:
                slot = km.group(1)
                entry = self._apply_kv(slot, text)
                if "daemon_cpu" in entry:
                    try:
                        cpu = float(str(entry["daemon_cpu"]).rstrip("%"))
                        self.daemon_cpu_samples.append(cpu)
                    except ValueError:
                        pass
                return

        bm = BACKEND_RE.search(line)
        if bm:
            slot, backend, name, haptics, independent, reason = bm.groups()
            entry = self.haptics.setdefault(slot, {})
            entry.update(backend=backend, name=name, haptics=haptics, independent=independent, reason=reason)
            self.backend_history.append({"wall_utc": now_utc(), "time_s": round(time_s, 3),
                                         "slot": slot, "backend": backend, "name": name,
                                         "haptics": haptics, "independent": independent, "reason": reason})
            self.haptics.setdefault(slot, {}).setdefault("errors", 0)
            self.haptics.setdefault(slot, {}).setdefault("core_errors", 0)
            self.haptics.setdefault(slot, {}).setdefault("events", 0)
            self.haptics.setdefault(slot, {}).setdefault("sent", 0)
            self.haptics.setdefault(slot, {}).setdefault("coalesced", 0)
            return

        if "[haptics] ERROR" in line:
            self.haptic_error_count += 1
            if len(self.haptic_error_lines) < 40:
                self.haptic_error_lines.append({"wall_utc": now_utc(), "time_s": round(time_s, 3), "line": line.strip()})
            return

        em = EVENT_RE.search(line)
        if em:
            self.event_count += 1
            seq, slot, t_ms, left, right, backend, lmag, rmag = em.groups()
            self.event_last = {"seq": int(seq), "slot": int(slot), "t_ms": float(t_ms), "left": int(left),
                               "right": int(right), "backend": backend, "left_mag": int(lmag), "right_mag": int(rmag)}
            self.event_slots[slot] = self.event_slots.get(slot, 0) + 1
            return

        gm = GAMEPAD_RE.search(line)
        if gm:
            if len(self.general_lines) < 60:
                self.general_lines.append({"wall_utc": now_utc(), "time_s": round(time_s, 3), "line": line.strip()})
            return
        if "[xinput]" in line or "MT8-NATIVE-GUEST] device created" in line or "Steam initialized" in line:
            if len(self.general_lines) < 60:
                self.general_lines.append({"wall_utc": now_utc(), "time_s": round(time_s, 3), "line": line.strip()})

    def build_summary(self):
        haptics_summary = {}
        total_report_errors = 0
        total_core_errors = 0
        total_events = 0
        total_sent = 0
        total_coalesced = 0
        total_calls = 0
        for slot in sorted(self.haptics.keys(), key=lambda x: int(x) if x.isdigit() else 999):
            e = dict(self.haptics[slot])
            try:
                total_report_errors += int(e.get("errors", 0))
            except (ValueError, TypeError):
                pass
            try:
                total_core_errors += int(e.get("core_errors", 0))
            except (ValueError, TypeError):
                pass
            for key in ("events", "sent", "coalesced", "calls"):
                try:
                    value = int(e.get(key, 0))
                except (ValueError, TypeError):
                    value = 0
                if key == "events":
                    total_events += value
                elif key == "sent":
                    total_sent += value
                elif key == "coalesced":
                    total_coalesced += value
                elif key == "calls":
                    total_calls += value
            haptics_summary["slot_" + slot] = e
        haptics_summary["totals"] = {
            "report_errors": total_report_errors,
            "corehaptics_errors": total_core_errors,
            "events_queued": total_events,
            "events_sent": total_sent,
            "events_coalesced": total_coalesced,
            "xinput_calls": total_calls,
            "error_log_lines": self.haptic_error_count,
            "event_trace_lines": self.event_count,
        }
        summary = {
            "updated_utc": now_utc(),
            "monitor_started_utc": self.start_utc,
            "run_started_utc": getattr(self, "started_run_utc", self.start_utc),
            "log_path": self.log_path,
            "log_offset_bytes": self.offset,
            "phase": self.state,
            "duration_wall_s": round(time.time() - self.start_wall, 2),
            "game_pid": self.game_pid,
            "game_cpu_pct_latest": self.game_cpu_pct,
            "game_rss_mb_latest": self.game_rss_mb,
            "gamecontrollerd_pid": self.gamecontrollerd_pid,
            "gamecontrollerd_cpu_pct_ps_latest": self.gamecontrollerd_cpu_pct,
            "ps_total_cpu_pct_latest": self.ps_cpu_total,
            "performance": self.stats.summary(),
            "resources": {
                "game_cpu_pct_mean": round_or_none(statistics.mean(self.process_cpu_samples) if self.process_cpu_samples else None),
                "game_cpu_pct_max": round_or_none(max(self.process_cpu_samples) if self.process_cpu_samples else None),
                "game_rss_mb_max": round_or_none(max(self.process_rss_samples) if self.process_rss_samples else None),
                "gamecontrollerd_cpu_pct_ps_mean": round_or_none(statistics.mean(self.gamecontrollerd_ps_samples) if self.gamecontrollerd_ps_samples else None),
                "gamecontrollerd_cpu_pct_ps_max": round_or_none(max(self.gamecontrollerd_ps_samples) if self.gamecontrollerd_ps_samples else None),
                "gamecontrollerd_cpu_pct_proc_mean": round_or_none(statistics.mean(self.daemon_cpu_samples) if self.daemon_cpu_samples else None),
                "gamecontrollerd_cpu_pct_proc_max": round_or_none(max(self.daemon_cpu_samples) if self.daemon_cpu_samples else None),
            },
            "haptics": haptics_summary,
            "haptic_error_lines": self.haptic_error_lines,
            "backend_history": self.backend_history,
            "haptics_event_trace": {
                "trace_lines_seen": self.event_count,
                "by_slot": self.event_slots,
                "last_event": self.event_last,
            },
            "gamepad_xinput_lines": self.general_lines,
        }
        return summary

    def write_summary(self):
        summary = self.build_summary()
        tmp = self.summary_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(summary, f, indent=2)
        os.replace(tmp, self.summary_path)

    def run(self):
        if not hasattr(self, "started_run_utc"):
            self.started_run_utc = self.start_utc
            self.started_run_wall = self.start_wall
        self.write_summary()
        while not self.stop_requested:
            now = time.time()
            if os.path.exists(self.stop_path):
                break
            self.sample_processes(now)
            lines = self._read_new_lines()
            for ln in lines:
                self.process_line(ln, now)
            if now - self.last_csv_flush >= 0.5 and self.csv_file:
                self.csv_file.flush()
                self.last_csv_flush = now
            if now - self.last_summary_write >= 2.0:
                self.write_summary()
                self.last_summary_write = now
            time.sleep(self.args.poll_interval)
        self.sample_processes(time.time())
        self.write_summary()
        if self.csv_file:
            self.csv_file.flush()
            self.csv_file.close()


def main():
    parser = argparse.ArgumentParser(description="Monitor a Mac Tech 8 gameplay/haptics test")
    parser.add_argument("--log", default=os.path.expanduser("~/Library/Logs/MacTech8.log"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pid-file", default="")
    parser.add_argument("--poll-interval", type=float, default=0.15)
    parser.add_argument("--process-interval", type=float, default=0.5)
    args = parser.parse_args()
    m = Monitor(args)
    m.run()
    print("monitor stopped; summary:", m.summary_path)


if __name__ == "__main__":
    main()
