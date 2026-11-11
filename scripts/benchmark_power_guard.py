#!/usr/bin/env python3
"""Run the resumable keyword benchmark only while macOS battery headroom permits."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import signal
import subprocess
import time


def parse_battery(text):
    match = re.search(r"(\d+)%", text)
    if not match or not 0 <= int(match[1]) <= 100:
        raise ValueError("Cannot read battery percentage")
    if "'AC Power'" not in text and "'Battery Power'" not in text:
        raise ValueError("Cannot read power source")
    return int(match[1]), "'AC Power'" in text


def read_battery():
    result = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True,
                            check=True, timeout=3)
    return parse_battery(result.stdout)


def stop_benchmark(process):
    """Interrupt safely so unfinished images are retried rather than timed across charging."""
    if process.poll() is not None:
        return
    for action in (lambda: process.send_signal(signal.SIGINT), process.terminate, process.kill):
        try:
            action()
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=3)
            return
        except subprocess.TimeoutExpired:
            pass
    raise RuntimeError("Could not stop benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pause-at", type=int, default=15)
    parser.add_argument("--resume-at", type=int, default=30)
    parser.add_argument("--start-now", action="store_true",
                        help="Allow the first start on external power above pause-at; later resumes use resume-at")
    parser.add_argument("--state-file", type=Path, default=Path(".benchmark-local/power-guard-state.json"))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not 5 < args.pause_at < args.resume_at <= 100:
        parser.error("Require 5 < pause-at < resume-at <= 100")
    if not command or not any(Path(word).name == "benchmark_keywords.py" for word in command):
        parser.error("Pass a resumable benchmark_keywords.py command after --")
    if "--output" not in command:
        parser.error("The benchmark command must have an --output log for resuming")
    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    process = None
    previous_message = None
    start_now_pending = args.start_now

    def status(mode, percent=None, ac_power=None, error=None):
        nonlocal previous_message
        data = {"status": mode, "battery_percent": percent, "ac_power": ac_power,
                "benchmark_pid": process.pid if process and process.poll() is None else None,
                "pause_at": args.pause_at, "resume_at": args.resume_at,
                "checked_at": datetime.now(timezone.utc).isoformat(), "error": error}
        temporary = args.state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(args.state_file)
        message = (mode, percent, ac_power, error)
        if message != previous_message:
            print(f"Power guard: {mode}; battery={percent}%; AC={ac_power}"
                  + (f"; {error}" if error else ""), flush=True)
            previous_message = message

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        while True:
            if process is not None and process.poll() is not None:
                result = process.returncode
                status("complete" if result == 0 else "benchmark_error")
                return result
            try:
                percent, ac_power = read_battery()
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                if process is not None:
                    stop_benchmark(process)
                    process = None
                status("waiting_for_battery_reading", error=str(exc))
                time.sleep(5)
                continue
            if process is None:
                if ac_power and (percent >= args.resume_at or (start_now_pending and percent > args.pause_at)):
                    process = subprocess.Popen(["caffeinate", "-i", *command])
                    start_now_pending = False
                    status("running", percent, ac_power)
                else:
                    status("waiting_for_charge", percent, ac_power)
            elif not ac_power or percent <= args.pause_at:
                stop_benchmark(process)
                process = None
                status("waiting_for_charge", percent, ac_power)
            else:
                status("running", percent, ac_power)
            time.sleep(5)
    finally:
        if process is not None:
            stop_benchmark(process)


if __name__ == "__main__":
    raise SystemExit(main())
