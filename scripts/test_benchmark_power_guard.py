"""Battery-policy tests use simulated readings and children, never a real GPU job."""

import contextlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import benchmark_power_guard as guard


def child(pid):
    process = Mock(pid=pid, returncode=None)
    process.poll.side_effect = lambda: process.returncode

    def wait(timeout):
        process.returncode = -signal.SIGINT
        return process.returncode

    process.wait.side_effect = wait
    return process


class BatteryPolicyTests(unittest.TestCase):
    def run_scenario(self, readings, children, finish_after, start_now=False):
        ticks = 0
        launches = 0
        samples = iter(readings)
        pending_children = iter(children)
        last_reading = None

        def read():
            nonlocal last_reading
            value = next(samples)
            if isinstance(value, Exception):
                last_reading = None
                raise value
            last_reading = value
            return value

        def start(command):
            nonlocal launches
            self.assertIsNotNone(last_reading)
            self.assertGreaterEqual(last_reading[0], 16 if start_now and launches == 0 else 30)
            self.assertTrue(last_reading[1])
            self.assertEqual(command[:2], ["caffeinate", "-i"])
            launches += 1
            return next(pending_children)

        def stopping(signum):
            self.assertTrue(last_reading is None or not last_reading[1] or last_reading[0] <= 15)

        for process in children:
            process.send_signal.side_effect = stopping

        def sleep(seconds):
            nonlocal ticks
            ticks += 1
            if ticks == finish_after:
                children[-1].returncode = 0
            if ticks > finish_after:
                self.fail("Controller failed to finish")

        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder) / "state.json"
            argv = ["guard", "--state-file", str(state)] + (["--start-now"] if start_now else []) + ["--", sys.executable,
                    "scripts/benchmark_keywords.py", "--output", "results.jsonl"]
            with (patch.object(sys, "argv", argv),
                  patch.object(guard, "read_battery", side_effect=read),
                  patch.object(guard.subprocess, "Popen", side_effect=start) as launch,
                  patch.object(guard.time, "sleep", side_effect=sleep),
                  patch.object(guard.signal, "signal"),
                  contextlib.redirect_stdout(io.StringIO())):
                self.assertEqual(guard.main(), 0)
            self.assertEqual(launch.call_count, len(children))
            self.assertEqual(json.loads(state.read_text())["status"], "complete")

    def test_charge_thresholds_and_resuming(self):
        first, second = child(101), child(102)
        self.run_scenario([(7, True), (29, True), (30, True), (16, True),
                           (15, True), (29, True), (30, True)], [first, second], 7)
        first.send_signal.assert_called_once_with(signal.SIGINT)
        second.send_signal.assert_not_called()

    def test_disconnection_stops_even_with_high_charge(self):
        first, second = child(101), child(102)
        self.run_scenario([(60, True), (90, False), (90, False), (30, True)],
                          [first, second], 4)
        first.send_signal.assert_called_once_with(signal.SIGINT)

    def test_start_now_is_one_time_and_keeps_the_pause_floor(self):
        first, second = child(101), child(102)
        self.run_scenario([(15, True), (26, False), (26, True), (15, True),
                           (20, True), (29, True), (30, True)], [first, second], 7, start_now=True)
        first.send_signal.assert_called_once_with(signal.SIGINT)

    def test_no_battery_reading_stops_and_waits(self):
        first, second = child(101), child(102)
        self.run_scenario([(30, True), ValueError("unreadable"), (29, True), (30, True)],
                          [first, second], 4)
        first.send_signal.assert_called_once_with(signal.SIGINT)

    def test_interrupted_controller_stops_its_child(self):
        process = child(101)
        with tempfile.TemporaryDirectory() as folder:
            argv = ["guard", "--state-file", str(Path(folder) / "state.json"), "--",
                    sys.executable, "scripts/benchmark_keywords.py", "--output", "results.jsonl"]
            with (patch.object(sys, "argv", argv),
                  patch.object(guard, "read_battery", return_value=(30, True)),
                  patch.object(guard.subprocess, "Popen", return_value=process),
                  patch.object(guard.time, "sleep", side_effect=KeyboardInterrupt),
                  patch.object(guard.signal, "signal"),
                  contextlib.redirect_stdout(io.StringIO()),
                  self.assertRaises(KeyboardInterrupt)):
                guard.main()
        process.send_signal.assert_called_once_with(signal.SIGINT)

    def test_unresponsive_child_is_terminated(self):
        process = child(101)
        process.wait.side_effect = [subprocess.TimeoutExpired("benchmark", 3),
                                    subprocess.TimeoutExpired("benchmark", 3), 0]
        guard.stop_benchmark(process)
        process.send_signal.assert_called_once_with(signal.SIGINT)
        process.terminate.assert_called_once()
        process.kill.assert_called_once()

    def test_macos_battery_output(self):
        self.assertEqual(guard.parse_battery("Now drawing from 'AC Power'\n7%; charging"), (7, True))
        self.assertEqual(guard.parse_battery("Now drawing from 'Battery Power'\n90%; discharging"), (90, False))
        for text in ("unavailable", "Now drawing from 'AC Power'\n101%", "7%; charging"):
            with self.assertRaises(ValueError):
                guard.parse_battery(text)


if __name__ == "__main__":
    unittest.main()
