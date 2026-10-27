import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from dashboard.jobs import active_job, cancel, command_for, launch, save


class JobTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.jobs = self.root / "jobs"
        self.jobs.mkdir()
        dataset = self.root / "data" / "fixture"
        dataset.mkdir(parents=True)
        save(dataset / "manifest.json", {"market": "binance_usdm", "complete": True, "start_ms": 0, "end_ms": 2000000000000})

    def tearDown(self):
        self.temp.cleanup()

    def test_command_allowlist_and_paths(self):
        params = {"dataset": "fixture", "generations": 64, "population": 128, "hold": 3}
        command, target = command_for("futures_train", params, "new_run", self.root)
        self.assertIn("model_core.futures", command)
        self.assertEqual(target, self.root / "research" / "new_run")
        for name in ("../other", "x;echo hello", "C:\\other"):
            with self.assertRaises(ValueError):
                command_for("futures_train", {**params, "dataset": name}, "new_run", self.root)
        with self.assertRaises(ValueError):
            command_for("shell", {}, "new_run", self.root)

    def test_date_validation(self):
        with self.assertRaises(ValueError):
            command_for("orderflow_data", {"start": "2026-09-02", "end": "2026-09-01"}, "new_run", self.root)
        with self.assertRaises(ValueError):
            command_for("orderflow_data", {"start": "2026-09-01", "end": "2099-01-01"}, "new_run", self.root)

    def test_launch_exclusive_and_cancel_without_process_signals(self):
        params = {"start": "2026-09-01", "end": "2026-09-02"}
        with patch("dashboard.jobs.subprocess.Popen") as popen:
            job = launch("orderflow_data", params, "test", self.root, self.jobs)
            self.assertEqual(active_job(self.jobs)["id"], job["id"])
            with self.assertRaisesRegex(ValueError, "已有任务"):
                launch("orderflow_data", params, "second", self.root, self.jobs)
            self.assertEqual(popen.call_count, 1)
            cancel(job["id"], self.jobs)
            self.assertTrue((self.jobs / job["id"] / "cancel").exists())

    def test_failed_spawn_unlocks(self):
        with patch("dashboard.jobs.subprocess.Popen", side_effect=OSError("cannot spawn")):
            with self.assertRaises(OSError):
                launch("orderflow_data", {"start": "2026-09-01", "end": "2026-09-02"}, "test", self.root, self.jobs)
        self.assertFalse((self.jobs / "active.lock").exists())

    def test_stale_worker_recovers_but_live_child_keeps_lock(self):
        name = "20261026_000000_abcdef12"
        folder = self.jobs / name
        folder.mkdir()
        job = {"id": name, "status": "running", "pid": 123, "child_pid": 456, "updated_at": "2020-01-01T00:00:00+00:00"}
        save(folder / "job.json", job)
        (self.jobs / "active.lock").write_text(name)
        with patch("dashboard.jobs.alive", side_effect=lambda pid: pid == 456):
            self.assertEqual(active_job(self.jobs)["status"], "orphaned")
        with patch("dashboard.jobs.alive", return_value=False):
            self.assertIsNone(active_job(self.jobs))
        self.assertEqual(json.loads((folder / "job.json").read_text(encoding="utf-8"))["status"], "interrupted")
        self.assertFalse((self.jobs / "active.lock").exists())

    def test_abandoned_initial_lock_recovers(self):
        lock = self.jobs / "active.lock"
        lock.write_text("unfinished")
        os.utime(lock, (time.time()-60, time.time()-60))
        self.assertIsNone(active_job(self.jobs))


if __name__ == "__main__":
    unittest.main()
