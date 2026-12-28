import contextlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import scheduler as s


CARDS = {"0": "GPU-A", "1": "GPU-B", "2": "GPU-C"}


class SchedulerTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(s, "STATE", self.root / "queue"))
        self.enterContext(patch.object(s, "CONFIG", self.root / "config.toml"))
        s.CONFIG.write_text("gpus = [1, 2]")
        self.enterContext(patch.object(s, "inventory", return_value=CARDS))
        self.busy = self.enterContext(patch.object(s, "smi", return_value=[]))
        self.db = self.enterContext(contextlib.closing(s.connect()))

    def submit(self, *command, pool=None, count=1):
        args = s.argparse.Namespace(gpus=pool, count=count, command=command or ["true"])
        with patch("builtins.print"):
            s.submit(self.db, args)
        return self.db.execute("SELECT max(id) FROM jobs").fetchone()[0]

    def row(self, job):
        return self.db.execute("SELECT * FROM jobs WHERE id=?", (job,)).fetchone()

    def test_default_example(self):
        s.CONFIG.unlink()
        self.assertEqual(s.configured_pool(), "1,2,3,4")

    @patch("scheduler.subprocess.run")
    def test_config_changes_apply_only_to_new_jobs(self, system):
        s.CONFIG.write_text("gpus = [2, 1]")
        first = self.submit()
        s.CONFIG.write_text("gpus = [0]")
        second = self.submit()
        s.dispatch(self.db)
        self.assertEqual(self.row(first)["gpus"], "2")
        self.assertEqual(self.row(second)["gpus"], "0")

    def test_pool_overrides(self):
        with patch.dict(os.environ, SCHEDULE_GPUS="0,2"), patch.object(s, "connect", return_value=self.db), \
                patch("builtins.print"):
            for argv, expected in [(["true"], "0,2"), (["--gpus", "1", "true"], "1")]:
                with patch("sys.argv", ["schedule", *argv]):
                    s.main()
                self.assertEqual(s.jobs(self.db)[-1]["pool"], expected)
        s.CONFIG.write_text('gpus = "all"')
        self.assertEqual(self.row(self.submit())["pool"], "0,1,2")

    def test_invalid_config(self):
        for config in ("", "gpus = []", "gpus = [true]", "gpus = [0, 0]", "gpus = [9]"):
            s.CONFIG.write_text(config)
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.submit()
        self.assertEqual(s.jobs(self.db), [])

    @patch("scheduler.subprocess.run")
    def test_fifo_and_reservations(self, system):
        first = self.submit(count=2)
        second = self.submit(pool="0")
        third = self.submit()
        self.busy.return_value = ["GPU-B"]
        s.dispatch(self.db)
        system.assert_not_called()
        self.busy.return_value = []
        s.dispatch(self.db)
        self.assertEqual(self.row(first)["gpus"], "1,2")
        self.assertEqual(self.row(second)["gpus"], "0")
        self.assertEqual(self.row(third)["state"], "queued")
        # No process has touched CUDA yet, so only the reservations protect the cards.
        system.return_value = subprocess.CompletedProcess([], 0, "".join(
            f"\t123.{self.row(i)['screen']}\t(Detached)\n" for i in (first, second)
        ))
        s.dispatch(self.db)
        self.assertEqual(self.row(third)["state"], "queued")
        s.finish(self.db, first, "done")
        s.dispatch(self.db)
        self.assertEqual(self.row(third)["gpus"], "1")

    @patch("scheduler.subprocess.run")
    def test_busy_gpu_and_killed_screen(self, system):
        job = self.submit()
        self.busy.return_value = ["GPU-B"]
        s.dispatch(self.db)
        self.assertEqual(self.row(job)["gpus"], "2")
        system.return_value = subprocess.CompletedProcess([], 1, "No Sockets found")
        s.dispatch(self.db)
        self.assertEqual(self.row(job)["state"], "lost")

    def test_queued_only_deletion(self):
        job = self.submit()
        s.remove(self.db, job)
        with patch("scheduler.subprocess.run") as system:
            s.launch(self.db, job, ["1"])
            system.assert_not_called()
            job = self.submit()
            s.dispatch(self.db)
            with self.assertRaises(ValueError):
                s.remove(self.db, job)

    def test_invalid_requests(self):
        for pool, count in [("0,0", 1), ("9", 1), (None, 0), (None, 3)]:
            with self.subTest(pool=pool, count=count), self.assertRaises(ValueError):
                self.submit(pool=pool, count=count)
        self.assertEqual(s.jobs(self.db), [])

    def test_cwd_argv_and_exit_status(self):
        with contextlib.chdir(self.root):
            job = self.submit("python3", "-c", """
import json, os, sys
with open('result.json', 'w') as f:
    json.dump([os.environ['CUDA_VISIBLE_DEVICES'], *sys.argv[1:]], f)
sys.exit(7)
""", "two words", "$HOME", "--flag", "", pool="2,1", count=2)
        with patch("scheduler.subprocess.run"):
            s.dispatch(self.db)
        s.run(self.db, job)
        self.assertEqual(json.loads((self.root / "result.json").read_text()),
                         ["2,1", "two words", "$HOME", "--flag", ""])
        self.assertEqual(self.row(job)["state"], "exit 7")

    def test_same_command_in_two_projects(self):
        jobs = {}
        for project in ("project one", "project two"):
            folder = self.root / project
            folder.mkdir()
            with contextlib.chdir(folder):
                Path("main.py").write_text(
                    "import sys, json\n"
                    "with open('args', 'w') as f: json.dump(sys.argv, f)\n"
                )
                jobs[folder] = self.submit("python3", "main.py", "name=test run")
        with patch("scheduler.subprocess.run"):
            s.dispatch(self.db)
        for folder, job in jobs.items():
            s.run(self.db, job)
            self.assertEqual(json.loads((folder / "args").read_text()), ["main.py", "name=test run"])

    @patch("scheduler.subprocess.run")
    def test_unknown_busy_device_pauses_queue(self, system):
        job = self.submit()
        self.busy.return_value = ["[N/A]"]
        with self.assertRaises(ValueError):
            s.dispatch(self.db)
        system.assert_not_called()
        self.assertEqual(self.row(job)["state"], "queued")
