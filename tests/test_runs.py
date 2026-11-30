"""Tests for `sq run` specs, batch scripts, and the in-job supervisor (resume, snapshots, best state)."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from slurm_autoshard.cli import main as cli_main
from slurm_autoshard.cli import sweep_run_specs
from slurm_autoshard.jobs import BestSpec, RunSpec, build_array_script, build_run_script, merge_settings
from slurm_autoshard.runner import Supervisor

# A stand-in trainer: resumes from <run>/ckpt/latest, writes one checkpoint dir per step (with a 2 MiB "weights"
# file and a small pointer file rewritten in place), appends a score per step, optionally fails at a given step.
TRAINER = textwrap.dedent(
    """
    import json, os, sys, time
    run = os.environ["SQ_RUN_DIR"]
    ck = os.path.join(run, "ckpt")
    steps = int(os.environ.get("STEPS", "5"))
    fail_at = int(os.environ.get("FAIL_AT", "-1"))
    delay = float(os.environ.get("DELAY", "0"))
    scores = [float(x) for x in os.environ.get("SCORES", "").split(",") if x]
    start = 0
    if os.path.exists(os.path.join(ck, "latest")):
        start = int(open(os.path.join(ck, "latest")).read())
    with open(os.path.join(run, "starts.txt"), "a") as f:
        f.write(f"{start}\\n")
    for step in range(start + 1, start + steps + 1):
        d = os.path.join(ck, str(step))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "weights.bin"), "wb") as f:
            f.write(bytes([step % 256]) * (2 << 20))
        with open(os.path.join(ck, "latest"), "w") as f:
            f.write(str(step))
        old = os.path.join(ck, str(step - 2))
        if os.path.isdir(old):
            for n in os.listdir(old):
                os.remove(os.path.join(old, n))
            os.rmdir(old)
        score = scores[step - 1] if step - 1 < len(scores) else 0.0
        with open(os.path.join(run, "scores.jsonl"), "a") as f:
            f.write(json.dumps({"step": step, "episode/score": score}) + "\\n")
        if step == fail_at:
            sys.exit(3)
        time.sleep(delay)
    """
)


class RunTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.trainer = self.root / "trainer.py"
        self.trainer.write_text(TRAINER, encoding="utf-8")
        self.log = open(self.root / "sq.log", "w")  # noqa: SIM115 - closed in tearDown

    def tearDown(self) -> None:
        self.log.close()
        self.tmp.cleanup()

    def spec(self, **kw) -> RunSpec:
        base = {
            "name": "run_a",
            "group": "exp",
            "command": f"{sys.executable} {self.trainer}",
            "run_root": str(self.root / "shared"),
            "local_root": str(self.root / "node1"),
            "local_subdirs": ("ckpt",),
            "snapshot_every": 0,
            "progress_cmd": 'cat "$SQ_STATE_DIR/ckpt/latest"',
            "poll_seconds": 1,
        }
        base.update(kw)
        return RunSpec.from_dict(base)

    def run_sup(self, spec: RunSpec, **env) -> int:
        old = dict(os.environ)
        os.environ.update({k: str(v) for k, v in env.items()})
        try:
            return Supervisor(spec, in_slurm=False, log=self.log).run()
        finally:
            os.environ.clear()
            os.environ.update(old)

    def starts(self, spec: RunSpec) -> list:
        return [int(x) for x in (spec.run_dir / "starts.txt").read_text().split()]

    def state(self, spec: RunSpec) -> dict:
        return json.loads((spec.run_dir / ".sq" / "state.json").read_text())


class TestRunSpec(unittest.TestCase):
    def test_paths_and_run_id_are_stable(self) -> None:
        s = RunSpec(name="a1", command="true", group="g", run_root="/shared/runs", local_root="/local")
        self.assertEqual(s.run_dir, Path("/shared/runs/g/a1"))
        self.assertEqual(s.local_dir, Path("/local/g/a1"))
        self.assertEqual(s.run_id, RunSpec(name="a1", command="x", group="g", run_root="/shared/runs").run_id)
        self.assertTrue(s.run_id.startswith("g-a1-"))

    def test_roundtrip_and_validation(self) -> None:
        s = RunSpec.from_dict({"name": "a", "command": ["echo", "hi there"], "local_subdirs": ["ckpt"],
                               "env": {"X": "1"}, "best": {"file": "m.jsonl", "key": "score", "smooth": 3}})
        self.assertEqual(s.command, "echo 'hi there'")
        self.assertEqual(RunSpec.from_dict(s.to_dict()), s)
        self.assertEqual(s.best_source, "ckpt")
        with self.assertRaises(ValueError):
            RunSpec(name="bad name", command="x").validate()
        with self.assertRaises(ValueError):
            RunSpec(name="a", command="x", local_subdirs=("last",)).validate()
        with self.assertRaises(ValueError):
            RunSpec.from_dict({"name": "a", "command": "x", "nonsense": 1})
        with self.assertRaises(ValueError):
            BestSpec.from_dict({"file": "f", "key": "k", "mode": "up"})

    def test_merge_settings_env_and_files(self) -> None:
        m = merge_settings({"env": {"A": "1", "B": "1"}, "env_files": ["~/a"], "cpus": 2},
                           {"env": {"B": "2"}, "env_files": ["~/b"], "cpus": None})
        self.assertEqual(m["env"], {"A": "1", "B": "2"})
        self.assertEqual(m["env_files"], ["~/a", "~/b"])
        self.assertEqual(m["cpus"], 2)

    def test_run_script(self) -> None:
        s = RunSpec(name="r1", command="python train.py", run_root="/shared/runs", shards=50, cpus=4, mem="12G",
                    constraint="bf16", nice=10)
        script = build_run_script(s)
        for line in ("#SBATCH --job-name=r1", "#SBATCH --gres=shard:50", "#SBATCH --cpus-per-task=4",
                     "#SBATCH --mem=12G", "#SBATCH --requeue", '#SBATCH --constraint="bf16"', "#SBATCH --nice=10",
                     "#SBATCH --output=/shared/runs/r1/slurm-%j.out", "#SBATCH --signal=B:USR1@300",
                     "exec sq exec /shared/runs/r1/.sq/spec.json"):
            self.assertIn(line, script)
        self.assertIn("--gres=gpu:1", build_run_script(RunSpec(name="r", command="x", gres="gpu:1")))

    def test_array_script_maps_tasks_to_specs(self) -> None:
        specs = [RunSpec(name=f"s_{i}", command="x", group="sw", run_root="/r") for i in range(3)]
        script = build_array_script(specs, "sw")
        self.assertIn("#SBATCH --array=0-2", script)
        self.assertIn("2) SPEC=/r/sw/s_2/.sq/spec.json ;;", script)

    def test_sweep_run_specs(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            preset = Path(d) / "preset.toml"
            preset.write_text('run_root = "/r"\nlocal_subdirs = ["ckpt"]\ncpus = 3\n[env]\nTRACKER = "on"\n')
            raw = {"name": "sw", "command": "train --seed {seed}", "seeds": [0, 4],
                   "run": {"preset": "preset.toml", "name": "sw_seed{seed}", "shards": 25}}
            specs = sweep_run_specs(raw, str(Path(d) / "sweep.toml"))
        self.assertEqual([s.name for s in specs], ["sw_seed0", "sw_seed4"])
        self.assertEqual(specs[1].command, "train --seed 4")
        self.assertEqual(specs[1].run_dir, Path("/r/sw/sw_seed4"))
        self.assertEqual((specs[0].cpus, specs[0].shards), (3, 25))
        self.assertEqual(dict(specs[1].env), {"TRACKER": "on", "SEED": "4"})

    def test_cli_run_dry_run(self) -> None:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["run", "--name", "t1", "--shards", "50", "--run-root", "/r", "--dry-run",
                           "--", "python", "train.py", "--lr", "3e-4"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("#SBATCH --gres=shard:50", out)
        self.assertIn('"command": "python train.py --lr 3e-4"', out)

    def test_cli_resubmit_dry_run(self) -> None:
        import io
        import tempfile
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            spec = RunSpec.from_dict({"name": "t2", "command": "python train.py", "run_root": tmp, "mem": "12G",
                                      "shards": 50, "nodelist": "gpu-node-01"})
            spec.run_dir.mkdir(parents=True)
            spec.write_spec()
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["resubmit", str(spec.run_dir), "--mem", "20G", "--nodelist", "", "--dry-run"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("#SBATCH --mem=20G", out)
            self.assertNotIn("gpu-node-01", out)
            self.assertIn('"command": "python train.py"', out)
            self.assertEqual(cli_main(["resubmit", str(Path(tmp) / "missing"), "--dry-run"]), 2)


class TestSupervisor(RunTestBase):
    def test_fresh_run_layout_snapshot_and_done(self) -> None:
        spec = self.spec()
        self.assertEqual(self.run_sup(spec, STEPS=4), 0)
        link = spec.run_dir / "ckpt"
        self.assertTrue(link.is_symlink())
        self.assertEqual(os.readlink(link), str(spec.local_dir / "ckpt"))
        last = spec.run_dir / "last"
        self.assertEqual((last / "ckpt" / "latest").read_text(), "4")
        self.assertEqual(json.loads((last / ".sq-snapshot.json").read_text())["progress"], 4.0)
        self.assertFalse((last / "ckpt" / "2").exists())  # pruned dirs are mirrored
        self.assertEqual(self.state(spec)["status"], "done")
        self.assertTrue((spec.run_dir / "scores.jsonl").exists())  # small files written straight to the run dir

    def test_resume_from_snapshot_on_another_node(self) -> None:
        spec = self.spec()
        self.assertEqual(self.run_sup(spec, STEPS=3), 0)
        moved = self.spec(local_root=str(self.root / "node2"))  # same run, different node-local disk
        self.assertEqual(self.run_sup(moved, STEPS=2), 0)
        self.assertEqual(self.starts(spec), [0, 3])
        self.assertEqual((moved.local_dir / "ckpt" / "latest").read_text(), "5")
        events = [json.loads(l) for l in (spec.run_dir / ".sq" / "events.jsonl").read_text().splitlines()]
        self.assertEqual([e["source"] for e in events if e["event"] == "resume"], ["fresh", "snapshot"])

    def test_local_state_newer_than_snapshot_wins(self) -> None:
        spec = self.spec()
        self.assertEqual(self.run_sup(spec, STEPS=3), 0)
        # Simulate progress made after the last snapshot (e.g. the final copy failed): local is at step 7.
        ck = spec.local_dir / "ckpt"
        (ck / "7").mkdir()
        (ck / "latest").write_text("7")
        self.assertEqual(self.run_sup(spec, STEPS=1), 0)
        self.assertEqual(self.starts(spec), [0, 7])

    def test_stale_local_state_loses_to_newer_snapshot(self) -> None:
        spec = self.spec()
        self.assertEqual(self.run_sup(spec, STEPS=2), 0)
        other = self.spec(local_root=str(self.root / "node2"))
        self.assertEqual(self.run_sup(other, STEPS=3), 0)  # continued on node2 to step 5
        self.assertEqual(self.run_sup(spec, STEPS=1), 0)  # back on node1, whose local state is at step 2
        self.assertEqual(self.starts(spec), [0, 2, 5])

    def test_failure_counts_and_snapshot_still_taken(self) -> None:
        spec = self.spec(max_retries=1)
        self.assertEqual(self.run_sup(spec, STEPS=5, FAIL_AT=2), 3)
        st = self.state(spec)
        self.assertEqual((st["failures"], st["status"]), (1, "failed"))  # outside Slurm nothing can requeue
        self.assertEqual((spec.run_dir / "last" / "ckpt" / "latest").read_text(), "2")
        self.assertEqual(self.run_sup(spec, STEPS=5, FAIL_AT=4), 3)
        self.assertEqual(self.state(spec)["status"], "failed")

    def test_failures_carry_over_only_across_slurm_restarts(self) -> None:
        spec = self.spec(max_retries=5)
        self.run_sup(spec, STEPS=5, FAIL_AT=1)
        self.run_sup(spec, STEPS=5, FAIL_AT=2, SLURM_RESTART_COUNT=1)  # requeued attempt of the same job
        self.assertEqual(self.state(spec)["failures"], 2)
        self.run_sup(spec, STEPS=5, FAIL_AT=3)  # a new submission
        self.assertEqual(self.state(spec)["failures"], 1)
        self.assertEqual(self.run_sup(spec, STEPS=1), 0)
        st = self.state(spec)
        self.assertEqual((st["status"], st["failures"], st["exit_code"]), ("done", 0, 0))

    def test_signal_after_child_exit_is_ignored(self) -> None:
        sup = Supervisor(self.spec(), in_slurm=False, log=self.log)
        sup.child_exited = True
        sup._on_signal(signal.SIGTERM, None)
        self.assertIsNone(sup.stop_reason)

    def test_best_uses_smoothed_metric_and_links_large_files(self) -> None:
        # raw max is the spike at step 2; the 2-step moving average peaks at steps 5-6 (0.8, 0.9 -> 0.85).
        scores = "0.1,1.0,0.1,0.2,0.8,0.9,0.3,0.2"
        spec = self.spec(best=BestSpec(file="scores.jsonl", key="episode/score", smooth=2))
        self.assertEqual(self.run_sup(spec, STEPS=8, SCORES=scores, DELAY=0.6), 0)
        best = spec.run_dir / "best"
        meta = json.loads((best / ".sq-best.json").read_text())
        self.assertAlmostEqual(meta["value"], 0.85)
        self.assertIn(meta["step"], (6,))
        kept = int((best / "ckpt" / "latest").read_text())
        self.assertGreaterEqual(kept, 5)
        self.assertLessEqual(kept, 8)
        local_best = spec.local_dir / ".sq" / "best" / "ckpt" / str(kept) / "weights.bin"
        if (spec.local_dir / "ckpt" / str(kept) / "weights.bin").exists():
            self.assertEqual(os.stat(local_best).st_ino,
                             os.stat(spec.local_dir / "ckpt" / str(kept) / "weights.bin").st_ino)

    def test_best_survives_resume_without_regressing(self) -> None:
        spec = self.spec(best=BestSpec(file="scores.jsonl", key="episode/score"))
        self.assertEqual(self.run_sup(spec, STEPS=3, SCORES="0.2,0.9,0.1", DELAY=0.6), 0)
        moved = self.spec(local_root=str(self.root / "node2"), best=spec.best)
        self.assertEqual(self.run_sup(moved, STEPS=2, SCORES="0.2,0.9,0.1,0.3,0.4", DELAY=0.6), 0)
        meta = json.loads((spec.run_dir / "best" / ".sq-best.json").read_text())
        self.assertAlmostEqual(meta["value"], 0.9)  # later, lower scores did not replace it

    def test_periodic_snapshot(self) -> None:
        spec = self.spec(snapshot_every=1)
        self.assertEqual(self.run_sup(spec, STEPS=4, DELAY=1.2), 0)
        events = [json.loads(l) for l in (spec.run_dir / ".sq" / "events.jsonl").read_text().splitlines()]
        reasons = [e["reason"] for e in events if e["event"] == "snapshot"]
        self.assertIn("periodic", reasons)
        self.assertEqual(reasons[-1], "exit")

    def test_stall_watchdog_stops_a_silent_command_as_a_failure(self) -> None:
        spec = self.spec(stall_file="scores.jsonl", stall_seconds=2, term_grace_seconds=2, max_retries=1)
        t0 = time.time()
        rc = self.run_sup(spec, STEPS=3, DELAY=30)  # writes step 1, then goes quiet
        self.assertLess(time.time() - t0, 20)
        self.assertNotEqual(rc, 0)
        st = self.state(spec)
        self.assertEqual((st["status"], st["failures"]), ("failed", 1))  # outside Slurm nothing can requeue
        events = [json.loads(l) for l in (spec.run_dir / ".sq" / "events.jsonl").read_text().splitlines()]
        self.assertIn("stall", [e["event"] for e in events])
        self.assertEqual([e.get("reason") for e in events if e["event"] == "fail"], ["stall"])
        self.assertEqual((spec.run_dir / "last" / "ckpt" / "latest").read_text(), "1")

    def test_stall_watchdog_leaves_an_active_command_alone(self) -> None:
        spec = self.spec(stall_file="scores.jsonl", stall_seconds=3)
        self.assertEqual(self.run_sup(spec, STEPS=4, DELAY=1), 0)
        self.assertEqual(self.state(spec)["status"], "done")
        with self.assertRaises(ValueError):
            self.spec(stall_seconds=5).validate()

    def test_existing_real_dir_is_moved_to_local_disk(self) -> None:
        spec = self.spec()
        (spec.run_dir / "ckpt" / "3").mkdir(parents=True)
        (spec.run_dir / "ckpt" / "latest").write_text("3")
        self.assertEqual(self.run_sup(spec, STEPS=1), 0)
        self.assertTrue((spec.run_dir / "ckpt").is_symlink())
        self.assertEqual(self.starts(spec), [3])

    def test_unchanged_large_files_are_linked_between_snapshots(self) -> None:
        spec = self.spec()
        sup = Supervisor(spec, in_slurm=False, log=self.log)
        sup.setup_layout()
        ck = spec.local_dir / "ckpt"
        (ck / "big.bin").write_bytes(b"x" * (2 << 20))
        (ck / "latest").write_text("1")
        self.assertTrue(sup.snapshot("t1"))
        ino1 = os.stat(spec.run_dir / "last" / "ckpt" / "big.bin").st_ino
        (ck / "latest").write_text("2")  # same size, possibly same second: must still be copied
        self.assertTrue(sup.snapshot("t2"))
        self.assertEqual(os.stat(spec.run_dir / "last" / "ckpt" / "big.bin").st_ino, ino1)
        self.assertEqual((spec.run_dir / "last" / "ckpt" / "latest").read_text(), "2")

    def test_incomplete_copy_never_replaces_the_previous_snapshot(self) -> None:
        from unittest import mock

        from slurm_autoshard import runner

        spec = self.spec()
        sup = Supervisor(spec, in_slurm=False, log=self.log)
        sup.setup_layout()
        ck = spec.local_dir / "ckpt"
        (ck / "latest").write_text("1")
        self.assertTrue(sup.snapshot("t1"))
        (ck / "latest").write_text("2")
        # Every pass loses a file part-way: the snapshot must fail and <run dir>/last keep the earlier copy.
        with mock.patch.object(runner, "_copy_tree", side_effect=FileNotFoundError("gone")):
            self.assertFalse(sup.snapshot("t2"))
        self.assertEqual((spec.run_dir / "last" / "ckpt" / "latest").read_text(), "1")
        self.assertFalse((spec.run_dir / ".sq" / "last.tmp").exists())
        self.assertTrue(sup.snapshot("t3"))
        self.assertEqual((spec.run_dir / "last" / "ckpt" / "latest").read_text(), "2")

    def test_sigterm_stops_child_and_takes_final_snapshot(self) -> None:
        spec = self.spec(term_grace_seconds=5)
        spec.run_dir.mkdir(parents=True)
        spec.write_spec()
        env = dict(os.environ, STEPS="100", DELAY="0.3", PYTHONPATH=str(Path(__file__).resolve().parents[1]))
        proc = subprocess.Popen([sys.executable, "-m", "slurm_autoshard.cli", "exec", str(spec.spec_path)],
                                env=env, stdout=self.log, stderr=self.log)
        latest = spec.local_dir / "ckpt" / "latest"
        deadline = time.time() + 20
        while time.time() < deadline and not (latest.exists() and latest.read_text() >= "3"):
            time.sleep(0.2)
        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=30)
        self.assertNotEqual(rc, 0)
        self.assertEqual(self.state(spec)["status"], "stopped")
        snap = (spec.run_dir / "last" / "ckpt" / "latest").read_text()
        self.assertEqual(snap, latest.read_text())


if __name__ == "__main__":
    unittest.main()
