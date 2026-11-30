"""In-job supervisor (`sq exec SPEC`): layout, resume, snapshots, best-state tracking and requeue.

Runs inside the Slurm batch job (or by hand on any machine for testing). Steps:

1. Layout: create the local dir and make each ``local_subdirs`` entry inside the run dir a symlink to it.
2. Resume: compare the progress of the local state with the progress recorded in ``<run dir>/last``; if the
   snapshot is newer (e.g. the job moved to another node), copy it to the local dir first.
3. Run the command (own process group) while copying the local state to ``<run dir>/last`` every
   ``snapshot_every`` seconds and tracking the ``best`` metric.
4. On exit (success, failure, scancel, time limit): final snapshot and best copy. A failed attempt is requeued up to
   ``max_retries`` times; a time-limit stop is always requeued (it continues from the snapshot).

Progress is a number: the output of ``progress_cmd`` (run with ``SQ_STATE_DIR`` pointing at a state dir) or, by
default, the newest file modification time in the state.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

from .jobs import SPEC_DIRNAME, RunSpec

SNAP_META = ".sq-snapshot.json"
BEST_META = ".sq-best.json"


def _now() -> float:
    return time.time()


class Supervisor:
    def __init__(self, spec: RunSpec, in_slurm: bool | None = None, log=None):
        self.spec = spec
        self.run_dir = spec.run_dir
        self.local_dir = spec.local_dir
        self.meta_dir = self.run_dir / SPEC_DIRNAME
        self.in_slurm = bool(os.environ.get("SLURM_JOB_ID")) if in_slurm is None else in_slurm
        self.node = socket.gethostname().split(".")[0]
        self._log_stream = log or sys.stderr
        self.child: subprocess.Popen | None = None
        self.stop_reason: str | None = None  # "signal" | "time_limit" | "stall"
        self.child_exited = False
        self.best_value: float | None = None
        self.best_dirty = False
        self._best_offset = 0
        self._best_window: deque[float] = deque(maxlen=spec.best.smooth if spec.best else 1)

    # ------------------------------------------------------------------ logging / state
    def log(self, msg: str) -> None:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[sq {stamp} {self.node}] {msg}", file=self._log_stream, flush=True)

    def event(self, kind: str, **data: Any) -> None:
        rec = {"time": _now(), "event": kind, "node": self.node, "job_id": os.environ.get("SLURM_JOB_ID")}
        rec.update(data)
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        with (self.meta_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def _state_path(self) -> Path:
        return self.meta_dir / "state.json"

    def load_state(self) -> dict[str, Any]:
        try:
            return json.loads(self._state_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def save_state(self, **updates: Any) -> dict[str, Any]:
        st = self.load_state()
        st.update(updates)
        self._write_state(st)
        return st

    def _write_state(self, st: dict[str, Any]) -> None:
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path().with_suffix(".tmp")
        tmp.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self._state_path())

    # ------------------------------------------------------------------ layout
    def setup_layout(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        for sub in self.spec.local_subdirs:
            target = self.local_dir / sub
            target.mkdir(parents=True, exist_ok=True)
            link = self.run_dir / sub
            if link.is_symlink():
                if os.readlink(link) != str(target):
                    link.unlink()
                    link.symlink_to(target)
            elif link.exists():
                # A real directory (e.g. a run started without sq): move its contents to the local disk.
                for item in link.iterdir():
                    dest = target / item.name
                    if dest.exists():
                        if dest.is_dir() and not dest.is_symlink():
                            shutil.rmtree(dest)
                        else:
                            dest.unlink()
                    shutil.move(str(item), str(dest))
                link.rmdir()
                link.symlink_to(target)
                self.log(f"moved existing {link} to local disk")
            else:
                link.symlink_to(target)

    # ------------------------------------------------------------------ progress
    def _has_files(self, state_dir: Path) -> bool:
        for sub in self.spec.local_subdirs:
            d = state_dir / sub
            if d.is_dir() and any(d.iterdir()):
                return True
        return False

    def progress(self, state_dir: Path) -> float | None:
        if not self._has_files(state_dir):
            return None
        if self.spec.progress_cmd:
            env = dict(os.environ, SQ_STATE_DIR=str(state_dir))
            try:
                p = subprocess.run(["bash", "-c", self.spec.progress_cmd], env=env, capture_output=True,
                                   text=True, timeout=120, check=False)
                return float(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else None
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                return None
        newest = None
        for sub in self.spec.local_subdirs:
            for root, _dirs, files in os.walk(state_dir / sub):
                for name in files:
                    try:
                        m = os.lstat(os.path.join(root, name)).st_mtime
                    except OSError:
                        continue
                    newest = m if newest is None or m > newest else newest
        return newest

    def _snapshot_dir(self, kind: str) -> Path | None:
        d = self.run_dir / kind
        if d.is_dir():
            return d
        old = self.run_dir / SPEC_DIRNAME / f"{kind}.old"  # interrupted swap
        return old if old.is_dir() else None

    @staticmethod
    def _read_meta(d: Path | None, name: str) -> dict[str, Any]:
        if d is None:
            return {}
        try:
            return json.loads((d / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    # ------------------------------------------------------------------ copying
    def _copy_stable(self, subs: list[tuple[Path, str]], tmp: Path, prev: Path | None,
                     link_from_prev: bool = True) -> None:
        """Copy each (src, sub) into a fresh tmp/sub, repeating until the source did not change during a pass,
        so the copy is a consistent view of state that is being rewritten. Large files identical (size and
        mtime in ns) to the previous copy are hard-linked from it instead of copied."""
        link_min = self.spec.best.link_min_bytes if self.spec.best is not None else 1 << 20
        missing: FileNotFoundError | None = None
        for _attempt in range(4):
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            try:
                before = {sub: _manifest(src) for src, sub in subs}
                for src, sub in subs:
                    ld = (prev / sub if sub else prev) if (prev is not None and link_from_prev) else None
                    _copy_tree(src, tmp / sub if sub else tmp, ld, link_min)
                after = {sub: _manifest(src) for src, sub in subs}
            except FileNotFoundError as e:
                missing = e  # a file vanished mid-copy (state being rewritten): try again
                continue
            if before == after:
                return
            missing = None
        if missing is not None:
            # The last pass stopped part-way, so tmp is incomplete: never publish it as a snapshot.
            shutil.rmtree(tmp, ignore_errors=True)
            raise OSError(f"state kept changing during the copy (last pass incomplete: {missing})")
        self.log("warning: state kept changing during the copy; keeping the last (complete) pass")

    def _swap_in(self, tmp: Path, kind: str) -> None:
        final = self.run_dir / kind
        old = self.meta_dir / f"{kind}.old"
        if old.exists():
            shutil.rmtree(old)
        if final.exists():
            os.replace(final, old)
        os.replace(tmp, final)
        if old.exists():
            shutil.rmtree(old)

    def snapshot(self, reason: str) -> bool:
        """Copy the local state to <run dir>/last (consistent copy, unchanged files hard-linked)."""
        if not self.spec.local_subdirs or not self._has_files(self.local_dir):
            return False
        t0 = _now()
        tmp = self.meta_dir / "last.tmp"
        prev = self._snapshot_dir("last")
        try:
            self._copy_stable([(self.local_dir / s, s) for s in self.spec.local_subdirs], tmp, prev)
            prog = self.progress(self.local_dir)
            (tmp / SNAP_META).write_text(json.dumps(
                {"progress": prog, "time": _now(), "node": self.node, "reason": reason}) + "\n", encoding="utf-8")
            self._swap_in(tmp, "last")
        except Exception as e:  # noqa: BLE001 - never let a failed copy kill the run
            self.log(f"snapshot ({reason}) failed: {e!r}")
            self.event("snapshot_failed", reason=reason, error=repr(e)[:300])
            return False
        self.log(f"snapshot ({reason}) done in {_now() - t0:.0f}s, progress {prog}")
        self.event("snapshot", reason=reason, progress=prog, seconds=round(_now() - t0, 1))
        return True

    def stage_in(self) -> str:
        """Resume source: 'local', 'snapshot' (copied in) or 'fresh'."""
        if not self.spec.local_subdirs:
            return "fresh"
        snap = self._snapshot_dir("last")
        snap_prog = self._read_meta(snap, SNAP_META).get("progress")
        local_prog = self.progress(self.local_dir)
        if snap is not None and snap_prog is not None and (local_prog is None or snap_prog > local_prog):
            tmp = self.local_dir / SPEC_DIRNAME / "stage.tmp"
            subs = [(snap / sub, sub) for sub in self.spec.local_subdirs if (snap / sub).is_dir()]
            self._copy_stable(subs, tmp, None, link_from_prev=False)
            for sub in self.spec.local_subdirs:
                dest = self.local_dir / sub
                shutil.rmtree(dest, ignore_errors=True)
                if (tmp / sub).is_dir():
                    os.replace(tmp / sub, dest)
                else:
                    dest.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(tmp, ignore_errors=True)
            self.log(f"resuming from {snap} (progress {snap_prog}; local {local_prog})")
            src_kind = "snapshot"
        elif local_prog is not None:
            self.log(f"resuming from local state (progress {local_prog}; snapshot {snap_prog})")
            src_kind = "local"
        else:
            src_kind = "fresh"
        self.event("resume", source=src_kind, local_progress=local_prog, snapshot_progress=snap_prog)
        return src_kind

    # ------------------------------------------------------------------ best tracking
    def _best_local(self) -> Path:
        return self.local_dir / SPEC_DIRNAME / "best"

    def _load_best_value(self) -> None:
        for d in (self._best_local(), self._snapshot_dir("best")):
            meta = self._read_meta(d, BEST_META)
            if "value" in meta:
                v = float(meta["value"])
                if self.best_value is None or self._better(v, self.best_value):
                    self.best_value = v

    def _better(self, a: float, b: float) -> bool:
        assert self.spec.best is not None
        return a > b if self.spec.best.mode == "max" else a < b

    def _read_metric_records(self) -> list[dict[str, Any]]:
        best = self.spec.best
        assert best is not None
        path = self.run_dir / best.file
        try:
            size = path.stat().st_size
        except OSError:
            return []
        if size < self._best_offset:
            self._best_offset = 0
        recs: list[dict[str, Any]] = []
        with path.open("rb") as f:
            f.seek(self._best_offset)
            data = f.read()
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self._best_offset += end + 1
        for line in data[: end + 1].splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and best.key in rec:
                recs.append(rec)
        return recs

    def best_warm_start(self) -> None:
        """Feed existing metric values into the window without triggering (after a resume)."""
        if self.spec.best is None:
            return
        self._load_best_value()
        for rec in self._read_metric_records():
            try:
                self._best_window.append(float(rec[self.spec.best.key]))
            except (TypeError, ValueError):
                pass

    def best_poll(self) -> None:
        best = self.spec.best
        if best is None:
            return
        # All records read in one poll map to the same saved state, so capture at most once per poll.
        cand: tuple[float, Any] | None = None
        for rec in self._read_metric_records():
            try:
                self._best_window.append(float(rec[best.key]))
            except (TypeError, ValueError):
                continue
            if len(self._best_window) < best.smooth:
                continue
            value = sum(self._best_window) / len(self._best_window)
            ref = cand[0] if cand is not None else self.best_value
            if ref is None or self._better(value, ref):
                cand = (value, rec.get(best.step_key))
        if cand is not None and self._capture_best(cand[0], cand[1]):
            self.best_value = cand[0]

    def _capture_best(self, value: float, step: Any) -> bool:
        src_name = self.spec.best_source
        assert src_name is not None and self.spec.best is not None
        src = self.local_dir / src_name
        if not src.is_dir() or not any(src.iterdir()):
            return False
        dst_root = self._best_local()
        tmp = dst_root.with_name("best.tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        try:
            _link_copy_tree(src, tmp / src_name, self.spec.best.link_min_bytes)
            prog = self.progress(self.local_dir)
            (tmp / BEST_META).write_text(json.dumps(
                {"value": value, "step": step, "progress": prog, "time": _now(), "node": self.node,
                 "key": self.spec.best.key, "smooth": self.spec.best.smooth}) + "\n", encoding="utf-8")
            if dst_root.exists():
                shutil.rmtree(dst_root)
            os.replace(tmp, dst_root)
        except OSError as e:
            self.log(f"best capture failed: {e!r}")
            return False
        self.best_dirty = True
        self.log(f"new best {self.spec.best.key}={value:.6g} at step {step}")
        self.event("best", value=value, step=step, progress=prog)
        return True

    def archive_best(self, reason: str) -> None:
        if self.spec.best is None or not self.best_dirty or not self._best_local().is_dir():
            return
        tmp = self.meta_dir / "best.tmp"
        try:
            self._copy_stable([(self._best_local(), "")], tmp, self._snapshot_dir("best"))
            self._swap_in(tmp, "best")
            self.best_dirty = False
            self.event("best_archived", reason=reason, value=self.best_value)
        except Exception as e:  # noqa: BLE001 - archiving is best effort, the run goes on
            self.log(f"archiving best failed: {e!r}")

    # ------------------------------------------------------------------ child process
    def _child_script(self) -> str:
        s = self.spec
        lines = ["set -e"]
        for env_file in s.env_files:
            p = env_file.replace('"', '\\"')
            if p.startswith("~/"):
                p = "$HOME/" + p[2:]
            lines.append(f'if [ -f "{p}" ]; then set -a; . "{p}"; set +a; fi')
        for key, value in s.env:
            v = value.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`")
            lines.append(f'export {key}="{v}"')
        lines.append("set +e")
        workdir = s.workdir.replace('"', '\\"')
        if workdir.startswith("~/"):
            workdir = "$HOME/" + workdir[2:]
        lines.append(f'cd "{workdir}" || exit 2')
        cmd = s.command + (" " + s.append_args if s.append_args else "")
        lines.append(cmd)
        return "\n".join(lines) + "\n"

    def _child_env(self, attempt: int) -> dict[str, str]:
        s = self.spec
        env = dict(os.environ)
        env.update({
            "SQ_RUN_NAME": s.name,
            "SQ_GROUP": s.group,
            "SQ_RUN_DIR": str(self.run_dir),
            "SQ_LOCAL_DIR": str(self.local_dir),
            "SQ_RUN_ID": s.run_id,
            "SQ_ATTEMPT": str(attempt),
            "OMP_NUM_THREADS": env.get("OMP_NUM_THREADS", str(s.cpus)),
        })
        return env

    def _signal_child(self, sig: int) -> None:
        if self.child is not None and self.child.poll() is None:
            try:
                os.killpg(self.child.pid, sig)
            except ProcessLookupError:
                pass

    def _on_signal(self, signum, _frame) -> None:
        if self.child_exited:
            return  # e.g. the SIGTERM Slurm sends after our own requeue; the outcome is already decided
        if self.stop_reason is None:
            self.stop_reason = "time_limit" if signum == signal.SIGUSR1 else "signal"
            self.log(f"received signal {signum}: stopping the command ({self.stop_reason})")
        self._signal_child(signal.SIGTERM)

    # ------------------------------------------------------------------ stall watchdog
    def stalled_for(self, since: float) -> float | None:
        """Seconds the stall file has gone unmodified (counted from `since` at the latest), if over the limit."""
        s = self.spec
        if not s.stall_seconds or not s.stall_file:
            return None
        ref = since
        try:
            ref = max(ref, (self.run_dir / s.stall_file).stat().st_mtime)
        except OSError:
            pass
        idle = _now() - ref
        return idle if idle > s.stall_seconds else None

    # ------------------------------------------------------------------ requeue
    def _slurm_job_ref(self) -> str | None:
        arr, task = os.environ.get("SLURM_ARRAY_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
        if arr and task:
            return f"{arr}_{task}"
        return os.environ.get("SLURM_JOB_ID")

    def requeue(self, why: str) -> bool:
        ref = self._slurm_job_ref()
        if not self.in_slurm or not ref:
            return False
        p = subprocess.run(["scontrol", "requeue", ref], capture_output=True, text=True, check=False)
        ok = p.returncode == 0
        self.log(f"requeue {ref} ({why}): {'ok' if ok else p.stderr.strip()}")
        self.event("requeue", why=why, ok=ok)
        return ok

    # ------------------------------------------------------------------ main
    def run(self) -> int:
        s = self.spec
        state = self.load_state()
        attempt = int(state.get("attempts", 0)) + 1
        # Failures count only across Slurm restarts of one job; a new submission starts with a clean slate.
        restarted = int(os.environ.get("SLURM_RESTART_COUNT") or 0) > 0
        failures = int(state.get("failures", 0)) if restarted else 0
        for stale in ("finished", "exit_code", "last_stop"):
            state.pop(stale, None)
        state.update(attempts=attempt, failures=failures, status="running", node=self.node, started=_now(),
                     job_id=os.environ.get("SLURM_JOB_ID"))
        self._write_state(state)
        self.setup_layout()
        source = self.stage_in()
        self.best_warm_start()
        self.log(f"attempt {attempt} on {self.node}: {s.name} (resume: {source})")
        self.event("start", attempt=attempt, source=source)

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(sig, self._on_signal)

        self.child = subprocess.Popen(["bash", "-c", self._child_script()], env=self._child_env(attempt),
                                      start_new_session=True)
        started_at = last_snap = last_poll = _now()
        term_sent_at: float | None = None
        while True:
            try:
                rc = self.child.wait(timeout=2)
                self.child_exited = True
                break
            except subprocess.TimeoutExpired:
                pass
            now = _now()
            if self.stop_reason is not None:
                term_sent_at = term_sent_at or now
                if now - term_sent_at > s.term_grace_seconds:
                    self._signal_child(signal.SIGKILL)
                continue
            idle = self.stalled_for(started_at)
            if idle is not None:
                self.stop_reason = "stall"
                self.log(f"stall: {s.stall_file} unchanged for {idle:.0f}s (limit {s.stall_seconds}s); stopping")
                self.event("stall", file=s.stall_file, idle_seconds=round(idle))
                self._signal_child(signal.SIGTERM)
                continue
            if s.best is not None and now - last_poll >= s.poll_seconds:
                last_poll = now
                try:
                    self.best_poll()
                except Exception as e:  # noqa: BLE001 - a bad metric line must not stop supervision
                    self.log(f"best poll error: {e!r}")
            if s.snapshot_every > 0 and now - last_snap >= s.snapshot_every:
                last_snap = now
                self.snapshot("periodic")
                self.archive_best("periodic")

        if s.best is not None:
            try:
                self.best_poll()
            except Exception as e:  # noqa: BLE001 - a bad metric line must not stop supervision
                self.log(f"best poll error: {e!r}")
        self.snapshot("exit")
        self.archive_best("exit")

        if rc == 0 and self.stop_reason is None:
            self.save_state(status="done", finished=_now(), exit_code=0)
            self.event("done", attempt=attempt)
            self.log("done")
            if s.cleanup_local and self._snapshot_dir("last") is not None:
                shutil.rmtree(self.local_dir, ignore_errors=True)
            return 0

        if self.stop_reason == "time_limit":
            self.save_state(status="requeued", exit_code=rc, last_stop="time_limit")
            if self.requeue("time limit"):
                return 0
            return rc or 1
        if self.stop_reason == "signal":
            self.save_state(status="stopped", exit_code=rc, finished=_now())
            self.event("stopped", attempt=attempt, exit_code=rc)
            return rc or 143

        failures += 1
        self.event("fail", attempt=attempt, exit_code=rc, failures=failures,
                   **({"reason": "stall"} if self.stop_reason == "stall" else {}))
        if failures <= s.max_retries:
            self.save_state(status="requeued", exit_code=rc, failures=failures)
            if self.requeue(f"exit code {rc}, failure {failures}/{s.max_retries}"):
                return rc
        self.save_state(status="failed", exit_code=rc, failures=failures, finished=_now())
        self.log(f"failed with exit code {rc} after {failures} failure(s)")
        return rc


def _manifest(root: Path) -> dict[str, tuple[int, int]]:
    """Relative path -> (size, mtime_ns) for every file and symlink under root."""
    out: dict[str, tuple[int, int]] = {}
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            full = os.path.join(dirpath, name)
            st = os.lstat(full)
            out[os.path.relpath(full, root)] = (st.st_size, st.st_mtime_ns)
    return out


def _copy_tree(src: Path, dst: Path, link_dest: Path | None, link_min_bytes: int) -> None:
    """Copy a tree (metadata preserved). Files of at least link_min_bytes that match link_dest's copy in size and
    mtime_ns are hard-linked from link_dest; small files are always copied."""
    for dirpath, dirs, files in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        out = dst if rel == "." else dst / rel
        out.mkdir(parents=True, exist_ok=True)
        for name in files:
            s = os.path.join(dirpath, name)
            d = out / name
            st = os.lstat(s)
            if os.path.islink(s):
                os.symlink(os.readlink(s), d)
                continue
            if link_dest is not None and link_min_bytes >= 0 and st.st_size >= link_min_bytes:
                cand = link_dest / (name if rel == "." else os.path.join(rel, name))
                try:
                    cst = os.lstat(cand)
                    if cst.st_size == st.st_size and cst.st_mtime_ns == st.st_mtime_ns:
                        os.link(cand, d)
                        continue
                except OSError:
                    pass
            shutil.copy2(s, d)


def _link_copy_tree(src: Path, dst: Path, link_min_bytes: int) -> None:
    """Copy a tree, hard-linking large files (cheap, same filesystem) and copying small ones.

    Small files are copied because frameworks often rewrite small pointer files (e.g. 'latest') in place, which
    would change a hard-linked copy too. Large checkpoint files are assumed to be written once.
    """
    for root, dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        out = dst if rel == "." else dst / rel
        out.mkdir(parents=True, exist_ok=True)
        for name in files:
            s, d = os.path.join(root, name), out / name
            if os.path.islink(s):
                os.symlink(os.readlink(s), d)
                continue
            if link_min_bytes >= 0 and os.path.getsize(s) >= link_min_bytes:
                try:
                    os.link(s, d)
                    continue
                except OSError:
                    pass
            shutil.copy2(s, d)


def main_exec(spec_path: str) -> int:
    raw = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    spec = RunSpec.from_dict(raw)
    return Supervisor(spec).run()
