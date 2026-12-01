"""In-job supervisor (`sq exec SPEC`): layout, resume, mirroring, snapshots, best-state tracking and requeue.

Runs inside the Slurm batch job (or by hand on any machine for testing). Steps:

1. Layout. ``layout = "local"``: the command works in the local dir, or in the run dir when the local disk is
   missing or has less than ``local_min_free_gb`` free. ``layout = "split"``: the command works in the run dir and
   each ``local_subdirs`` entry there is a symlink to the local dir.
2. Resume: compare the progress of the local state with the progress recorded in ``<run dir>/last``; if the
   snapshot is newer (e.g. the job moved to another node), copy it to the local dir first.
3. Run the command (own process group) while tracking the ``best`` metric and copying the state to
   ``<run dir>/last`` every ``snapshot_every`` seconds. With the local layout the whole local dir is also mirrored
   to the run dir every ``mirror_every`` seconds; mirrors and snapshots run in a background thread, so a shared
   filesystem that stops responding never blocks supervision or the command.
4. On exit (success, failure, scancel, time limit): final mirror, snapshot and best copy. A failed attempt is
   requeued up to ``max_retries`` times (the count starts again after a long attempt that made progress); a
   time-limit stop is always requeued (it continues from the snapshot).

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
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .jobs import RESERVED_NAMES, SPEC_DIRNAME, RunSpec
from .usage import USAGE_FILE, UsageTracker, job_cgroup

SNAP_META = ".sq-snapshot.json"
BEST_META = ".sq-best.json"
MIRROR_MANIFEST = "mirror.json"


def _skipped(name: str) -> bool:
    """Top-level names in a run dir that are not the run's own state: supervisor dirs, metadata, temp files and the
    Slurm output files (slurmstepd appends to those in the run dir directly)."""
    return (name in RESERVED_NAMES or name == SPEC_DIRNAME or name.startswith(".sq-")
            or (name.startswith("slurm-") and name.endswith(".out")))


def _now() -> float:
    return time.time()


class Supervisor:
    def __init__(self, spec: RunSpec, in_slurm: bool | None = None, log=None):
        self.spec = spec
        self.run_dir = spec.run_dir
        self.local_dir = spec.local_dir
        self.meta_dir = self.run_dir / SPEC_DIRNAME
        # work_dir: where the command runs ($SQ_RUN_DIR); state_root: where its state lives (decided in setup_layout)
        self.work_dir = self.run_dir if spec.layout == "split" else self.local_dir
        self.state_root = self.local_dir
        self.in_slurm = bool(os.environ.get("SLURM_JOB_ID")) if in_slurm is None else in_slurm
        self.node = socket.gethostname().split(".")[0]
        self._log_stream = log or sys.stderr
        self.child: subprocess.Popen | None = None
        self.stop_reason: str | None = None  # "signal" | "time_limit" | "stall"
        self.child_exited = False
        self.best_value: float | None = None
        self.best_dirty = False
        self._best_gen = 0  # bumped on every capture, so a slow archive cannot clear a newer capture's flag
        self._sync: threading.Thread | None = None
        self.usage: UsageTracker | None = None
        self._stall_scanned = 0.0
        self._stall_newest: float | None = None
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
    @property
    def mirrored(self) -> bool:
        """Local layout running on the local disk (so the run dir is a mirror of it)."""
        return self.spec.layout == "local" and self.work_dir != self.run_dir

    def _state_subs(self) -> list[str]:
        """The parts of state_root that make up the run's state ("" = all of it, minus supervisor files)."""
        return list(self.spec.local_subdirs) if self.spec.layout == "split" else [""]

    def _local_problem(self) -> str | None:
        try:
            self.local_dir.mkdir(parents=True, exist_ok=True)
            probe = self.local_dir / ".sq-probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            free_gb = shutil.disk_usage(self.local_dir).free / 2**30
        except OSError as e:
            return f"local dir unusable: {e}"
        if free_gb < self.spec.local_min_free_gb:
            return f"local disk has {free_gb:.1f} GB free (minimum {self.spec.local_min_free_gb:g})"
        return None

    def setup_layout(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.spec.layout == "local":
            problem = self._local_problem()
            self.work_dir = self.state_root = self.run_dir if problem else self.local_dir
            if problem:
                self.log(f"{problem}: working in the run dir instead")
                self.event("local_unavailable", reason=problem)
            (self.work_dir / SPEC_DIRNAME).mkdir(parents=True, exist_ok=True)
            return
        self.local_dir.mkdir(parents=True, exist_ok=True)
        for sub in self.spec.local_subdirs:
            target = self.local_dir / sub
            target.mkdir(parents=True, exist_ok=True)
            link = self.run_dir / sub
            link.parent.mkdir(parents=True, exist_ok=True)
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
        for sub in self._state_subs():
            d = state_dir / sub if sub else state_dir
            try:
                if any(sub or not _skipped(e.name) for e in d.iterdir()):
                    return True
            except OSError:
                continue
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
        for sub in self._state_subs():
            for full in _walk_files(state_dir / sub if sub else state_dir, skip_top=not sub):
                try:
                    m = os.lstat(full).st_mtime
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
                     link_from_prev: bool = True, skip_meta: bool = True) -> None:
        """Copy each (src, sub) into a fresh tmp/sub, repeating until the source did not change during a pass,
        so the copy is a consistent view of state that is being rewritten. Large files identical (size and
        mtime in ns) to the previous copy are hard-linked from it instead of copied. A whole-dir source (sub "")
        leaves out the supervisor's own top-level files unless skip_meta is False."""
        link_min = self.spec.best.link_min_bytes if self.spec.best is not None else 1 << 20
        missing: FileNotFoundError | None = None
        for _attempt in range(4):
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir(parents=True)
            try:
                before = {sub: _manifest(src, skip_top=skip_meta and not sub) for src, sub in subs}
                for src, sub in subs:
                    ld = (prev / sub if sub else prev) if (prev is not None and link_from_prev) else None
                    _copy_tree(src, tmp / sub if sub else tmp, ld, link_min, skip_top=skip_meta and not sub)
                after = {sub: _manifest(src, skip_top=skip_meta and not sub) for src, sub in subs}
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
        """Copy the state to <run dir>/last (consistent copy, unchanged large files hard-linked)."""
        if (self.spec.layout == "split" and not self.spec.local_subdirs) or not self._has_files(self.state_root):
            return False
        t0 = _now()
        tmp = self.meta_dir / "last.tmp"
        prev = self._snapshot_dir("last")
        try:
            if self.mirrored:
                # Mirror first, then link unchanged files from the mirror: it replaces files by rename, never in
                # place, so a linked file in `last` keeps its content.
                self.mirror()
                prev = self.run_dir
            self._copy_stable([(self.state_root / s if s else self.state_root, s) for s in self._state_subs()],
                              tmp, prev)
            prog = self.progress(self.state_root)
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

    def _load_mirror_manifest(self) -> dict[str, list[int]]:
        try:
            return json.loads((self.meta_dir / MIRROR_MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def mirror(self) -> bool:
        """Bring the run dir up to date with the local dir: copy new and changed files (each replaced by rename) and
        delete the files this run mirrored earlier and has since deleted. Not a consistent copy (that is `last`)."""
        if not self.mirrored:
            return False
        t0 = _now()
        prev = self._load_mirror_manifest()
        done: dict[str, list[int]] = {}
        copied = 0
        for full in _walk_files(self.work_dir, skip_top=True):
            rel = os.path.relpath(full, self.work_dir)
            try:
                st = os.lstat(full)
                dst = self.run_dir / rel
                try:
                    dst_st = os.lstat(dst)
                except FileNotFoundError:
                    dst_st = None
                if dst_st is not None and (dst_st.st_size, dst_st.st_mtime_ns) == (st.st_size, st.st_mtime_ns):
                    done[rel] = [st.st_size, st.st_mtime_ns]
                    continue
                if dst_st is not None and rel not in prev and dst_st.st_mtime_ns > st.st_mtime_ns:
                    continue  # a newer file this run never mirrored: written in the run dir by someone else
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(f".sq-tmp-{dst.name}")
                if os.path.islink(full):
                    if os.path.lexists(tmp):
                        tmp.unlink()
                    os.symlink(os.readlink(full), tmp)
                else:
                    shutil.copy2(full, tmp)
                os.replace(tmp, dst)
                done[rel] = [st.st_size, st.st_mtime_ns]
                copied += 1
            except FileNotFoundError:
                continue  # deleted while we looked: the next mirror settles it
        deleted = 0
        for rel in prev.keys() - done.keys():
            if os.path.lexists(self.work_dir / rel):
                done[rel] = prev[rel]  # still there, just not copied this time
                continue
            try:
                (self.run_dir / rel).unlink()
                deleted += 1
            except FileNotFoundError:
                pass
            parent = (self.run_dir / rel).parent
            while parent != self.run_dir:
                try:
                    parent.rmdir()  # only succeeds once empty
                except OSError:
                    break
                parent = parent.parent
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        tmp_manifest = self.meta_dir / f"{MIRROR_MANIFEST}.tmp"
        tmp_manifest.write_text(json.dumps(done) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, self.meta_dir / MIRROR_MANIFEST)
        self._publish_usage()
        if copied or deleted:
            self.log(f"mirror: {copied} copied, {deleted} deleted in {_now() - t0:.0f}s")
        return True

    def _seed_inputs(self) -> None:
        """Fresh local start: copy files placed in the run dir before the run started (inputs such as configs; not
        files an earlier attempt mirrored there) into the local dir."""
        mirrored = self._load_mirror_manifest()
        for full in _walk_files(self.run_dir, skip_top=True):
            rel = os.path.relpath(full, self.run_dir)
            if rel in mirrored:
                continue
            dest = self.work_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if os.path.islink(full):
                os.symlink(os.readlink(full), dest)
            else:
                shutil.copy2(full, dest)

    def _stage_in_whole(self) -> str:
        """stage_in for the local layout: the state is the whole work dir."""
        snap = self._snapshot_dir("last")
        snap_prog = self._read_meta(snap, SNAP_META).get("progress")
        local_prog = self.progress(self.work_dir)
        if snap is not None and snap_prog is not None and (local_prog is None or snap_prog > local_prog):
            tmp = self.work_dir / SPEC_DIRNAME / "stage.tmp"
            self._copy_stable([(snap, "")], tmp, None, link_from_prev=False)
            for entry in list(self.work_dir.iterdir()):
                # On the local disk the snapshot replaces everything; in the run dir (fallback) only what it holds.
                if not _skipped(entry.name) and (self.mirrored or (tmp / entry.name).exists()):
                    _remove(entry)
            for entry in tmp.iterdir():
                os.replace(entry, self.work_dir / entry.name)
            shutil.rmtree(tmp, ignore_errors=True)
            self.log(f"resuming from {snap} (progress {snap_prog}; local {local_prog})")
            src_kind = "snapshot"
        elif local_prog is not None:
            self.log(f"resuming from {'local' if self.mirrored else 'run dir'} state (progress {local_prog}; "
                     f"snapshot {snap_prog})")
            src_kind = "local"
        else:
            if self.mirrored:
                self._seed_inputs()
            src_kind = "fresh"
        self.event("resume", source=src_kind, local_progress=local_prog, snapshot_progress=snap_prog,
                   work_dir=str(self.work_dir))
        return src_kind

    def stage_in(self) -> str:
        """Resume source: 'local', 'snapshot' (copied in) or 'fresh'."""
        if self.spec.layout == "local":
            return self._stage_in_whole()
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
                dest.parent.mkdir(parents=True, exist_ok=True)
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
        return self.state_root / SPEC_DIRNAME / "best"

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
        path = self.work_dir / best.file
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
        src = self.state_root / src_name
        if not src.is_dir() or not any(src.iterdir()):
            return False
        dst_root = self._best_local()
        tmp = dst_root.with_name("best.tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        try:
            _link_copy_tree(src, tmp / src_name, self.spec.best.link_min_bytes)
            prog = self.progress(self.state_root)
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
        self._best_gen += 1
        self.log(f"new best {self.spec.best.key}={value:.6g} at step {step}")
        self.event("best", value=value, step=step, progress=prog)
        return True

    def archive_best(self, reason: str) -> None:
        if self.spec.best is None or not self.best_dirty or not self._best_local().is_dir():
            return
        tmp = self.meta_dir / "best.tmp"
        gen = self._best_gen
        try:
            self._copy_stable([(self._best_local(), "")], tmp, self._snapshot_dir("best"), skip_meta=False)
            self._swap_in(tmp, "best")
            if self._best_gen == gen:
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
            "SQ_RUN_DIR": str(self.work_dir),  # where the command works (the local dir with the local layout)
            "SQ_SHARED_DIR": str(self.run_dir),  # the run dir on the shared filesystem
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
    STALL_SCAN_SECONDS = 300  # how often the whole run is scanned when there is no stall_file

    def _newest_write(self) -> float | None:
        """Newest modification time of any file of the run (where the command works, plus split-layout subdirs)."""
        roots = [(self.work_dir, True)]
        if self.spec.layout == "split":
            roots += [(self.local_dir / sub, False) for sub in self.spec.local_subdirs]
        newest = None
        for root, skip in roots:
            for full in _walk_files(root, skip_top=skip):
                try:
                    m = os.lstat(full).st_mtime
                except OSError:
                    continue
                newest = m if newest is None or m > newest else newest
        return newest

    def stalled_for(self, since: float) -> float | None:
        """Seconds without writes (counted from `since` at the latest), if over the limit."""
        s = self.spec
        if not s.stall_seconds:
            return None
        ref = since
        if s.stall_file:
            try:
                ref = max(ref, (self.work_dir / s.stall_file).stat().st_mtime)
            except OSError:
                pass
        else:
            now = _now()
            if now - self._stall_scanned >= min(self.STALL_SCAN_SECONDS, s.stall_seconds / 4):
                self._stall_scanned = now
                self._stall_newest = self._newest_write() or self._stall_newest
            if self._stall_newest is not None:
                ref = max(ref, self._stall_newest)
        idle = _now() - ref
        return idle if idle > s.stall_seconds else None

    # ------------------------------------------------------------------ resource usage
    def _usage_local(self) -> Path:
        return self.state_root / SPEC_DIRNAME / USAGE_FILE

    def start_usage(self) -> None:
        """Sample the job's own cgroup (only inside a Slurm job on cgroup v2)."""
        if not self.spec.usage_every or not self.in_slurm:
            return
        cg = job_cgroup()
        if cg is None or not (cg / "memory.stat").exists():
            return
        previous = self._read_meta(self.meta_dir, USAGE_FILE) or self._read_meta(self._usage_local().parent,
                                                                                 USAGE_FILE)
        self.usage = UsageTracker(cg, self.spec.cpus, previous, job_id=os.environ.get("SLURM_JOB_ID"),
                                  node=self.node)

    def sample_usage(self) -> None:
        if self.usage is None:
            return
        try:
            if self.usage.sample():
                self.usage.write(self._usage_local())
        except Exception as e:  # noqa: BLE001 - measuring must never stop the run
            self.log(f"usage sample failed: {e!r}")

    def _publish_usage(self) -> None:
        src = self._usage_local()
        dst = self.meta_dir / USAGE_FILE
        if src == dst or not src.is_file():
            return
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)

    # ------------------------------------------------------------------ background copies
    def _background(self, what: str, fn) -> bool:
        """Run fn in the background unless a previous copy is still going (e.g. the shared filesystem hangs)."""
        if self._sync is not None and self._sync.is_alive():
            return False

        def go() -> None:
            try:
                fn()
            except Exception as e:  # noqa: BLE001 - a failed copy must never stop the run
                self.log(f"{what} failed: {e!r}")

        self._sync = threading.Thread(target=go, name=f"sq-{what}", daemon=True)
        self._sync.start()
        return True

    def _periodic_snapshot(self) -> None:
        self.snapshot("periodic")
        self.archive_best("periodic")

    def _wait_sync(self) -> None:
        if self._sync is not None:
            self._sync.join()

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
        fail_progress = state.get("fail_progress")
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
        self.start_usage()
        started_at = last_snap = last_poll = last_mirror = last_usage = last_publish = _now()
        self.sample_usage()
        term_sent_at: float | None = None
        stall_idle = 0.0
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
            if self.usage is not None and now - last_usage >= s.usage_every:
                last_usage = now
                self.sample_usage()
                if not self.mirrored and now - last_publish >= 600:  # (the mirror publishes it otherwise)
                    last_publish = now
                    try:
                        self._publish_usage()
                    except OSError as e:
                        self.log(f"usage publish failed: {e!r}")
            idle = self.stalled_for(started_at)
            if idle is not None:
                self.stop_reason = "stall"
                stall_idle = idle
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
            if s.layout == "split":
                if s.snapshot_every > 0 and now - last_snap >= s.snapshot_every:
                    last_snap = now
                    self._periodic_snapshot()
            elif s.snapshot_every > 0 and now - last_snap >= s.snapshot_every:
                if self._background("snapshot", self._periodic_snapshot):
                    last_snap = last_mirror = now  # a snapshot mirrors first
            elif (self.mirrored and s.mirror_every > 0 and now - last_mirror >= s.mirror_every
                  and self._background("mirror", self.mirror)):
                last_mirror = now

        ran_for = _now() - started_at
        self.sample_usage()
        self._wait_sync()
        try:
            self._publish_usage()
        except OSError as e:
            self.log(f"usage publish failed: {e!r}")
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
            if s.cleanup_local and self._snapshot_dir("last") is not None and self.state_root == self.local_dir:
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

        prog = self.progress(self.state_root)
        productive = ran_for - stall_idle  # a stalled attempt did no work while the stall file sat still
        if (failures and s.retry_reset_seconds and productive >= s.retry_reset_seconds and prog is not None
                and (fail_progress is None or prog > fail_progress)):
            self.log(f"{productive / 3600:.1f}h of work and progress since the last failure: failure count reset")
            self.event("failures_reset", previous=failures, progress=prog)
            failures = 0
        failures += 1
        self.event("fail", attempt=attempt, exit_code=rc, failures=failures,
                   **({"reason": "stall"} if self.stop_reason == "stall" else {}))
        if failures <= s.max_retries:
            self.save_state(status="requeued", exit_code=rc, failures=failures, fail_progress=prog)
            if self.requeue(f"exit code {rc}, failure {failures}/{s.max_retries}"):
                return rc
        self.save_state(status="failed", exit_code=rc, failures=failures, fail_progress=prog, finished=_now())
        self.log(f"failed with exit code {rc} after {failures} failure(s)")
        return rc


def _walk_files(root: Path, skip_top: bool = False):
    """Paths of every file and symlink under root (not following directory symlinks); with skip_top, top-level
    supervisor names (see _skipped) are left out."""
    for dirpath, dirs, files in os.walk(root):
        if skip_top and dirpath == str(root):
            dirs[:] = [d for d in dirs if not _skipped(d)]
            files = [f for f in files if not _skipped(f)]
        for name in files:
            yield os.path.join(dirpath, name)
        for name in dirs:
            full = os.path.join(dirpath, name)
            if os.path.islink(full):
                yield full  # os.walk lists directory symlinks as dirs without entering them


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _manifest(root: Path, skip_top: bool = False) -> dict[str, tuple[int, int]]:
    """Relative path -> (size, mtime_ns) for every file and symlink under root."""
    out: dict[str, tuple[int, int]] = {}
    for full in _walk_files(root, skip_top):
        st = os.lstat(full)
        out[os.path.relpath(full, root)] = (st.st_size, st.st_mtime_ns)
    return out


def _copy_tree(src: Path, dst: Path, link_dest: Path | None, link_min_bytes: int, skip_top: bool = False) -> None:
    """Copy a tree (metadata preserved). Files of at least link_min_bytes that match link_dest's copy in size and
    mtime_ns are hard-linked from link_dest; small files are always copied."""
    for dirpath, dirs, files in os.walk(src):
        rel = os.path.relpath(dirpath, src)
        if skip_top and rel == ".":
            dirs[:] = [d for d in dirs if not _skipped(d)]
            files = [f for f in files if not _skipped(f)]
        out = dst if rel == "." else dst / rel
        out.mkdir(parents=True, exist_ok=True)
        for name in [d for d in dirs if os.path.islink(os.path.join(dirpath, d))]:
            os.symlink(os.readlink(os.path.join(dirpath, name)), out / name)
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
    return Supervisor(RunSpec.load(spec_path)).run()
