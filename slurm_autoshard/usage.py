"""Measured resource use of a run, sampled from inside its Slurm job (cgroup v2) and from nvidia-smi.

The supervisor (`sq exec`) runs inside the job, so it reads the job's own cgroup: no ssh, no node-specific paths,
and the numbers survive the job (they are kept in ``<run dir>/.sq/usage.json``). Memory is split the way the kernel
charges it:

* ``used``: anon + shmem, memory the job cannot give back (heap, buffers, shared memory). This is what a memory
  request must cover.
* ``cache``: page cache charged to the job. The kernel reclaims it under pressure, so it is not a need, although
  ``memory.peak`` (the high-water mark the limit is checked against) includes it.

CPU use is the job's CPU time per wall-clock second (cores busy), sampled every interval; GPU memory is the sum of
``nvidia-smi`` per-process usage for the job's processes (works under MPS too). `sq usage` reads the files and
compares them with the requests.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Any

CGROUP_ROOT = Path("/sys/fs/cgroup")
USAGE_FILE = "usage.json"


def job_cgroup(pid: int | str = "self", root: Path = CGROUP_ROOT) -> Path | None:
    """The cgroup v2 directory of the Slurm job containing `pid` (the ``job_<id>`` level), if any."""
    try:
        text = Path(f"/proc/{pid}/cgroup").read_text(encoding="utf-8")
    except OSError:
        return None
    return job_cgroup_from(text, root)


def job_cgroup_from(text: str, root: Path = CGROUP_ROOT) -> Path | None:
    """job_cgroup for the contents of a /proc/<pid>/cgroup file."""
    for line in text.splitlines():
        if not line.startswith("0::"):
            continue
        parts = [p for p in line[3:].strip().split("/") if p]
        for i, part in enumerate(parts):
            if part.startswith("job_"):
                return root.joinpath(*parts[: i + 1])
    return None


def _keyed(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(" ")
        with contextlib.suppress(ValueError):
            out[key] = int(value)
    return out


def _single(path: Path) -> int | None:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return None if raw == "max" else int(raw)


def read_cgroup(cg: Path) -> dict[str, Any] | None:
    """One reading of a job cgroup: used/cache/peak/limit bytes, oom kills, CPU microseconds and process ids."""
    try:
        mem = _keyed(cg / "memory.stat")
        cpu = _keyed(cg / "cpu.stat")
        events = _keyed(cg / "memory.events")
    except OSError:
        return None
    pids: set[int] = set()
    for procs in cg.rglob("cgroup.procs"):
        with contextlib.suppress(OSError, ValueError):
            pids.update(int(x) for x in procs.read_text(encoding="utf-8").split())
    return {
        "used": mem.get("anon", 0) + mem.get("shmem", 0),
        "cache": mem.get("file", 0),
        "peak": _single(cg / "memory.peak"),
        "limit": _single(cg / "memory.max"),
        "oom_kills": events.get("oom_kill", 0),
        "cpu_usec": cpu.get("usage_usec", 0),
        "pids": pids,
    }


def gpu_memory_mb(pids: set[int], timeout: float = 10.0) -> float | None:
    """Total GPU memory (MiB) used by `pids` according to nvidia-smi, or None when it is unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=timeout, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    total = 0.0
    for line in out.splitlines():
        pid, _, mem = line.partition(",")
        with contextlib.suppress(ValueError):
            if int(pid) in pids:
                total += float(mem)
    return total


def _p90(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, math.floor(0.9 * len(s)))]


class UsageTracker:
    """Samples one job's cgroup; keeps this attempt's maxima plus the maxima over all earlier attempts."""

    def __init__(self, cgroup: Path, cpus: int, previous: dict[str, Any] | None = None, gpu: bool = True,
                 job_id: str | None = None, node: str | None = None):
        self.cg = cgroup
        self.cpus = cpus
        self.gpu = gpu
        self.job_id, self.node = job_id, node
        self.started = time.time()
        self.samples = 0
        self.used_max = 0
        self.gpu_max: float | None = None
        self.rates: deque[float] = deque(maxlen=2880)
        self.last: dict[str, Any] | None = None
        self._last_t: float | None = None
        self._first: tuple[float, int] | None = None
        prev_all = (previous or {}).get("all", {})
        self.prev_all = {k: prev_all.get(k) for k in ("used_max_bytes", "cpu_cores_p90", "gpu_mem_mb_max")}
        self.prev_all["oom_kills"] = int(prev_all.get("oom_kills") or 0)
        self.prev_all["hours"] = float(prev_all.get("hours") or 0.0)

    def sample(self) -> bool:
        r = read_cgroup(self.cg)
        if r is None:
            return False
        now = time.time()
        if self._first is None:
            self._first = (now, r["cpu_usec"])
        elif self._last_t is not None and self.last is not None and now > self._last_t:
            self.rates.append((r["cpu_usec"] - self.last["cpu_usec"]) / 1e6 / (now - self._last_t))
        self.used_max = max(self.used_max, r["used"])
        if self.gpu:
            g = gpu_memory_mb(r["pids"])
            if g is not None:
                self.gpu_max = g if self.gpu_max is None else max(self.gpu_max, g)
        self.last, self._last_t = r, now
        self.samples += 1
        return True

    def summary(self) -> dict[str, Any]:
        r = self.last or {}
        mean = None
        if self._first is not None and self._last_t is not None and self._last_t > self._first[0]:
            mean = (r["cpu_usec"] - self._first[1]) / 1e6 / (self._last_t - self._first[0])
        p90 = _p90(list(self.rates))
        hours = (time.time() - self.started) / 3600

        def mx(a: float | None, b: float | None) -> float | None:
            return b if a is None else a if b is None else max(a, b)

        return {
            "job_id": self.job_id,
            "node": self.node,
            "updated": time.time(),
            "attempt_started": self.started,
            "samples": self.samples,
            "cpus": self.cpus,
            "mem_limit_bytes": r.get("limit"),
            "used_bytes": r.get("used"),
            "used_max_bytes": self.used_max,
            "cache_bytes": r.get("cache"),
            "peak_bytes": r.get("peak"),
            "oom_kills": r.get("oom_kills", 0),
            "cpu_cores_mean": None if mean is None else round(mean, 3),
            "cpu_cores_p90": None if p90 is None else round(p90, 3),
            "gpu_mem_mb_max": self.gpu_max,
            "all": {  # over every attempt of this run (memory regrows after a resume, so the max matters)
                "used_max_bytes": mx(self.prev_all["used_max_bytes"], self.used_max),
                "cpu_cores_p90": mx(self.prev_all["cpu_cores_p90"], None if p90 is None else round(p90, 3)),
                "gpu_mem_mb_max": mx(self.prev_all["gpu_mem_mb_max"], self.gpu_max),
                "oom_kills": self.prev_all["oom_kills"] + int(r.get("oom_kills", 0)),
                "hours": round(self.prev_all["hours"] + hours, 3),
            },
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.summary(), indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)


# -------------------------------------------------------------------- reporting (`sq usage`)
def parse_mem_gb(mem: str | float | None) -> float | None:
    """Slurm-style memory ("16G", "1500M", "1T", plain number = MB) in GB."""
    if mem is None:
        return None
    s = str(mem).strip().upper()
    scale = {"K": 1 / 1024**2, "M": 1 / 1024, "G": 1.0, "T": 1024.0}
    try:
        if s and s[-1] in scale:
            return float(s[:-1]) * scale[s[-1]]
        return float(s) / 1024
    except ValueError:
        return None


def find_usage_files(paths: list[Path]) -> list[Path]:
    """usage.json files of the given run dirs, or of the runs one or two levels below the given dirs."""
    found: list[Path] = []
    for p in paths:
        direct = p / ".sq" / USAGE_FILE
        if direct.is_file():
            found.append(direct)
            continue
        found += sorted(p.glob(f"*/.sq/{USAGE_FILE}")) + sorted(p.glob(f"*/*/.sq/{USAGE_FILE}"))
    return found


def usage_rows(files: list[Path], headroom: float = 1.3, over_frac: float = 0.7, tight_frac: float = 0.9,
               min_hours: float = 2.0) -> list[dict[str, Any]]:
    """One row per run: requests (from spec.json), measured use, a suggested memory request and a verdict.

    The suggestion is the largest ``used`` seen over all attempts times `headroom`, rounded up to whole GB. TIGHT:
    an OOM kill happened or use came within `tight_frac` of the request. OVER: after `min_hours` of sampling, use
    stayed under `over_frac` of the request. Runs whose memory still grows (e.g. a replay buffer filling) should be
    judged once they have reached steady state."""
    rows = []
    for f in files:
        meta = f.parent
        try:
            u = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        spec, state = {}, {}
        with contextlib.suppress(OSError, ValueError):
            spec = json.loads((meta / "spec.json").read_text(encoding="utf-8"))
        with contextlib.suppress(OSError, ValueError):
            state = json.loads((meta / "state.json").read_text(encoding="utf-8"))
        a = u.get("all", {})
        req_gb = parse_mem_gb(spec.get("mem"))
        used_gb = (a.get("used_max_bytes") or 0) / 2**30
        suggest = max(1, math.ceil(used_gb * headroom))
        verdict = ""
        if req_gb:
            if a.get("oom_kills") or used_gb > tight_frac * req_gb:
                verdict = "TIGHT"
            elif used_gb < over_frac * req_gb and (a.get("hours") or 0) >= min_hours:
                verdict = "OVER"
        rows.append({
            "run": meta.parent.name,
            "group": meta.parent.parent.name,
            "status": state.get("status", "?"),
            "node": u.get("node"),
            "mem_req_gb": req_gb,
            "used_now_gb": (u.get("used_bytes") or 0) / 2**30,
            "used_max_gb": used_gb,
            "cache_gb": (u.get("cache_bytes") or 0) / 2**30,
            "suggest_gb": suggest,
            "oom_kills": a.get("oom_kills", 0),
            "cpus": spec.get("cpus"),
            "cpu_p90": a.get("cpu_cores_p90"),
            "gpu_mb": a.get("gpu_mem_mb_max"),
            "hours": a.get("hours"),
            "verdict": verdict,
        })
    return rows
