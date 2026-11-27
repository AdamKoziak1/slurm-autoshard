"""Single-run job specs (`sq run`) and their Slurm batch scripts.

A run has two directories:

* the *run dir* on a shared filesystem (``<run_root>/<group>/<name>``): logs, metrics and other small files are
  written there directly, so every node and the login host see them live;
* the *local dir* on the node's own disk (``<local_root>/<group>/<name>``): heavy, frequently rewritten state
  (checkpoints, replay buffers, ...) listed in ``local_subdirs``. Each such subdir is a symlink inside the run dir
  that resolves to the local dir on whichever node runs the job.

The in-job supervisor (`sq exec`, see ``runner.py``) copies the local state to ``<run dir>/last`` every
``snapshot_every`` seconds and when the job ends, keeps a ``best`` copy selected by a metric, resumes from whichever
of local state and ``last`` is newer, and requeues the job after a failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Tuple

from . import _toml as tomllib

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SPEC_DIRNAME = ".sq"


@dataclass(frozen=True)
class BestSpec:
    """Keep the local state captured when a smoothed metric reaches a new best value.

    ``file`` is a JSON-lines file relative to the run dir; each record holding ``key`` contributes one value.
    The moving average over the last ``smooth`` values is compared against the best so far.
    """

    file: str
    key: str
    mode: str = "max"  # "max" or "min"
    smooth: int = 1
    source: Optional[str] = None  # local subdir to keep (default: the first of local_subdirs)
    step_key: str = "step"
    link_min_bytes: int = 1 << 20  # files at least this large are hard-linked locally instead of copied

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BestSpec":
        mode = str(raw.get("mode", "max")).lower()
        if mode not in ("max", "min"):
            raise ValueError(f"best.mode must be 'max' or 'min' (got {mode!r})")
        smooth = int(raw.get("smooth", 1))
        if smooth < 1:
            raise ValueError("best.smooth must be >= 1")
        return cls(
            file=str(raw["file"]),
            key=str(raw["key"]),
            mode=mode,
            smooth=smooth,
            source=raw.get("source"),
            step_key=str(raw.get("step_key", "step")),
            link_min_bytes=int(raw.get("link_min_bytes", 1 << 20)),
        )


@dataclass(frozen=True)
class RunSpec:
    """Everything needed to submit, run, resume and archive one job."""

    name: str
    command: str
    group: str = ""
    workdir: str = "."
    run_root: str = "/archive/runs"
    local_root: str = "/scratch/sq"
    local_subdirs: Tuple[str, ...] = ()
    snapshot_every: int = 4 * 3600  # seconds; 0 = only when the job ends
    progress_cmd: Optional[str] = None  # prints a number for the state in $SQ_STATE_DIR; default: newest mtime
    best: Optional[BestSpec] = None
    max_retries: int = 2  # requeues after a failed attempt
    # Stall watchdog: when stall_file (relative to the run dir) has not been modified for stall_seconds while the
    # command runs, the command is stopped and the attempt counts as a failure (snapshot, then requeue).
    stall_file: Optional[str] = None
    stall_seconds: int = 0  # 0 = off
    cleanup_local: bool = False  # delete the local dir after a successful, archived run
    env_files: Tuple[str, ...] = ()
    env: Tuple[Tuple[str, str], ...] = ()
    append_args: str = ""
    # Slurm resources
    shards: Optional[int] = 100
    gres: Optional[str] = None  # overrides shards, e.g. "gpu:1"
    cpus: int = 2
    mem: str = "8G"
    time_limit: str = "7-00:00:00"
    partition: Optional[str] = None
    constraint: Optional[str] = None
    nodelist: Optional[str] = None
    exclude: Optional[str] = None
    nice: Optional[int] = None
    extra_sbatch: Tuple[str, ...] = ()
    # supervisor timing
    poll_seconds: int = 30
    term_grace_seconds: int = 20
    time_limit_signal_seconds: int = 300  # SIGUSR1 this long before the time limit: snapshot and requeue

    # ---------------------------------------------------------------- derived paths
    @property
    def run_dir(self) -> Path:
        root = Path(os.path.expanduser(self.run_root))
        return root / self.group / self.name if self.group else root / self.name

    @property
    def local_dir(self) -> Path:
        root = Path(os.path.expanduser(self.local_root))
        return root / self.group / self.name if self.group else root / self.name

    @property
    def spec_path(self) -> Path:
        return self.run_dir / SPEC_DIRNAME / "spec.json"

    @property
    def run_id(self) -> str:
        """Stable identifier across attempts (usable as a tracker run id)."""
        base = re.sub(r"[^A-Za-z0-9]+", "-", f"{self.group}-{self.name}" if self.group else self.name).strip("-")
        digest = hashlib.sha1(str(self.run_dir).encode("utf-8")).hexdigest()[:8]
        return f"{base}-{digest}"

    @property
    def best_source(self) -> Optional[str]:
        if self.best is None:
            return None
        if self.best.source:
            return self.best.source
        return self.local_subdirs[0] if self.local_subdirs else None

    # ---------------------------------------------------------------- validation / io
    def validate(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ValueError(f"Invalid run name {self.name!r} (letters, digits, '.', '_', '-')")
        if self.group and not all(_NAME_RE.match(p) for p in self.group.split("/")):
            raise ValueError(f"Invalid group {self.group!r}")
        if not self.command.strip():
            raise ValueError("Empty command")
        for sub in self.local_subdirs:
            if not _NAME_RE.match(sub) or sub in ("last", "best", SPEC_DIRNAME):
                raise ValueError(f"Invalid local subdir {sub!r}")
        for key, _ in self.env:
            if not _ENV_KEY_RE.match(key):
                raise ValueError(f"Invalid environment variable name: {key!r}")
        if self.stall_seconds < 0:
            raise ValueError("stall_seconds must be >= 0")
        if self.stall_seconds and not self.stall_file:
            raise ValueError("stall_seconds needs stall_file")
        if self.best is not None:
            src = self.best_source
            if src is None or src not in self.local_subdirs:
                raise ValueError("best.source must name one of local_subdirs")

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, BestSpec):
                v = {g.name: getattr(v, g.name) for g in fields(v)}
            elif f.name == "env":
                v = dict(v)
            elif isinstance(v, tuple):
                v = list(v)
            out[f.name] = v
        return out

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "RunSpec":
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown run setting(s): {', '.join(sorted(unknown))}")
        kw: Dict[str, Any] = dict(raw)
        if isinstance(kw.get("command"), (list, tuple)):
            kw["command"] = " ".join(shlex.quote(str(a)) for a in kw["command"])
        if isinstance(kw.get("append_args"), (list, tuple)):
            kw["append_args"] = " ".join(shlex.quote(str(a)) for a in kw["append_args"])
        if kw.get("best") is not None and not isinstance(kw["best"], BestSpec):
            kw["best"] = BestSpec.from_dict(kw["best"])
        env = kw.get("env", {})
        if isinstance(env, dict):
            kw["env"] = tuple((str(k), str(v)) for k, v in env.items())
        else:
            kw["env"] = tuple((str(k), str(v)) for k, v in env)
        for key in ("local_subdirs", "env_files", "extra_sbatch"):
            if key in kw:
                kw[key] = tuple(str(x) for x in kw[key])
        return cls(**kw)

    def write_spec(self) -> Path:
        path = self.spec_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path


def merge_settings(*layers: Dict[str, Any]) -> Dict[str, Any]:
    """Merge setting dicts left to right; ``env`` tables merge key-wise, everything else is replaced."""
    out: Dict[str, Any] = {}
    for layer in layers:
        for k, v in layer.items():
            if v is None:
                continue
            if k == "env" and isinstance(v, dict):
                merged = dict(out.get("env", {}))
                merged.update(v)
                out["env"] = merged
            elif k == "env_files" and out.get("env_files"):
                out["env_files"] = list(out["env_files"]) + [p for p in v if p not in out["env_files"]]
            else:
                out[k] = v
    return out


def load_preset(path: Optional[str]) -> Dict[str, Any]:
    """Load a preset TOML of run defaults (top-level keys are RunSpec fields; ``[best]`` and ``[env]`` tables)."""
    if not path:
        return {}
    raw = tomllib.loads(Path(os.path.expanduser(path)).read_text(encoding="utf-8"))
    base = raw.pop("preset", None)
    if base:
        base_path = Path(os.path.expanduser(base))
        if not base_path.is_absolute():
            base_path = Path(os.path.expanduser(path)).parent / base_path
        return merge_settings(load_preset(str(base_path)), raw)
    return raw


# -------------------------------------------------------------------- batch script
def _sbatch_resource_lines(spec: RunSpec) -> List[str]:
    lines: List[str] = []
    if spec.gres:
        lines.append(f"#SBATCH --gres={spec.gres}")
    elif spec.shards:
        lines.append(f"#SBATCH --gres=shard:{spec.shards}")
    lines += [
        f"#SBATCH --cpus-per-task={spec.cpus}",
        f"#SBATCH --mem={spec.mem}",
        f"#SBATCH --time={spec.time_limit}",
        "#SBATCH --requeue",
        "#SBATCH --open-mode=append",
        f"#SBATCH --signal=B:USR1@{spec.time_limit_signal_seconds}",
    ]
    if spec.partition:
        lines.append(f"#SBATCH --partition={spec.partition}")
    if spec.constraint:
        lines.append(f'#SBATCH --constraint="{spec.constraint}"')
    if spec.nodelist:
        lines.append(f"#SBATCH --nodelist={spec.nodelist}")
    if spec.exclude:
        lines.append(f"#SBATCH --exclude={spec.exclude}")
    if spec.nice is not None:
        lines.append(f"#SBATCH --nice={spec.nice}")
    for extra in spec.extra_sbatch:
        lines.append(f"#SBATCH {extra}")
    return lines


def build_run_script(spec: RunSpec, sq_exe: str = "sq") -> str:
    """Render the batch script for one run; the supervisor reads the spec written to the run dir."""
    spec.validate()
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={spec.name}",
        f"#SBATCH --output={spec.run_dir}/slurm-%j.out",
    ]
    lines += _sbatch_resource_lines(spec)
    lines += ["", f"exec {shlex.quote(sq_exe)} exec {shlex.quote(str(spec.spec_path))}", ""]
    return "\n".join(lines)


def build_array_script(specs: List[RunSpec], array_name: str, sq_exe: str = "sq",
                       log_dir: Optional[Path] = None) -> str:
    """Render one Slurm array job whose task ``i`` runs ``specs[i]`` (all specs share resources)."""
    if not specs:
        raise ValueError("No runs to submit")
    for s in specs:
        s.validate()
    first = specs[0]
    log_dir = log_dir or first.run_dir.parent
    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={array_name}",
        f"#SBATCH --array=0-{len(specs) - 1}",
        f"#SBATCH --output={log_dir}/slurm-%A_%a.out",
    ]
    lines += _sbatch_resource_lines(first)
    lines += ["", "case \"$SLURM_ARRAY_TASK_ID\" in"]
    for i, s in enumerate(specs):
        lines.append(f"  {i}) SPEC={shlex.quote(str(s.spec_path))} ;;")
    lines += ['  *) echo "unknown array task $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;', "esac", ""]
    lines += [f'exec {shlex.quote(sq_exe)} exec "$SPEC"', ""]
    return "\n".join(lines)


# -------------------------------------------------------------------- submission helpers
def active_job_names(user: Optional[str] = None) -> Optional[set]:
    """Names of the user's pending/running Slurm jobs (None when squeue is unavailable)."""
    cmd = ["squeue", "-h", "-o", "%j"]
    if user:
        cmd += ["-u", user]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def sbatch(script: str) -> Tuple[int, str, str]:
    proc = subprocess.run(["sbatch", "--parsable"], input=script, text=True, capture_output=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def prepare_run_dir(spec: RunSpec) -> None:
    """Create the run dir and write the spec (done at submit time on the shared filesystem)."""
    spec.run_dir.mkdir(parents=True, exist_ok=True)
    spec.write_spec()


def specs_from_iterable(raw_runs: Iterable[Dict[str, Any]]) -> List[RunSpec]:
    return [RunSpec.from_dict(r) for r in raw_runs]


__all__ = [
    "BestSpec",
    "RunSpec",
    "build_array_script",
    "build_run_script",
    "load_preset",
    "merge_settings",
    "prepare_run_dir",
    "replace",
]
