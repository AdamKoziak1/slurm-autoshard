"""Single-run job specs (`sq run`) and their Slurm batch scripts.

A run has two directories:

* the *run dir* on a shared filesystem (``<run_root>/<group>/<name>``), visible from every node and the login host;
* the *local dir* on the node's own disk (``<local_root>/<group>/<name>``).

``layout`` decides how they are used:

* ``"local"`` (default): the command works entirely in the local dir (``$SQ_RUN_DIR``). The supervisor mirrors it
  to the run dir every ``mirror_every`` seconds, so logs and metrics stay visible, and keeps a consistent copy in
  ``<run dir>/last`` every ``snapshot_every`` seconds. If the local disk is missing or nearly full, the command
  works in the run dir instead; if the shared filesystem stops responding mid-run, the command keeps running
  locally and the copies catch up later.
* ``"split"``: the command works in the run dir; only the ``local_subdirs`` (checkpoints, replay buffers, ...) live
  on the local disk, as symlinks inside the run dir. Specs written before ``layout`` existed load as ``"split"``.

The in-job supervisor (`sq exec`, see ``runner.py``) keeps a ``best`` copy selected by a metric, resumes from
whichever of the local state and ``last`` is newer, and requeues the job after a failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import subprocess
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
LAYOUTS = ("local", "split")
RESERVED_NAMES = ("last", "best")  # top-level names in the run dir that belong to the supervisor (plus SPEC_DIRNAME)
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
    source: str | None = None  # subdir to keep (default: the first of local_subdirs; required for layout "local")
    step_key: str = "step"
    link_min_bytes: int = 1 << 20  # files at least this large are hard-linked locally instead of copied

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BestSpec:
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
    layout: str = "local"  # "local" or "split" (see the module docstring)
    local_subdirs: tuple[str, ...] = ()  # layout "split": subdirs (may be nested, e.g. "logs/ckpt") kept locally
    local_min_free_gb: float = 5.0  # layout "local": use the run dir instead when the local disk has less free
    mirror_every: int = 300  # layout "local": seconds between mirrors of the local dir to the run dir; 0 = never
    snapshot_every: int = 4 * 3600  # seconds; 0 = only when the job ends
    progress_cmd: str | None = None  # prints a number for the state in $SQ_STATE_DIR; default: newest mtime
    best: BestSpec | None = None
    max_retries: int = 2  # requeues after a failed attempt
    # A failure after an attempt that ran at least this long and made progress since the previous failure starts
    # the count again, so occasional crashes (node trouble, driver errors) never exhaust a long run. 0 = never.
    retry_reset_seconds: int = 3600
    # Stall watchdog: when nothing has been written for stall_seconds while the command runs, the command is stopped
    # and the attempt counts as a failure (snapshot, then requeue). "Written" means stall_file (relative to where the
    # command works) changed, or, without a stall_file, any file of the run changed (checked every few minutes).
    stall_file: str | None = None
    stall_seconds: int = 4 * 3600  # 0 = off
    cleanup_local: bool = False  # delete the local dir after a successful, archived run
    env_files: tuple[str, ...] = ()
    env: tuple[tuple[str, str], ...] = ()
    append_args: str = ""
    # Slurm resources
    shards: int | None = 100
    gres: str | None = None  # overrides shards, e.g. "gpu:1"
    cpus: int = 2
    mem: str = "8G"
    time_limit: str = "7-00:00:00"
    partition: str | None = None
    constraint: str | None = None
    nodelist: str | None = None
    exclude: str | None = None
    nice: int | None = None
    extra_sbatch: tuple[str, ...] = ()
    # supervisor timing
    usage_every: int = 60  # seconds between samples of the job's cgroup into <run dir>/.sq/usage.json; 0 = off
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
    def best_source(self) -> str | None:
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
        if self.layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {', '.join(LAYOUTS)} (got {self.layout!r})")
        for sub in self.local_subdirs:
            parts = sub.split("/")
            if not all(_NAME_RE.match(p) for p in parts) or parts[0] in (*RESERVED_NAMES, SPEC_DIRNAME):
                raise ValueError(f"Invalid local subdir {sub!r}")
        for a in self.local_subdirs:
            for b in self.local_subdirs:
                if a != b and b.startswith(a + "/"):
                    raise ValueError(f"local subdirs {a!r} and {b!r} overlap")
        if self.layout == "local" and self.local_subdirs:
            raise ValueError('local_subdirs only apply to layout "split" (layout "local" keeps the whole run local)')
        for name in ("snapshot_every", "mirror_every", "retry_reset_seconds", "max_retries", "usage_every"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        for key, _ in self.env:
            if not _ENV_KEY_RE.match(key):
                raise ValueError(f"Invalid environment variable name: {key!r}")
        if self.stall_seconds < 0:
            raise ValueError("stall_seconds must be >= 0")
        if self.best is not None:
            src = self.best_source
            if self.layout == "split" and (src is None or src not in self.local_subdirs):
                raise ValueError("best.source must name one of local_subdirs")
            if self.layout == "local":
                parts = (src or "").split("/")
                if not src or not all(_NAME_RE.match(p) for p in parts) or parts[0] in (*RESERVED_NAMES, SPEC_DIRNAME):
                    raise ValueError('layout "local" needs best.source: the subdir of the run to keep (e.g. "ckpt")')

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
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
    def from_dict(cls, raw: dict[str, Any]) -> RunSpec:
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown run setting(s): {', '.join(sorted(unknown))}")
        kw: dict[str, Any] = dict(raw)
        if kw.get("layout") is None:  # settings that name local_subdirs mean the split layout
            kw["layout"] = "split" if kw.get("local_subdirs") else "local"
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

    @classmethod
    def from_saved(cls, raw: dict[str, Any]) -> RunSpec:
        """Load a spec.json written by `sq run`; specs saved before layouts existed always meant "split"."""
        return cls.from_dict({"layout": "split", **raw})

    @classmethod
    def load(cls, path: str | Path) -> RunSpec:
        return cls.from_saved(json.loads(Path(path).read_text(encoding="utf-8")))

    def write_spec(self) -> Path:
        path = self.spec_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path


def merge_settings(*layers: dict[str, Any]) -> dict[str, Any]:
    """Merge setting dicts left to right; ``env`` tables merge key-wise, everything else is replaced."""
    out: dict[str, Any] = {}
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


def load_preset(path: str | None) -> dict[str, Any]:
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
def _sbatch_resource_lines(spec: RunSpec) -> list[str]:
    lines: list[str] = []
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


def build_array_script(specs: list[RunSpec], array_name: str, sq_exe: str = "sq",
                       log_dir: Path | None = None) -> str:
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
def active_job_names(user: str | None = None) -> set | None:
    """Names of the user's pending/running Slurm jobs (None when squeue is unavailable)."""
    cmd = ["squeue", "-h", "-o", "%j"]
    if user:
        cmd += ["-u", user]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return {line.strip() for line in out.splitlines() if line.strip()}


def sbatch(script: str) -> tuple[int, str, str]:
    proc = subprocess.run(["sbatch", "--parsable"], input=script, text=True, capture_output=True, check=False)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def prepare_run_dir(spec: RunSpec) -> None:
    """Create the run dir and write the spec (done at submit time on the shared filesystem)."""
    spec.run_dir.mkdir(parents=True, exist_ok=True)
    spec.write_spec()


def specs_from_iterable(raw_runs: Iterable[dict[str, Any]]) -> list[RunSpec]:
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
