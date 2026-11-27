"""Slurm configuration generator, hardware feature constraint router, and sbatch builder."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from typing import Any

from . import _toml as tomllib
from .config import ClusterConfig
from .profiler import Fingerprint, ProfileResult

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class SweepSpec:
    """Declarative experiment sweep specification."""

    name: str
    command: str
    fingerprint: Fingerprint
    seeds: tuple[int, ...] = (0, 1, 2)
    runtime_type: str = "uv"  # "uv" or "apptainer"
    runtime_path: str = ".venv"
    workdir: str = "."
    extra_constraints: tuple[str, ...] = field(default_factory=tuple)
    time_limit: str = "24:00:00"
    env_files: tuple[str, ...] = field(default_factory=tuple)
    env: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    @classmethod
    def from_toml(cls, path: str | Path) -> "SweepSpec":
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SweepSpec":
        fp_raw = raw["fingerprint"]
        fp = Fingerprint(
            project=fp_raw["project"],
            model_size=fp_raw.get("model_size", "default"),
            env_backend=fp_raw.get("env_backend", "default"),
            batch_or_train_ratio=str(fp_raw.get("batch_or_train_ratio", "1")),
            dtype=fp_raw.get("dtype", "float32"),
        )
        env_files_raw = raw.get("env_files", [])
        env_raw = raw.get("env", {})
        env_pairs: list[tuple[str, str]] = []
        if isinstance(env_raw, dict):
            for k, v in env_raw.items():
                key = str(k).strip()
                if not _ENV_KEY_RE.match(key):
                    raise ValueError(f"Invalid environment variable name: {key!r}")
                env_pairs.append((key, str(v)))

        return cls(
            name=raw["name"],
            command=raw["command"],
            fingerprint=fp,
            seeds=tuple(int(s) for s in raw.get("seeds", [0, 1, 2])),
            runtime_type=raw.get("runtime_type", "uv"),
            runtime_path=raw.get("runtime_path", ".venv"),
            workdir=raw.get("workdir", "."),
            extra_constraints=tuple(raw.get("constraints", [])),
            time_limit=raw.get("time_limit", "24:00:00"),
            env_files=tuple(str(p) for p in env_files_raw),
            env=tuple(env_pairs),
        )


def resolve_slurm_constraints(sweep: SweepSpec, min_vram_mb: int = 0) -> str | None:
    """Automatically infer Slurm `--constraint` features from precision dtype and VRAM needs.

    In heterogeneous GPU clusters (e.g. Turing sm_75 vs. Ampere sm_80/sm_86), `bfloat16`
    workloads must be constrained to nodes advertising the `bf16` feature to prevent
    software-emulated slowdowns on pre-Ampere GPUs.
    """
    features: list[str] = list(sweep.extra_constraints)
    dtype_lower = sweep.fingerprint.dtype.strip().lower()
    if dtype_lower in ("bfloat16", "bf16") and "bf16" not in features:
        features.append("bf16")

    if min_vram_mb > 40960 and "vram80" not in features:
        features.append("vram80")
    elif min_vram_mb > 24576 and "vram40" not in features and "vram80" not in features:
        features.append("vram40|vram80")
    elif min_vram_mb > 16384 and "vram24" not in features and "vram40" not in features and "vram80" not in features:
        features.append("vram24|vram40|vram80")
    elif min_vram_mb > 12288 and "vram16" not in features and "vram24" not in features:
        features.append("vram16|vram24|vram40|vram80")
    elif min_vram_mb > 11264 and "vram12" not in features and "vram16" not in features and "vram24" not in features:
        features.append("vram12|vram16|vram24|vram40|vram80")

    if not features:
        return None
    return "&".join(features)


def _format_shell_path(path_str: str) -> str:
    escaped = path_str.replace('"', '\\"')
    if escaped.startswith("~/"):
        return f'"$HOME/{escaped[2:]}"'
    return f'"{escaped}"'


def build_sbatch_script(
    sweep: SweepSpec,
    profile: ProfileResult | None = None,
    shared_dir: str = "/shared",
    scratch_dir: str = "/scratch/runs",
) -> str:
    """Render a framework-agnostic Slurm `sbatch` array script configured with GPU shards."""
    shards = profile.shards_per_run if profile is not None else 100
    cpus = profile.cpus_per_run if profile is not None else 2
    mem_gb = profile.mem_gb_per_run if profile is not None else 8
    vram_needed = int(profile.measured_vram_mb) if profile is not None else 0

    constraint_expr = resolve_slurm_constraints(sweep, min_vram_mb=vram_needed)
    seed_csv = ",".join(str(s) for s in sweep.seeds)

    lines = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={sweep.name}",
        f"#SBATCH --array={seed_csv}",
        f"#SBATCH --gres=shard:{shards}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={mem_gb}G",
        f"#SBATCH --time={sweep.time_limit}",
        f"#SBATCH --output={scratch_dir}/{sweep.name}_%A_%a.out",
        f"#SBATCH --error={scratch_dir}/{sweep.name}_%A_%a.err",
    ]
    if constraint_expr:
        lines.append(f'#SBATCH --constraint="{constraint_expr}"')

    lines.extend(
        [
            "",
            "set -euo pipefail",
            "",
            f'export SWEEP_NAME="{sweep.name}"',
            f'export SHARED_DIR="{shared_dir}"',
            f"export OMP_NUM_THREADS={cpus}",
            "export SEED=${SLURM_ARRAY_TASK_ID}",
            f'export RUN_SCRATCH_DIR="{scratch_dir}/{sweep.name}_${{SLURM_ARRAY_JOB_ID}}_${{SEED}}"',
            'mkdir -p "$RUN_SCRATCH_DIR"',
        ]
    )

    if sweep.env_files:
        lines.append("")
        lines.append("# Load runtime environment files (e.g. chmod-0600 credentials or site defaults)")
        for env_path in sweep.env_files:
            env_expr = _format_shell_path(env_path)
            lines.extend(
                [
                    f"if [ -f {env_expr} ]; then",
                    "  set -a",
                    f"  source {env_expr}",
                    "  set +a",
                    "fi",
                ]
            )

    if sweep.env:
        lines.append("")
        lines.append("# Sweep-specific environment variables")
        for key, value in sweep.env:
            if not _ENV_KEY_RE.match(key):
                raise ValueError(f"Invalid environment variable name: {key!r}")
            escaped_val = value.replace('"', '\\"')
            lines.append(f'export {key}="{escaped_val}"')

    lines.extend(
        [
            f'cd "{sweep.workdir}"',
            "",
        ]
    )

    if sweep.runtime_type == "apptainer":
        lines.append(
            f'exec apptainer exec --nv --bind "{shared_dir}:{shared_dir}:ro" '
            f'--bind "$RUN_SCRATCH_DIR:/run_out" "{sweep.runtime_path}" '
            f'{sweep.command} --seed "$SEED"'
        )
    else:
        lines.append(
            f'exec "{sweep.runtime_path}/bin/python" {sweep.command} --seed "$SEED"'
        )

    return "\n".join(lines) + "\n"


def compute_default_mem_per_cpu_mb(cluster: ClusterConfig) -> int:
    """Compute a safe `DefMemPerCPU` so jobs omitting `--mem` do not claim 100% of node RAM."""
    if cluster.mainframe.def_mem_per_cpu_mb is not None:
        return cluster.mainframe.def_mem_per_cpu_mb
    if not cluster.workers:
        return 4000
    return min(max(512, w.real_memory_mb // max(1, w.cpus)) for w in cluster.workers)


def _apply_extra(lines: list[str], extra: tuple[str, ...]) -> None:
    """Merge site "Key=Value" lines into rendered slurm.conf lines: replace a rendered key, else append."""
    added = False
    for raw in extra:
        line = raw.strip()
        key = line.split("=", 1)[0].strip().lower()
        if "=" not in line or not key:
            raise ValueError(f"slurm_conf_extra entries must look like Key=Value: {raw!r}")
        for i, cur in enumerate(lines):
            if "=" in cur and not cur.startswith("#") and cur.split("=", 1)[0].strip().lower() == key:
                lines[i] = line
                break
        else:
            if not added:
                lines.extend(["", "# Site settings (slurm_conf_extra)"])
                added = True
            lines.append(line)


def render_slurm_conf(cluster: ClusterConfig) -> str:
    """Generate a complete `slurm.conf` with `select/cons_tres`, `gres/shard`, and node weights."""
    def_mem = compute_default_mem_per_cpu_mb(cluster)
    lines = [
        f"# Auto-generated by slurm-autoshard for cluster: {cluster.cluster_name}",
        f"ClusterName={cluster.cluster_name}",
        f"SlurmctldHost={cluster.mainframe.hostname}({cluster.mainframe.control_addr})",
        f"SlurmUser={cluster.mainframe.slurm_user}",
        "",
        "AuthType=auth/munge",
        "ProctrackType=proctrack/cgroup",
        "TaskPlugin=task/cgroup,task/affinity",
        "SelectType=select/cons_tres",
        f"SelectTypeParameters={','.join(cluster.mainframe.select_type_parameters)}",
        "GresTypes=gpu,shard",
        f"DefMemPerCPU={def_mem}",
        "",
        "SlurmctldPort=6817",
        "SlurmdPort=6818",
        f"SrunPortRange={cluster.mainframe.srun_port_range}",
        "StateSaveLocation=/var/spool/slurmctld",
        "SlurmdSpoolDir=/var/spool/slurmd",
        "SlurmctldLogFile=/var/log/slurm/slurmctld.log",
        "SlurmdLogFile=/var/log/slurm/slurmd.log",
        "SwitchType=switch/none",
        "MpiDefault=none",
        "ReturnToService=2",
    ]
    if cluster.mainframe.kill_wait_seconds is not None:
        lines.append(f"KillWait={cluster.mainframe.kill_wait_seconds}")
    if cluster.mainframe.accounting_host:
        lines.extend([
            "",
            "# Job accounting through slurmdbd (sacct, seff)",
            "AccountingStorageType=accounting_storage/slurmdbd",
            f"AccountingStorageHost={cluster.mainframe.accounting_host}",
            "AccountingStorageTRES=gres/gpu,gres/shard",
            "JobAcctGatherType=jobacct_gather/cgroup",
            "JobAcctGatherFrequency=30",
        ])
    _apply_extra(lines, cluster.mainframe.slurm_conf_extra)
    lines.extend(["", "# Worker Node Definitions"])
    for w in cluster.workers:
        shards = len(w.devices) * w.gpu_shards(cluster.profiler.shards_per_gpu)
        feat_str = ",".join(w.features) if w.features else "gpu"
        lines.append(
            f"NodeName={w.name} NodeAddr={w.addr} CPUs={w.cpus} "
            f"RealMemory={w.real_memory_mb} "
            f"Gres=gpu:{w.gpu_model}:{w.gpu_count},shard:{shards} "
            f"Feature={feat_str} Weight={w.weight} State=UNKNOWN"
        )

    node_names = ",".join(w.name for w in cluster.workers)
    lines.append("")
    lines.append(
        f"PartitionName=gpu Nodes={node_names} Default=YES MaxTime=INFINITE State=UP"
    )
    return "\n".join(lines) + "\n"


def render_slurmdbd_conf(cluster: ClusterConfig) -> str:
    """Generate `slurmdbd.conf` for a slurmdbd and MySQL/MariaDB on the same host.

    No password is written: the database user is expected to authenticate over the local socket
    (MariaDB: ``CREATE USER 'slurm'@'localhost' IDENTIFIED VIA unix_socket``). Install it as
    ``/etc/slurm/slurmdbd.conf``, owned by the Slurm user with mode 0600.
    """
    mf = cluster.mainframe
    if not mf.accounting_host:
        raise ValueError("set [mainframe] accounting_host in cluster.toml to enable accounting")
    return "\n".join([
        f"# Auto-generated by slurm-autoshard for cluster: {cluster.cluster_name}",
        "AuthType=auth/munge",
        f"DbdHost={mf.accounting_host}",
        "DbdPort=6819",
        f"SlurmUser={mf.slurm_user}",
        "LogFile=/var/log/slurm/slurmdbd.log",
        "PidFile=/run/slurmdbd/slurmdbd.pid",
        "StorageType=accounting_storage/mysql",
        "StorageHost=localhost",
        f"StorageLoc={mf.accounting_db}",
        f"StorageUser={mf.slurm_user}",
    ]) + "\n"


def _device_spec(devices: tuple[int, ...]) -> str:
    """/dev/nvidia path list in Slurm range syntax: (0,) -> /dev/nvidia0, (0,2,3,4) -> /dev/nvidia[0,2-4]."""
    if len(devices) == 1:
        return f"/dev/nvidia{devices[0]}"
    parts, ds, i = [], sorted(devices), 0
    while i < len(ds):
        j = i
        while j + 1 < len(ds) and ds[j + 1] == ds[j] + 1:
            j += 1
        parts.append(str(ds[i]) if i == j else f"{ds[i]}-{ds[j]}")
        i = j + 1
    return f"/dev/nvidia[{','.join(parts)}]"


def render_gres_conf(cluster: ClusterConfig) -> str:
    """Generate `/etc/slurm/gres.conf` matching the `cluster.toml` worker GPU and shard counts."""
    lines = [f"# Auto-generated by slurm-autoshard for cluster: {cluster.cluster_name}"]
    for w in cluster.workers:
        dev_spec = _device_spec(tuple(range(w.gpu_count)))
        lines.append(
            f"NodeName={w.name} Name=gpu Type={w.gpu_model} File={dev_spec}"
        )
        # One shard line per GPU, bound to its device file: without File, Slurm cannot tell which GPU a shard
        # belongs to, and with a gap in the device list (gpu_devices) jobs end up on the wrong GPU.
        per_gpu = w.gpu_shards(cluster.profiler.shards_per_gpu)
        for d in w.devices:
            lines.append(f"NodeName={w.name} Name=shard Count={per_gpu} File=/dev/nvidia{d}")
    return "\n".join(lines) + "\n"


def render_cgroup_conf() -> str:
    """Generate `/etc/slurm/cgroup.conf` enforcing core, RAM, and GPU device isolation."""
    return (
        "CgroupPlugin=autodetect\n"
        "ConstrainCores=yes\n"
        "ConstrainRAMSpace=yes\n"
        "ConstrainDevices=yes\n"
    )


def _slugify_gpu_model(raw_name: str) -> str:
    cleaned = raw_name.lower()
    for prefix in ("nvidia", "geforce", "quadro", "tesla"):
        cleaned = cleaned.replace(prefix, " ")
    slug = re.sub(r"[^a-z0-9]+", "", cleaned)
    return slug or "gpu"


def _infer_gpu_features(vram_mb: int, compute_cap: str) -> list[str]:
    feats: list[str] = []
    try:
        major = int(compute_cap.strip().split(".")[0])
    except (ValueError, IndexError):
        major = 0

    if major == 7:
        feats.append("turing")
    elif major == 8:
        feats.extend(["ampere", "bf16"])
    elif major >= 9:
        feats.extend(["hopper", "bf16"])

    if vram_mb >= 75000:
        feats.append("vram80")
    elif vram_mb >= 38000:
        feats.append("vram40")
    elif vram_mb >= 22000:
        feats.append("vram24")
    elif vram_mb >= 15500:
        feats.append("vram16")
    elif vram_mb >= 11800:
        feats.append("vram12")
    elif vram_mb >= 10000:
        feats.append("vram11")
    return feats or ["gpu"]


def detect_local_cluster_toml(
    cluster_name: str = "local-single-node",
    hostname: str | None = None,
    cpus: int | None = None,
    total_mem_mb: int | None = None,
    nvidia_smi_rows: list[tuple[str, int, str]] | None = None,
) -> str:
    """Probe the local machine and emit a standalone single-node `cluster.toml`."""
    host = hostname or socket.gethostname().split(".")[0]
    cpu_count = cpus or (os.cpu_count() or 4)

    if total_mem_mb is None:
        mem_mb = 16000
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    mem_mb = kb // 1024
                    break
    else:
        mem_mb = total_mem_mb

    # Leave ~5% or at least 2 GiB headroom for the OS and slurmd/slurmctld daemons.
    real_memory_mb = max(1024, min(int(mem_mb * 0.95), mem_mb - 2048))

    if nvidia_smi_rows is None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=10).strip()
        rows: list[tuple[str, int, str]] = []
        for raw_line in out.splitlines():
            parts = [p.strip() for p in raw_line.split(",")]
            if len(parts) >= 3:
                rows.append((parts[0], int(float(parts[1])), parts[2]))
    else:
        rows = nvidia_smi_rows

    if not rows:
        raise RuntimeError("No NVIDIA GPUs detected for `sq init --local`.")

    first_name, first_vram, first_cc = rows[0]
    gpu_model = _slugify_gpu_model(first_name)
    gpu_count = len(rows)
    min_vram = min(r[1] for r in rows)
    feats = _infer_gpu_features(min_vram, first_cc)
    feats_toml = ", ".join(f'"{f}"' for f in feats)

    home = Path.home()
    shared_dir = str(home / "shared")
    archive_dir = str(home / "archive")

    return (
        f"# Auto-generated single-node topology by `sq init --local`\n"
        f'cluster_name = "{cluster_name}"\n\n'
        f"[mainframe]\n"
        f'hostname = "{host}"\n'
        f'control_addr = "127.0.0.1"\n'
        f'shared_dir = "{shared_dir}"\n'
        f'archive_dir = "{archive_dir}"\n'
        f'state_db = "~/.local/share/slurm-autoshard/profiles.sqlite3"\n'
        f'events_log = "~/.local/share/slurm-autoshard/events.jsonl"\n\n'
        f"[profiler]\n"
        f"shards_per_gpu = 100\n"
        f"warmup_seconds = 180\n"
        f"sample_window_seconds = 60\n"
        f"sample_interval_seconds = 5\n"
        f"target_max_sm_util_pct = 85.0\n"
        f"vram_headroom_fraction = 0.88\n\n"
        f"[[workers]]\n"
        f'name = "{host}"\n'
        f'addr = "127.0.0.1"\n'
        f'gpu_model = "{gpu_model}"\n'
        f"gpu_count = {gpu_count}\n"
        f"vram_mb = {min_vram}\n"
        f"cpus = {cpu_count}\n"
        f"real_memory_mb = {real_memory_mb}\n"
        f"features = [{feats_toml}]\n"
        f"weight = 10\n"
    )


def check_metrics_for_stall(
    metrics_jsonl_path: str | Path,
    fps_key: str = "fps/train",
    events_log_path: str | Path | None = None,
    job_id: str = "unknown",
) -> bool:
    """Inspect a run's `metrics.jsonl` for 0-throughput training stalls and emit an event if stalled."""
    path = Path(metrics_jsonl_path)
    if not path.exists():
        return False

    last_fps: float | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        record = json.loads(line)
        if fps_key in record:
            last_fps = float(record[fps_key])

    is_stalled = last_fps is not None and last_fps <= 0.0
    if is_stalled and events_log_path is not None:
        ev_path = Path(events_log_path).expanduser()
        ev_path.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "timestamp": time.time(),
            "event": "stalled_run",
            "job_id": job_id,
            "metrics_path": str(path),
            "fps_key": fps_key,
            "measured_fps": last_fps,
        }
        with ev_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    return is_stalled
