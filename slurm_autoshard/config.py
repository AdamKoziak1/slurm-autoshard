"""Declarative cluster topology and policy configuration (`cluster.toml`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import _toml as tomllib


@dataclass(frozen=True)
class MainframeConfig:
    """Control-plane node running slurmctld, the SQLite profile cache, and NFS exports."""

    hostname: str = "mainframe"
    control_addr: str = "127.0.0.1"
    shared_dir: str = "/shared"
    archive_dir: str = "/archive"
    state_db: str = "~/.local/share/slurm-autoshard/profiles.sqlite3"
    events_log: str = "~/.local/share/slurm-autoshard/events.jsonl"
    slurm_user: str = "slurm"
    def_mem_per_cpu_mb: int | None = None
    srun_port_range: str = "60001-63000"
    kill_wait_seconds: int | None = None  # Slurm KillWait: SIGTERM-to-SIGKILL grace for jobs
    accounting_host: str | None = None  # slurmdbd host: enables job accounting (sacct, seff)
    accounting_db: str = "slurm_acct_db"  # database slurmdbd stores into (MySQL/MariaDB on accounting_host)
    # slurm.conf SelectTypeParameters, e.g. add "LL_SHARED_GRES" to place shard jobs on the least loaded GPU
    select_type_parameters: tuple[str, ...] = ("CR_Core_Memory", "CR_Pack_Nodes")
    # Extra slurm.conf lines ("Key=Value"). A key that is already rendered is replaced in place; others are appended.
    slurm_conf_extra: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProfilerConfig:
    """Parameters governing post-JIT NVML telemetry sampling and GPU shard sizing."""

    shards_per_gpu: int = 100
    warmup_seconds: int = 180
    sample_window_seconds: int = 60
    sample_interval_seconds: int = 5
    target_max_sm_util_pct: float = 85.0
    vram_headroom_fraction: float = 0.88
    cpu_headroom_multiplier: float = 1.25
    min_cpus_per_run: int = 2
    min_mem_gb_per_run: int = 6
    max_concurrent_per_gpu: int = 4


@dataclass(frozen=True)
class WorkerNodeConfig:
    """A heterogeneous GPU compute node managed by Slurm."""

    name: str
    addr: str
    gpu_model: str
    gpu_count: int
    vram_mb: int
    cpus: int
    real_memory_mb: int
    features: tuple[str, ...] = field(default_factory=tuple)
    weight: int = 10
    # Devices (/dev/nvidiaN) that get shards; default all gpu_count of them. Leave a faulty GPU out by listing the
    # others, e.g. gpu_count = 6 with gpu_devices = [0, 2, 3, 4, 5]. gpu_count stays the physical count: every
    # GPU remains a Slurm gres so the device cgroup hides it from jobs that were not given it (a GPU Slurm does
    # not know about is visible to every job). Jobs asking for whole GPUs (--gres=gpu) can still be given it.
    gpu_devices: tuple[int, ...] | None = None
    # Shards per GPU on this node; default [profiler] shards_per_gpu. Jobs ask for shards, so a larger card can take
    # more jobs of the same size: with 100 per GPU elsewhere, 200 here fits four 50-shard jobs per GPU instead of two.
    shards_per_gpu: int | None = None

    def __post_init__(self) -> None:
        if self.shards_per_gpu is not None and self.shards_per_gpu < 1:
            raise ValueError(f"{self.name}: shards_per_gpu must be >= 1")
        if self.gpu_devices is not None:
            d = self.gpu_devices
            if not d or len(set(d)) != len(d) or not all(0 <= i < self.gpu_count for i in d):
                raise ValueError(f"{self.name}: gpu_devices must be distinct indices in 0..{self.gpu_count - 1}")

    @property
    def devices(self) -> tuple[int, ...]:
        return self.gpu_devices if self.gpu_devices is not None else tuple(range(self.gpu_count))

    def gpu_shards(self, default: int = 100) -> int:
        """Shards on each GPU of this node: its own shards_per_gpu, else the cluster default."""
        return self.shards_per_gpu if self.shards_per_gpu is not None else default

    @property
    def total_shards(self) -> int:
        return len(self.devices) * self.gpu_shards()


@dataclass(frozen=True)
class ClusterConfig:
    """Complete cluster configuration loaded from a site-specific `cluster.toml`."""

    cluster_name: str
    mainframe: MainframeConfig
    profiler: ProfilerConfig
    workers: tuple[WorkerNodeConfig, ...]

    @classmethod
    def from_toml(cls, path: str | Path) -> "ClusterConfig":
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ClusterConfig":
        mf_raw = raw.get("mainframe", {})
        prof_raw = raw.get("profiler", {})
        workers_raw = raw.get("workers", [])

        def_mem_raw = mf_raw.get("def_mem_per_cpu_mb")
        mainframe = MainframeConfig(
            hostname=mf_raw.get("hostname", "mainframe"),
            control_addr=mf_raw.get("control_addr", "127.0.0.1"),
            shared_dir=mf_raw.get("shared_dir", "/shared"),
            archive_dir=mf_raw.get("archive_dir", "/archive"),
            state_db=mf_raw.get("state_db", "~/.local/share/slurm-autoshard/profiles.sqlite3"),
            events_log=mf_raw.get("events_log", "~/.local/share/slurm-autoshard/events.jsonl"),
            slurm_user=mf_raw.get("slurm_user", "slurm"),
            def_mem_per_cpu_mb=int(def_mem_raw) if def_mem_raw is not None else None,
            srun_port_range=mf_raw.get("srun_port_range", "60001-63000"),
            kill_wait_seconds=int(mf_raw["kill_wait_seconds"]) if mf_raw.get("kill_wait_seconds") is not None else None,
            accounting_host=mf_raw.get("accounting_host"),
            accounting_db=mf_raw.get("accounting_db", "slurm_acct_db"),
            select_type_parameters=tuple(mf_raw.get("select_type_parameters", ("CR_Core_Memory", "CR_Pack_Nodes"))),
            slurm_conf_extra=tuple(mf_raw.get("slurm_conf_extra", ())),
        )
        profiler = ProfilerConfig(
            shards_per_gpu=int(prof_raw.get("shards_per_gpu", 100)),
            warmup_seconds=int(prof_raw.get("warmup_seconds", 180)),
            sample_window_seconds=int(prof_raw.get("sample_window_seconds", 60)),
            sample_interval_seconds=int(prof_raw.get("sample_interval_seconds", 5)),
            target_max_sm_util_pct=float(prof_raw.get("target_max_sm_util_pct", 85.0)),
            vram_headroom_fraction=float(prof_raw.get("vram_headroom_fraction", 0.88)),
            cpu_headroom_multiplier=float(prof_raw.get("cpu_headroom_multiplier", 1.25)),
            min_cpus_per_run=int(prof_raw.get("min_cpus_per_run", 2)),
            min_mem_gb_per_run=int(prof_raw.get("min_mem_gb_per_run", 6)),
            max_concurrent_per_gpu=int(prof_raw.get("max_concurrent_per_gpu", 4)),
        )
        workers = tuple(
            WorkerNodeConfig(
                name=w["name"],
                addr=w.get("addr", w["name"]),
                gpu_model=w["gpu_model"],
                gpu_count=int(w["gpu_count"]),
                vram_mb=int(w["vram_mb"]),
                cpus=int(w["cpus"]),
                real_memory_mb=int(w["real_memory_mb"]),
                features=tuple(w.get("features", [])),
                weight=int(w.get("weight", 10)),
                gpu_devices=tuple(int(d) for d in w["gpu_devices"]) if w.get("gpu_devices") is not None else None,
                shards_per_gpu=int(w["shards_per_gpu"]) if w.get("shards_per_gpu") is not None else None,
            )
            for w in workers_raw
        )
        return cls(
            cluster_name=raw.get("cluster_name", "hetero-ml-cluster"),
            mainframe=mainframe,
            profiler=profiler,
            workers=workers,
        )
