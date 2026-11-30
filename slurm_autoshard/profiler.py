"""NVML post-JIT telemetry sampler, shard calculator, and SQLite profile store."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .config import ProfilerConfig


@dataclass(frozen=True)
class Fingerprint:
    """Deterministic workload signature distinguishing compute/VRAM requirements."""

    project: str
    model_size: str
    env_backend: str
    batch_or_train_ratio: str
    dtype: str = "float32"

    def digest(self) -> str:
        payload = json.dumps(
            {
                "project": self.project.strip().lower(),
                "model_size": self.model_size.strip().lower(),
                "env_backend": self.env_backend.strip().lower(),
                "batch_or_train_ratio": str(self.batch_or_train_ratio).strip().lower(),
                "dtype": self.dtype.strip().lower(),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class TelemetrySample:
    """A single point-in-time GPU and process observation."""

    sm_util_pct: float
    vram_used_mb: float
    cpu_cores_used: float
    ram_used_mb: float


@dataclass(frozen=True)
class ProfileResult:
    """Computed Slurm resource allocation for a `(fingerprint, gpu_model)` pair."""

    fingerprint_hash: str
    fingerprint: Fingerprint
    gpu_model: str
    gpu_vram_mb: int
    measured_sm_pct: float
    measured_vram_mb: float
    measured_cpu_cores: float
    shards_per_run: int
    cpus_per_run: int
    mem_gb_per_run: int
    max_concurrent_per_gpu: int


def compute_shard_allocation(
    fingerprint: Fingerprint,
    gpu_model: str,
    gpu_vram_mb: int,
    samples: Iterable[TelemetrySample],
    config: ProfilerConfig | None = None,
) -> ProfileResult:
    """Compute safe Slurm `gres/shard`, CPU, and RAM requests from post-warmup samples.

    Uses the P90 SM utilization and peak VRAM across the post-JIT sampling window so
    transient compiler/eval spikes do not cause OOMs when co-packing runs on a GPU.
    """
    cfg = config or ProfilerConfig()
    sample_list = list(samples)
    if not sample_list:
        raise ValueError("Cannot compute shard allocation from an empty sample list.")

    sorted_sm = sorted(s.sm_util_pct for s in sample_list)
    p90_idx = min(len(sorted_sm) - 1, math.floor(0.9 * len(sorted_sm)))
    sm_p90 = float(sorted_sm[p90_idx])
    vram_peak = float(max(s.vram_used_mb for s in sample_list))
    cpu_p90 = float(sorted(s.cpu_cores_used for s in sample_list)[p90_idx])
    ram_peak_mb = float(max(s.ram_used_mb for s in sample_list))

    usable_vram_mb = max(1.0, gpu_vram_mb * cfg.vram_headroom_fraction)
    sm_fraction = sm_p90 / max(1.0, cfg.target_max_sm_util_pct)
    vram_fraction = vram_peak / usable_vram_mb

    dominant_fraction = min(1.0, max(0.05, sm_fraction, vram_fraction))

    # Snap shard allocation to clean integer packing divisors up to max_concurrent_per_gpu
    max_runs_per_gpu = max(1, min(cfg.max_concurrent_per_gpu, math.floor(1.0 / dominant_fraction)))
    shards_per_run = math.ceil(cfg.shards_per_gpu / max_runs_per_gpu)
    shards_per_run = max(1, min(cfg.shards_per_gpu, shards_per_run))

    cpus_per_run = max(
        cfg.min_cpus_per_run,
        math.ceil(cpu_p90 * cfg.cpu_headroom_multiplier),
    )
    mem_gb_per_run = max(
        cfg.min_mem_gb_per_run,
        math.ceil((ram_peak_mb / 1024.0) * 1.35),
    )

    return ProfileResult(
        fingerprint_hash=fingerprint.digest(),
        fingerprint=fingerprint,
        gpu_model=gpu_model,
        gpu_vram_mb=gpu_vram_mb,
        measured_sm_pct=round(sm_p90, 2),
        measured_vram_mb=round(vram_peak, 1),
        measured_cpu_cores=round(cpu_p90, 2),
        shards_per_run=shards_per_run,
        cpus_per_run=cpus_per_run,
        mem_gb_per_run=mem_gb_per_run,
        max_concurrent_per_gpu=max_runs_per_gpu,
    )


def sample_local_nvml_once(gpu_index: int = 0, cpu_cores_used: float = 1.0,
                           ram_used_mb: float = 4096.0) -> TelemetrySample:
    """Query `nvidia-smi` for live SM utilization (%) and memory used (MiB) on `gpu_index`.

    Both numbers are for the whole GPU, so probe a GPU that runs only the workload being profiled. nvidia-smi does
    not report host CPU or RAM: `cpu_cores_used` and `ram_used_mb` are passed through as given by the caller
    (e.g. from `sacct` or `ps` for a finished or running job)."""
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, timeout=10).strip()
    first_line = out.splitlines()[0]
    sm_str, mem_str = [part.strip() for part in first_line.split(",")[:2]]
    return TelemetrySample(
        sm_util_pct=float(sm_str),
        vram_used_mb=float(mem_str),
        cpu_cores_used=cpu_cores_used,
        ram_used_mb=ram_used_mb,
    )


def run_live_nvml_probe(
    fingerprint: Fingerprint,
    gpu_model: str,
    gpu_vram_mb: int,
    gpu_index: int = 0,
    config: ProfilerConfig | None = None,
    skip_warmup: bool = False,
    cpu_cores_used: float = 1.0,
    ram_used_mb: float = 4096.0,
) -> ProfileResult:
    """Wait for post-JIT warmup if requested, then sample NVML across the window."""
    cfg = config or ProfilerConfig()
    if not skip_warmup and cfg.warmup_seconds > 0:
        time.sleep(cfg.warmup_seconds)

    num_samples = max(1, cfg.sample_window_seconds // max(1, cfg.sample_interval_seconds))
    samples: list[TelemetrySample] = []
    for i in range(num_samples):
        samples.append(sample_local_nvml_once(gpu_index, cpu_cores_used, ram_used_mb))
        if i + 1 < num_samples:
            time.sleep(cfg.sample_interval_seconds)

    return compute_shard_allocation(
        fingerprint=fingerprint,
        gpu_model=gpu_model,
        gpu_vram_mb=gpu_vram_mb,
        samples=samples,
        config=cfg,
    )


class ResourceDatabase:
    """SQLite persistence layer for `(fingerprint_hash, gpu_model)` resource profiles."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS resource_profiles (
                    fingerprint_hash TEXT NOT NULL,
                    gpu_model TEXT NOT NULL,
                    project TEXT NOT NULL,
                    model_size TEXT NOT NULL,
                    env_backend TEXT NOT NULL,
                    batch_or_train_ratio TEXT NOT NULL,
                    dtype TEXT NOT NULL,
                    gpu_vram_mb INTEGER NOT NULL,
                    measured_sm_pct REAL NOT NULL,
                    measured_vram_mb REAL NOT NULL,
                    measured_cpu_cores REAL NOT NULL,
                    shards_per_run INTEGER NOT NULL,
                    cpus_per_run INTEGER NOT NULL,
                    mem_gb_per_run INTEGER NOT NULL,
                    max_concurrent_per_gpu INTEGER NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (fingerprint_hash, gpu_model)
                )
                """
            )

    def upsert(self, profile: ProfileResult) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO resource_profiles (
                    fingerprint_hash, gpu_model, project, model_size, env_backend,
                    batch_or_train_ratio, dtype, gpu_vram_mb, measured_sm_pct,
                    measured_vram_mb, measured_cpu_cores, shards_per_run,
                    cpus_per_run, mem_gb_per_run, max_concurrent_per_gpu, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(fingerprint_hash, gpu_model) DO UPDATE SET
                    measured_sm_pct = excluded.measured_sm_pct,
                    measured_vram_mb = excluded.measured_vram_mb,
                    measured_cpu_cores = excluded.measured_cpu_cores,
                    shards_per_run = excluded.shards_per_run,
                    cpus_per_run = excluded.cpus_per_run,
                    mem_gb_per_run = excluded.mem_gb_per_run,
                    max_concurrent_per_gpu = excluded.max_concurrent_per_gpu,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.fingerprint_hash,
                    profile.gpu_model,
                    profile.fingerprint.project,
                    profile.fingerprint.model_size,
                    profile.fingerprint.env_backend,
                    profile.fingerprint.batch_or_train_ratio,
                    profile.fingerprint.dtype,
                    profile.gpu_vram_mb,
                    profile.measured_sm_pct,
                    profile.measured_vram_mb,
                    profile.measured_cpu_cores,
                    profile.shards_per_run,
                    profile.cpus_per_run,
                    profile.mem_gb_per_run,
                    profile.max_concurrent_per_gpu,
                    time.time(),
                ),
            )

    def get(self, fingerprint: Fingerprint, gpu_model: str) -> ProfileResult | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM resource_profiles
                WHERE fingerprint_hash = ? AND gpu_model = ?
                """,
                (fingerprint.digest(), gpu_model),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_profile(row)

    def list_all(self) -> list[ProfileResult]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM resource_profiles ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_profile(r) for r in rows]

    @staticmethod
    def _row_to_profile(row: sqlite3.Row) -> ProfileResult:
        fp = Fingerprint(
            project=row["project"],
            model_size=row["model_size"],
            env_backend=row["env_backend"],
            batch_or_train_ratio=row["batch_or_train_ratio"],
            dtype=row["dtype"],
        )
        return ProfileResult(
            fingerprint_hash=row["fingerprint_hash"],
            fingerprint=fp,
            gpu_model=row["gpu_model"],
            gpu_vram_mb=int(row["gpu_vram_mb"]),
            measured_sm_pct=float(row["measured_sm_pct"]),
            measured_vram_mb=float(row["measured_vram_mb"]),
            measured_cpu_cores=float(row["measured_cpu_cores"]),
            shards_per_run=int(row["shards_per_run"]),
            cpus_per_run=int(row["cpus_per_run"]),
            mem_gb_per_run=int(row["mem_gb_per_run"]),
            max_concurrent_per_gpu=int(row["max_concurrent_per_gpu"]),
        )
