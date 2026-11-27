"""slurm-autoshard: Auto-Profiling GPU Shard & Experiment Orchestrator for Heterogeneous Slurm ML Clusters."""

__version__ = "0.1.0"

from .config import ClusterConfig, MainframeConfig, ProfilerConfig, WorkerNodeConfig
from .profiler import Fingerprint, ProfileResult, ResourceDatabase, compute_shard_allocation
from .jobs import BestSpec, RunSpec, build_run_script
from .scheduler import SweepSpec, build_sbatch_script, render_slurm_conf

__all__ = [
    "ClusterConfig",
    "MainframeConfig",
    "ProfilerConfig",
    "WorkerNodeConfig",
    "Fingerprint",
    "ProfileResult",
    "ResourceDatabase",
    "SweepSpec",
    "BestSpec",
    "RunSpec",
    "build_run_script",
    "compute_shard_allocation",
    "build_sbatch_script",
    "render_slurm_conf",
]
