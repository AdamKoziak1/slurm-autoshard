"""slurm-autoshard: Auto-Profiling GPU Shard & Experiment Orchestrator for Heterogeneous Slurm ML Clusters."""

__version__ = "0.1.0"

from .config import ClusterConfig, MainframeConfig, ProfilerConfig, WorkerNodeConfig
from .jobs import BestSpec, RunSpec, build_run_script
from .profiler import Fingerprint, ProfileResult, ResourceDatabase, compute_shard_allocation
from .scheduler import SweepSpec, build_sbatch_script, render_slurm_conf

__all__ = [
    "BestSpec",
    "ClusterConfig",
    "Fingerprint",
    "MainframeConfig",
    "ProfileResult",
    "ProfilerConfig",
    "ResourceDatabase",
    "RunSpec",
    "SweepSpec",
    "WorkerNodeConfig",
    "build_run_script",
    "build_sbatch_script",
    "compute_shard_allocation",
    "render_slurm_conf",
]
