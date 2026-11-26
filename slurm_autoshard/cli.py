"""Command-line interface (`sq` / `slurm-autoshard`)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

from .config import ClusterConfig, ProfilerConfig
from .profiler import (
    Fingerprint,
    ResourceDatabase,
    TelemetrySample,
    compute_shard_allocation,
    run_live_nvml_probe,
)
from .scheduler import (
    SweepSpec,
    build_sbatch_script,
    detect_local_cluster_toml,
    render_cgroup_conf,
    render_gres_conf,
    render_slurm_conf,
)


def _write_or_stdout(text: str, output_path: str | None) -> int:
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def _cmd_render_slurm_conf(args: argparse.Namespace) -> int:
    cluster = ClusterConfig.from_toml(args.cluster)
    return _write_or_stdout(render_slurm_conf(cluster), args.output)


def _cmd_render_gres_conf(args: argparse.Namespace) -> int:
    cluster = ClusterConfig.from_toml(args.cluster)
    return _write_or_stdout(render_gres_conf(cluster), args.output)


def _cmd_render_cgroup_conf(args: argparse.Namespace) -> int:
    return _write_or_stdout(render_cgroup_conf(), args.output)


def _cmd_init(args: argparse.Namespace) -> int:
    if not args.local:
        print("Error: pass `--local` to probe the current machine.", file=sys.stderr)
        return 2
    toml_text = detect_local_cluster_toml(cluster_name=args.cluster_name)
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cluster_path = out_dir / "cluster.toml"
        cluster_path.write_text(toml_text, encoding="utf-8")
        cluster = ClusterConfig.from_toml(cluster_path)
        (out_dir / "slurm.conf").write_text(render_slurm_conf(cluster), encoding="utf-8")
        (out_dir / "gres.conf").write_text(render_gres_conf(cluster), encoding="utf-8")
        (out_dir / "cgroup.conf").write_text(render_cgroup_conf(), encoding="utf-8")
        print(f"Wrote single-node bundle to {out_dir}: cluster.toml, slurm.conf, gres.conf, cgroup.conf")
        return 0
    return _write_or_stdout(toml_text, args.output)


def _cmd_profile_compute(args: argparse.Namespace) -> int:
    fp = Fingerprint(
        project=args.project,
        model_size=args.model_size,
        env_backend=args.env_backend,
        batch_or_train_ratio=args.ratio,
        dtype=args.dtype,
    )
    if args.live_nvml:
        result = run_live_nvml_probe(
            fingerprint=fp,
            gpu_model=args.gpu_model,
            gpu_vram_mb=args.gpu_vram_mb,
            gpu_index=args.gpu_index,
            config=ProfilerConfig(warmup_seconds=args.warmup_seconds),
            skip_warmup=(args.warmup_seconds <= 0),
        )
    else:
        sample = TelemetrySample(
            sm_util_pct=args.sm_pct,
            vram_used_mb=args.vram_mb,
            cpu_cores_used=args.cpu_cores,
            ram_used_mb=args.ram_mb,
        )
        result = compute_shard_allocation(
            fingerprint=fp,
            gpu_model=args.gpu_model,
            gpu_vram_mb=args.gpu_vram_mb,
            samples=[sample],
        )

    db = ResourceDatabase(args.db)
    db.upsert(result)
    print(
        json.dumps(
            {
                "fingerprint_hash": result.fingerprint_hash,
                "gpu_model": result.gpu_model,
                "shards_per_run": result.shards_per_run,
                "max_concurrent_per_gpu": result.max_concurrent_per_gpu,
                "cpus_per_run": result.cpus_per_run,
                "mem_gb_per_run": result.mem_gb_per_run,
            },
            indent=2,
        )
    )
    return 0


def _cmd_profiles_list(args: argparse.Namespace) -> int:
    db = ResourceDatabase(args.db)
    profiles = db.list_all()
    if not profiles:
        print("No cached resource profiles found.")
        return 0
    print(
        f"{'HASH':<18} {'PROJECT/MODEL':<24} {'DTYPE':<9} {'GPU':<10} "
        f"{'SM%':>6} {'VRAM(MB)':>9} {'SHARDS':>7} {'RUNS/GPU':>8}"
    )
    print("-" * 98)
    for p in profiles:
        proj_mod = f"{p.fingerprint.project}:{p.fingerprint.model_size}"[:23]
        print(
            f"{p.fingerprint_hash:<18} {proj_mod:<24} {p.fingerprint.dtype:<9} "
            f"{p.gpu_model:<10} {p.measured_sm_pct:>5.1f}% {p.measured_vram_mb:>9.1f} "
            f"{p.shards_per_run:>7} {p.max_concurrent_per_gpu:>8}"
        )
    return 0


def _cmd_submit(args: argparse.Namespace) -> int:
    sweep = SweepSpec.from_toml(args.sweep)

    if args.env_file:
        merged_files = list(sweep.env_files)
        for path in args.env_file:
            if path not in merged_files:
                merged_files.append(path)
        sweep = replace(sweep, env_files=tuple(merged_files))

    if args.env:
        env_map = dict(sweep.env)
        for item in args.env:
            if "=" not in item:
                print(f"Error: --env must be KEY=VALUE (got {item!r})", file=sys.stderr)
                return 2
            k, v = item.split("=", 1)
            env_map[k.strip()] = v
        sweep = replace(sweep, env=tuple(env_map.items()))

    db = ResourceDatabase(args.db)
    profile = db.get(sweep.fingerprint, args.gpu_model) if args.gpu_model else None
    script = build_sbatch_script(sweep, profile=profile)

    if args.dry_run:
        sys.stdout.write(script)
        return 0

    proc = subprocess.run(
        ["sbatch"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    sys.stdout.write(proc.stdout)
    sys.stderr.write(proc.stderr)
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sq",
        description="slurm-autoshard (sq): Auto-Profiling GPU Shard & Experiment Orchestrator",
    )
    parser.add_argument(
        "--db",
        default="~/.local/share/slurm-autoshard/profiles.sqlite3",
        help="Path to SQLite resource profile database",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_init = sub.add_parser(
        "init",
        help="Probe local hardware (--local) and generate single-node cluster.toml (+ Slurm configs)",
    )
    p_init.add_argument("--local", action="store_true", help="Auto-detect local CPU, RAM, and NVIDIA GPUs")
    p_init.add_argument("--cluster-name", default="local-single-node", help="ClusterName for generated config")
    p_init.add_argument("-o", "--output", help="Write cluster.toml to file instead of stdout")
    p_init.add_argument("--out-dir", help="Write full bundle (cluster.toml, slurm.conf, gres.conf, cgroup.conf) to directory")
    p_init.set_defaults(func=_cmd_init)

    p_conf = sub.add_parser(
        "render-slurm-conf",
        help="Render slurm.conf with gres/shard, DefMemPerCPU, and node weights from cluster.toml",
    )
    p_conf.add_argument("cluster", help="Path to cluster.toml")
    p_conf.add_argument("-o", "--output", help="Write output to file instead of stdout")
    p_conf.set_defaults(func=_cmd_render_slurm_conf)

    p_gres = sub.add_parser(
        "render-gres-conf",
        help="Render /etc/slurm/gres.conf matching cluster.toml worker GPUs and shards",
    )
    p_gres.add_argument("cluster", help="Path to cluster.toml")
    p_gres.add_argument("-o", "--output", help="Write output to file instead of stdout")
    p_gres.set_defaults(func=_cmd_render_gres_conf)

    p_cgroup = sub.add_parser(
        "render-cgroup-conf",
        help="Render /etc/slurm/cgroup.conf enforcing core, RAM, and GPU device isolation",
    )
    p_cgroup.add_argument("-o", "--output", help="Write output to file instead of stdout")
    p_cgroup.set_defaults(func=_cmd_render_cgroup_conf)

    p_prof = sub.add_parser(
        "profile",
        help="Record or probe post-JIT GPU/CPU telemetry and compute optimal Slurm shard count",
    )
    p_prof.add_argument("--project", required=True)
    p_prof.add_argument("--model-size", default="default")
    p_prof.add_argument("--env-backend", default="default")
    p_prof.add_argument("--ratio", default="256")
    p_prof.add_argument("--dtype", default="float32")
    p_prof.add_argument("--gpu-model", required=True)
    p_prof.add_argument("--gpu-vram-mb", type=int, required=True)
    p_prof.add_argument("--live-nvml", action="store_true", help="Sample local GPU via nvidia-smi")
    p_prof.add_argument("--gpu-index", type=int, default=0)
    p_prof.add_argument("--warmup-seconds", type=int, default=0)
    p_prof.add_argument("--sm-pct", type=float, default=50.0)
    p_prof.add_argument("--vram-mb", type=float, default=2048.0)
    p_prof.add_argument("--cpu-cores", type=float, default=1.0)
    p_prof.add_argument("--ram-mb", type=float, default=4096.0)
    p_prof.set_defaults(func=_cmd_profile_compute)

    p_list = sub.add_parser("profiles", help="List cached workload resource profiles")
    p_list.set_defaults(func=_cmd_profiles_list)

    p_sub = sub.add_parser(
        "submit",
        help="Generate and submit a Slurm sbatch shard array job from a sweep TOML manifest",
    )
    p_sub.add_argument("sweep", help="Path to sweep.toml")
    p_sub.add_argument("--gpu-model", help="Target GPU model key for profile lookup")
    p_sub.add_argument(
        "--env-file",
        action="append",
        default=[],
        help="Additional shell env file to source at runtime (repeatable)",
    )
    p_sub.add_argument(
        "--env",
        action="append",
        default=[],
        help="Additional KEY=VALUE environment export (repeatable)",
    )
    p_sub.add_argument("--dry-run", action="store_true", help="Print sbatch script without calling sbatch")
    p_sub.set_defaults(func=_cmd_submit)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
