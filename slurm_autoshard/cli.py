"""Command-line interface (`sq` / `slurm-autoshard`)."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from .config import ClusterConfig, ProfilerConfig
from .jobs import (
    RunSpec,
    active_job_names,
    build_array_script,
    build_run_script,
    load_preset,
    merge_settings,
    prepare_run_dir,
    sbatch,
)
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
    render_slurmdbd_conf,
)
from .usage import find_usage_files, usage_rows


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


def _cmd_render_slurmdbd_conf(args: argparse.Namespace) -> int:
    cluster = ClusterConfig.from_toml(args.cluster)
    return _write_or_stdout(render_slurmdbd_conf(cluster), args.output)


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
    # [profiler] thresholds come from --cluster when given, else the built-in defaults.
    prof_cfg = ClusterConfig.from_toml(args.cluster).profiler if args.cluster else ProfilerConfig()
    if args.from_run:
        # Host CPU, RAM and the run's own GPU memory as measured inside its job (see `sq usage`).
        files = find_usage_files([Path(args.from_run).expanduser()])
        if len(files) != 1:
            print(f"Error: {args.from_run} is not a run dir with .sq/usage.json", file=sys.stderr)
            return 2
        measured = json.loads(files[0].read_text(encoding="utf-8")).get("all", {})
        if args.cpu_cores is None and measured.get("cpu_cores_p90") is not None:
            args.cpu_cores = float(measured["cpu_cores_p90"])
        if args.ram_mb is None and measured.get("used_max_bytes"):
            args.ram_mb = measured["used_max_bytes"] / 2**20
        if args.vram_mb is None and measured.get("gpu_mem_mb_max"):
            args.vram_mb = float(measured["gpu_mem_mb_max"])
    args.cpu_cores = 1.0 if args.cpu_cores is None else args.cpu_cores
    args.ram_mb = 4096.0 if args.ram_mb is None else args.ram_mb
    args.vram_mb = 2048.0 if args.vram_mb is None else args.vram_mb
    if args.live_nvml:
        result = run_live_nvml_probe(
            fingerprint=fp,
            gpu_model=args.gpu_model,
            gpu_vram_mb=args.gpu_vram_mb,
            gpu_index=args.gpu_index,
            config=replace(prof_cfg, warmup_seconds=args.warmup_seconds),
            skip_warmup=(args.warmup_seconds <= 0),
            cpu_cores_used=args.cpu_cores,
            ram_used_mb=args.ram_mb,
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
            config=prof_cfg,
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


def _cmd_usage(args: argparse.Namespace) -> int:
    paths = [Path(p).expanduser() for p in args.paths] or [Path(RunSpec.run_root).expanduser()]
    rows = usage_rows(find_usage_files(paths), headroom=args.headroom)
    if args.status:
        rows = [r for r in rows if r["status"] in args.status]
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    if not rows:
        print("No measured runs found (runs record .sq/usage.json while they run under `sq exec`).")
        return 0

    def f(v, fmt="{:.1f}"):
        return "-" if v is None else fmt.format(v)

    head = ("run", "status", "node", "mem_req", "used_now", "used_max", "cache", "suggest", "ooms", "cpus",
            "cpu_p90", "gpu_mb", "hours", "verdict")
    table = [head] + [(
        r["run"][:40], r["status"], r["node"] or "-", f(r["mem_req_gb"], "{:.0f}"), f(r["used_now_gb"]),
        f(r["used_max_gb"]), f(r["cache_gb"]), str(r["suggest_gb"]), str(r["oom_kills"]), f(r["cpus"], "{}"),
        f(r["cpu_p90"]), f(r["gpu_mb"], "{:.0f}"), f(r["hours"]), r["verdict"]) for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    for row in table:
        print("  ".join(c.ljust(widths[i]) for i, c in enumerate(row)).rstrip())
    print(f"\nmemory in GB; used = anon + shmem (cache is reclaimable); suggest = max used over all attempts x "
          f"{args.headroom:g}, rounded up")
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


# ---------------------------------------------------------------------------- sq run / sq exec / sweep runs
def _parse_kv(items: list) -> dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--env must be KEY=VALUE (got {item!r})")
        k, v = item.split("=", 1)
        out[k.strip()] = v
    return out


def _command_from_argv(argv: list) -> str:
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise ValueError("No command given (use: sq run [options] -- COMMAND ...)")
    if len(argv) == 1:
        return argv[0]  # a single argument is taken as a shell command line
    return " ".join(shlex.quote(a) for a in argv)


def _run_settings_from_args(args: argparse.Namespace) -> dict:
    cli = {
        "name": args.name,
        "group": args.group,
        "workdir": args.workdir,
        "run_root": args.run_root,
        "local_root": args.local_root,
        "layout": args.layout,
        "local_subdirs": args.local_subdir or None,
        "snapshot_every": args.snapshot_every,
        "max_retries": args.max_retries,
        "stall_file": args.stall_file,
        "stall_seconds": args.stall_seconds,
        "shards": args.shards,
        "gres": args.gres,
        "cpus": args.cpus,
        "mem": args.mem,
        "time_limit": args.time,
        "partition": args.partition,
        "constraint": args.constraint,
        "nodelist": args.nodelist,
        "exclude": args.exclude,
        "nice": args.nice,
        "env_files": args.env_file or None,
        "env": _parse_kv(args.env) or None,
    }
    if args.best_key:
        cli["best"] = {"file": args.best_file, "key": args.best_key, "mode": args.best_mode,
                       "smooth": args.best_smooth}
    return cli


def _submit_specs(specs: list, args: argparse.Namespace, array_name: str = "") -> int:
    if not args.force and not args.dry_run:
        active = active_job_names()
        clash = sorted({s.name for s in specs} & active) if active is not None else []
        if array_name and active is not None and array_name in active:
            clash.append(array_name)
        if clash:
            print(f"Error: already queued or running: {', '.join(clash)} (use --force to submit anyway)",
                  file=sys.stderr)
            return 1
    if len(specs) == 1 and not array_name:
        script = build_run_script(specs[0], sq_exe=args.sq_exe)
    else:
        script = build_array_script(specs, array_name or specs[0].name, sq_exe=args.sq_exe)
    if args.dry_run:
        for s in specs:
            print(f"# spec for {s.name} -> {s.spec_path}")
            print("# " + json.dumps(s.to_dict()))
        sys.stdout.write(script)
        return 0
    for s in specs:
        prepare_run_dir(s)
    rc, out, err = sbatch(script)
    if rc != 0:
        print(f"sbatch failed: {err or out}", file=sys.stderr)
        return rc
    for s in specs:
        print(f"{out}\t{s.name}\t{s.run_dir}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        settings = merge_settings(load_preset(args.preset), _run_settings_from_args(args))
        settings["command"] = _command_from_argv(args.command)
        spec = RunSpec.from_dict(settings)
        spec.validate()
    except (ValueError, KeyError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return _submit_specs([spec], args)


def _cmd_resubmit(args: argparse.Namespace) -> int:
    """Submit an existing run again from its saved spec (it resumes from its state), optionally with new resources."""
    path = Path(args.run).expanduser()
    spec_file = path / ".sq" / "spec.json" if path.is_dir() else path
    try:
        raw = json.loads(spec_file.read_text(encoding="utf-8"))
        for key, value in (("mem", args.mem), ("cpus", args.cpus), ("shards", args.shards), ("time_limit", args.time),
                           ("max_retries", args.max_retries), ("nodelist", args.nodelist), ("exclude", args.exclude)):
            if value is not None:
                raw[key] = value or None if key in ("nodelist", "exclude") else value
        spec = RunSpec.from_saved(raw)
        spec.validate()
    except (ValueError, KeyError, OSError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    return _submit_specs([spec], args)


def _cmd_exec(args: argparse.Namespace) -> int:
    from .runner import main_exec

    return main_exec(args.spec)


def sweep_run_specs(raw: dict, sweep_path: str, seeds_override: list | None = None) -> list:
    """Expand a sweep TOML with a ``[run]`` table into one RunSpec per seed.

    ``command`` and ``[run].name`` may use ``{seed}`` and ``{sweep}``; ``$SEED`` is also exported.
    """
    run_tbl = dict(raw.get("run", {}))
    preset_path = run_tbl.pop("preset", None)
    if preset_path:
        p = Path(preset_path).expanduser()
        if not p.is_absolute():
            p = Path(sweep_path).parent / p
        preset_path = str(p)
    name_tpl = run_tbl.pop("name", "{sweep}_s{seed}")
    sweep_name = raw["name"]
    cmd_tpl = run_tbl.pop("command", raw.get("command"))
    if not cmd_tpl:
        raise ValueError("sweep needs a command (top-level or in [run])")
    base_env = dict(raw.get("env", {}))
    base_env.update(run_tbl.pop("env", {}))
    env_files = list(raw.get("env_files", [])) + list(run_tbl.pop("env_files", []))
    seeds = seeds_override or [int(s) for s in raw.get("seeds", [0])]
    specs = []
    for seed in seeds:
        env = dict(base_env)
        env["SEED"] = str(seed)
        layer = dict(run_tbl)
        layer.setdefault("group", sweep_name)
        layer.update({
            "name": name_tpl.format(sweep=sweep_name, seed=seed),
            "command": cmd_tpl.format(sweep=sweep_name, seed=seed),
            "env": env,
            "env_files": env_files,
        })
        if "workdir" in raw and "workdir" not in layer:
            layer["workdir"] = raw["workdir"]
        if "time_limit" in raw and "time_limit" not in layer:
            layer["time_limit"] = raw["time_limit"]
        spec = RunSpec.from_dict(merge_settings(load_preset(preset_path), layer))
        spec.validate()
        specs.append(spec)
    return specs


def _cmd_submit(args: argparse.Namespace) -> int:
    import tomllib

    raw = tomllib.loads(Path(args.sweep).read_text(encoding="utf-8"))
    if "run" in raw:
        try:
            specs = sweep_run_specs(raw, args.sweep)
            if args.env_file or args.env:
                extra_env = _parse_kv(args.env)
                specs = [RunSpec.from_dict(merge_settings(s.to_dict(), {
                    "env": extra_env, "env_files": args.env_file or []})) for s in specs]
        except (ValueError, KeyError, OSError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 2
        return _submit_specs(specs, args, array_name=raw["name"])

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

    p_dbd = sub.add_parser(
        "render-slurmdbd-conf",
        help="Render slurmdbd.conf for job accounting (needs [mainframe] accounting_host)",
    )
    p_dbd.add_argument("cluster", help="Path to cluster.toml")
    p_dbd.add_argument("-o", "--output", help="Write output to file instead of stdout")
    p_dbd.set_defaults(func=_cmd_render_slurmdbd_conf)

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
    p_prof.add_argument("--cluster", help="cluster.toml whose [profiler] thresholds to use (default: built-in)")
    p_prof.add_argument("--live-nvml", action="store_true",
                        help="Sample this machine's GPU via nvidia-smi for utilization and VRAM (whole-GPU numbers; "
                             "host CPU and RAM still come from --cpu-cores / --ram-mb)")
    p_prof.add_argument("--gpu-index", type=int, default=0)
    p_prof.add_argument("--warmup-seconds", type=int, default=0)
    p_prof.add_argument("--from-run", metavar="RUN_DIR",
                        help="Take CPU cores (p90), peak host RAM and GPU memory from a run's measured "
                             ".sq/usage.json (flags still override)")
    p_prof.add_argument("--sm-pct", type=float, default=50.0)
    p_prof.add_argument("--vram-mb", type=float, help="GPU memory of one run (MiB; default 2048)")
    p_prof.add_argument("--cpu-cores", type=float, help="CPU cores used by one run (default 1)")
    p_prof.add_argument("--ram-mb", type=float, help="Peak host RAM of one run (MiB; default 4096)")
    p_prof.set_defaults(func=_cmd_profile_compute)

    p_usage = sub.add_parser(
        "usage",
        help="Requested versus measured memory, CPU and GPU memory of runs (from their .sq/usage.json)",
    )
    p_usage.add_argument("paths", nargs="*", help="Run dirs, group dirs or a run root (default: the default run root)")
    p_usage.add_argument("--status", action="append", help="Only runs in this state (repeatable, e.g. running)")
    p_usage.add_argument("--headroom", type=float, default=1.3, help="Suggested memory = max used x this")
    p_usage.add_argument("--json", action="store_true")
    p_usage.set_defaults(func=_cmd_usage)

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
    p_sub.add_argument("--sq-exe", default="sq", help="sq executable on the compute nodes ([run] sweeps)")
    p_sub.add_argument("--force", action="store_true", help="Submit even if a run name is already queued")
    p_sub.set_defaults(func=_cmd_submit)

    p_run = sub.add_parser(
        "run",
        help="Submit one command as a Slurm job (shared run dir, local heavy state, resume, snapshots, best)",
        description="Submit one command. Settings come from --preset TOML, then these flags. "
        "Everything after '--' is the command (one argument = a shell command line).",
    )
    p_run.add_argument("--name", required=True, help="Run name (unique; also the Slurm job name)")
    p_run.add_argument("--group", help="Group subdirectory under run_root/local_root")
    p_run.add_argument("--preset", help="TOML of default run settings (RunSpec fields, [env], [best])")
    p_run.add_argument("--workdir")
    p_run.add_argument("--run-root", help="Shared root for run dirs (small files written live)")
    p_run.add_argument("--local-root", help="Node-local root for heavy state")
    p_run.add_argument("--layout", choices=["local", "split"],
                       help="local (default): the whole run works on local disk, mirrored to the run dir; "
                            "split: only --local-subdir dirs are local")
    p_run.add_argument("--local-subdir", action="append",
                       help="With --layout split: run-dir subdir kept on local disk (repeatable, may be nested)")
    p_run.add_argument("--snapshot-every", type=int, help="Seconds between copies of local state to <run>/last")
    p_run.add_argument("--max-retries", type=int)
    p_run.add_argument("--stall-file",
                       help="File the command keeps writing (e.g. metrics.jsonl); default: any file of the run")
    p_run.add_argument("--stall-seconds", type=int,
                       help="Stop and requeue as a failure after this long without writes (default 14400; 0 = off)")
    p_run.add_argument("--shards", type=int, help="gres/shard count (100 = one whole GPU)")
    p_run.add_argument("--gres", help="Explicit --gres (overrides --shards), e.g. gpu:1")
    p_run.add_argument("--cpus", type=int)
    p_run.add_argument("--mem", help="Memory, e.g. 8G")
    p_run.add_argument("--time", help="Time limit (a stop at the limit is snapshotted and requeued)")
    p_run.add_argument("--partition")
    p_run.add_argument("--constraint")
    p_run.add_argument("--nodelist")
    p_run.add_argument("--exclude")
    p_run.add_argument("--nice", type=int, help="Slurm nice value (higher = lower priority)")
    p_run.add_argument("--env-file", action="append", default=[], help="Env file sourced before the command")
    p_run.add_argument("--env", action="append", default=[], help="KEY=VALUE export (repeatable)")
    p_run.add_argument("--best-file", default="metrics.jsonl", help="JSON-lines metric file in the run dir")
    p_run.add_argument("--best-key", help="Metric key for best-state tracking (enables it)")
    p_run.add_argument("--best-mode", default="max", choices=["max", "min"])
    p_run.add_argument("--best-smooth", type=int, default=1, help="Moving-average window")
    p_run.add_argument("--sq-exe", default="sq", help="sq executable on the compute nodes")
    p_run.add_argument("--force", action="store_true", help="Submit even if a job with this name is queued")
    p_run.add_argument("--dry-run", action="store_true", help="Print the spec and batch script only")
    p_run.add_argument("command", nargs=argparse.REMAINDER)
    p_run.set_defaults(func=_cmd_run)

    p_re = sub.add_parser("resubmit", help="Submit an existing run again from its saved spec (resumes from its state)")
    p_re.add_argument("run", help="Run dir or its .sq/spec.json")
    p_re.add_argument("--mem", help="New memory request, e.g. 20G")
    p_re.add_argument("--cpus", type=int)
    p_re.add_argument("--shards", type=int)
    p_re.add_argument("--time", help="New time limit")
    p_re.add_argument("--max-retries", type=int)
    p_re.add_argument("--nodelist", help="Pin to these nodes ('' clears)")
    p_re.add_argument("--exclude", help="Avoid these nodes ('' clears)")
    p_re.add_argument("--sq-exe", default="sq", help="sq executable on the compute nodes")
    p_re.add_argument("--force", action="store_true", help="Submit even if a job with this name is queued")
    p_re.add_argument("--dry-run", action="store_true", help="Print the spec and batch script only")
    p_re.set_defaults(func=_cmd_resubmit)

    p_exec = sub.add_parser("exec", help="(inside a job) supervise a run from its spec.json")
    p_exec.add_argument("spec", help="Path to <run dir>/.sq/spec.json")
    p_exec.set_defaults(func=_cmd_exec)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
