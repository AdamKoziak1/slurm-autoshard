# `slurm-autoshard` (`sq`)

**Auto-Profiling GPU Shard & Experiment Orchestrator for Heterogeneous Slurm ML Clusters**

`slurm-autoshard` (CLI executable: **`sq`**, for *Shard Queue / Sweep Queue*) bridges the gap between Slurm's static resource allocation (`gres/shard` + `select/cons_tres`) and the dynamic resource usage of machine learning and reinforcement learning workloads across heterogeneous GPU nodes.

Academic and research ML clusters frequently combine multiple GPU architectures (for example, Turing, Ampere, and Hopper cards with 11 GB, 12 GB, 24 GB, or 80 GB VRAM) and different CPU-to-GPU ratios. Standard Slurm has no visibility into post-JIT GPU utilization or actual VRAM consumption: requesting `--gres=gpu:1` locks an entire 24 GB GPU even if a run only uses 35% SM compute and 3 GB VRAM, while manually guessing shard counts risks out-of-memory kills or SM contention.

`slurm-autoshard` automates this workflow while staying completely framework- and tracker-agnostic:
1. **Multi-Node or Single-Machine Topology:** Supports either a dedicated control-plane node (`slurmctld` + NFS `/shared` and `/archive`) managing heterogeneous GPU workers, or a standalone single-machine workstation generated in one command via `sq init --local`.
2. **Shard Sizing from Measurements:** Workloads are fingerprinted by `(project, model_size, env_backend, batch_or_train_ratio, dtype)`. `sq profile` turns measured GPU utilization, peak VRAM, CPU cores and host RAM into a shard count (`1..100` shards per GPU) plus CPU and memory requests, and caches the result in SQLite. With `--live-nvml` it samples utilization and VRAM from `nvidia-smi` on the machine it runs on (whole-GPU numbers, so probe a GPU that runs only that workload, after its warmup); CPU and RAM are always the values you pass.
3. **Architecture-Aware Precision Routing:** Automatically routes `bfloat16` sweeps (`--constraint="bf16"`) to Ampere/Hopper workers while prioritizing older Turing workers (via Slurm node `Weight`s) for `float32` jobs so `bf16`-capable hardware stays available.
4. **Framework-Agnostic Execution (`uv` & Apptainer):** Generates `sbatch` array scripts with generic `env_files` sourcing (for chmod-0600 credentials or site defaults), arbitrary `[env]` exports (for JAX/PyTorch memory flags, W&B/MLflow variables, etc.), and thread-cap guards (`OMP_NUM_THREADS`). `sq run` (below) adds resume, snapshots, requeue and a stalled-run watchdog.

---

## Architecture Overview

```
                     +------------------------------------------------+
                     |          Control Plane ("slurm-ctrl")          |
                     |  * slurmctld (select/cons_tres + gres/shard)   |
                     |  * sq CLI & SQLite resource_profiles DB        |
                     |  * Read-Only NFS (/shared: data, .sif, cache)  |
                     |  * Central Checkpoint Archive (/archive)       |
                     +-----------------------+------------------------+
                                             |
            +--------------------------------+--------------------------------+
            v                                v                                v
+-----------------------+        +-----------------------+        +-----------------------+
| Worker Pool A (Turing)|        | Worker Pool B (Ampere)|        | Worker Pool C (Ampere)|
| Feature=turing,vram16 |        | Feature=ampere,bf16,  |        | Feature=ampere,bf16,  |
| Weight=10 (fill first |        |         vram24        |        |         vram80        |
| for fp32 workloads)   |        | Weight=20             |        | Weight=30             |
| Gres=gpu:4,shard:400  |        | Gres=gpu:4,shard:400  |        | Gres=gpu:4,shard:400  |
+-----------------------+        +-----------------------+        +-----------------------+
```

### Shard Allocation Math

Each physical GPU is configured with $S = 100$ Slurm shards (`gres/shard`). Given post-warmup P90 SM compute utilization $u_{\text{SM}}$ (%) and peak VRAM usage $m_{\text{peak}}$ (MiB) on a card with capacity $M_{\text{GPU}}$:

$$f_{\text{dom}} = \min\left(1.0,\ \max\left(\frac{u_{\text{SM}}}{\alpha_{\text{SM}}},\ \frac{m_{\text{peak}}}{\beta_{\text{VRAM}} \cdot M_{\text{GPU}}}\right)\right)$$

$$k_{\max} = \max\left(1,\ \min\left(K_{\text{cap}},\ \left\lfloor \frac{1}{f_{\text{dom}}} \right\rfloor\right)\right), \qquad \text{shards} = \left\lceil \frac{100}{k_{\max}} \right\rceil$$

where $\alpha_{\text{SM}} = 85\%$, $\beta_{\text{VRAM}} = 0.88$, and $K_{\text{cap}} = 4$ provide safe headroom for multi-process execution under NVIDIA MPS.
- A GPU-bound training run measuring **91% SM, 2.4 GB VRAM** on a 12 GB GPU yields $k_{\max} = 1 \implies \mathbf{100\text{ shards}}$ (exclusive GPU).
- A lighter run measuring **40% SM, 3.5 GB VRAM** on a 24 GB GPU yields $k_{\max} = 2 \implies \mathbf{50\text{ shards}}$ (2 concurrent runs per GPU).
- A CPU-bound RL run measuring **12% SM, 1.8 GB VRAM** yields $k_{\max} = 4 \implies \mathbf{25\text{ shards}}$ (4 concurrent runs per GPU).

---

## Setup with `uv`

```bash
git clone https://github.com/AdamKoziak1/slurm-autoshard.git
cd slurm-autoshard

# Create a virtual environment and install in editable mode with uv:
uv venv
uv pip install -e .

# Or install the `sq` CLI globally into your user PATH as a uv tool:
uv tool install -e .
```

The package needs Python 3.11+ and uses only the standard library (`tomllib` / `sqlite3`), with zero third-party runtime dependencies.

---

## Quickstart

### 1. Define Your Cluster Topology (`cluster.toml` or Single-Machine `init --local`)

Site-specific hostnames, IPs, and GPU counts live in your local `cluster.toml` (see [`examples/cluster.example.toml`](examples/cluster.example.toml)):

```bash
uv run sq render-slurm-conf examples/cluster.example.toml -o slurm.conf
uv run sq render-gres-conf examples/cluster.example.toml -o gres.conf
uv run sq render-cgroup-conf -o cgroup.conf
```

To keep a permanent job history (`sacct`, `seff`), set `accounting_host` under `[mainframe]` and render the database
daemon's config too. It expects slurmdbd and MySQL/MariaDB on that host, with the database user authenticating over the
local socket, so no password is stored:

```bash
uv run sq render-slurmdbd-conf examples/cluster.example.toml -o slurmdbd.conf   # install as /etc/slurm/slurmdbd.conf, 0600
```

For a standalone single-VM or workstation setup (running both `slurmctld` and `slurmd` on `127.0.0.1` with no separate controller or NFS), auto-probe local CPU, RAM, and GPUs in one command:

```bash
uv run sq init --local --out-dir ./slurm-local
```

### 2. Record or Probe a Workload Resource Profile

```bash
# Compute and cache a shard profile from measured telemetry (--live-nvml reads utilization and VRAM from this
# machine's GPU instead of --sm-pct / --vram-mb; --cluster cluster.toml applies its [profiler] thresholds):
uv run sq profile \
  --project my_project \
  --model-size medium \
  --env-backend sim_v1 \
  --ratio 256 \
  --dtype float32 \
  --gpu-model a10g \
  --gpu-vram-mb 24576 \
  --sm-pct 91.0 \
  --vram-mb 2450.0 \
  --cpu-cores 0.8 \
  --ram-mb 5200

# Inspect cached profiles:
uv run sq profiles
```

### 3. Generate & Submit a Shard-Aware Sweep (`sweep.toml`)

This is the plain form: one `sbatch` array with the cached shard count, and no supervisor (no resume, snapshots or
requeue). For those, give the sweep a `[run]` table as described in the next section.

Configure any framework flags (such as `XLA_PYTHON_CLIENT_PREALLOCATE=false` for JAX or PyTorch allocator settings) and experiment tracker variables (W&B, MLflow, etc.) in your site-local `sweep.toml` via `env_files` and `[env]`, or override them on the CLI with `--env-file` / `--env`:

```bash
uv run sq submit examples/sweep.example.toml --gpu-model a10g --dry-run
```

### 4. Single Runs on Local Disk with a Shared Mirror, Resume and Best-State Tracking (`sq run`)

`sq run` submits one command as a Slurm job. Each run has two directories:

- a **run dir** on shared storage (`<run_root>/<group>/<name>`), visible from the login host and every node;
- a **local dir** on the node's own disk (`<local_root>/<group>/<name>`).

By default (`layout = "local"`) the command works entirely in the local dir (`$SQ_RUN_DIR`), so training never waits
on the network filesystem. The supervisor mirrors the local dir to the run dir every `mirror_every` seconds (new and
changed files; files the run deleted are deleted there too), so logs and metrics stay visible from anywhere. If the
local disk is missing or has less than `local_min_free_gb` free, the command works in the run dir instead; if the
shared filesystem stops responding mid-run, the command keeps running on local disk and the copies catch up once it
is back. With `layout = "split"` the command works in the run dir and only the `local_subdirs` (e.g. `checkpoints`,
`logs/replay`) live on local disk, as symlinks inside the run dir.

Inside the job, `sq exec` supervises the command:

- copies the state to `<run dir>/last` every `snapshot_every` seconds and whenever the job ends: a consistent copy
  (repeated until nothing changed during the copy), with large unchanged files hard-linked rather than copied again;
- on start, resumes from whichever is newer, the node's local state or `<run dir>/last` (copied to local disk first), so
  a requeued or resubmitted run continues on any node. "Newer" is the number printed by `progress_cmd` (run with
  `$SQ_STATE_DIR` set; e.g. read the training step from the latest checkpoint), or the newest file time by default;
- keeps the state captured when a smoothed metric reaches a new best (`[best]`: a JSON-lines `file`, a `key`,
  `mode`, `smooth`, and with the local layout the `source` subdir to keep) under `<run dir>/best`;
- requeues the job after a failure (up to `max_retries`; the count starts again after an attempt that ran at least
  `retry_reset_seconds` and made progress, so occasional crashes never exhaust a long run) and when it reaches its
  time limit;
- stops a command that has gone silent: after `stall_seconds` (default 4 hours; 0 turns it off) without a write to
  `stall_file` (e.g. `metrics.jsonl`) or, when none is set, to any file of the run, the command is stopped and the
  attempt counts as a failure (final snapshot, then requeue);
- exports `SQ_RUN_NAME`, `SQ_GROUP`, `SQ_RUN_DIR` (where the command works), `SQ_SHARED_DIR` (the run dir),
  `SQ_LOCAL_DIR`, `SQ_ATTEMPT` and a stable `SQ_RUN_ID` (usable as a tracker run id so a resumed run continues the same
  tracker run).

```bash
sq run --name lr3e-4_s0 --group lr_sweep --preset my_preset.toml --shards 50 --cpus 4 --mem 12G \
  -- python train.py --logdir '$SQ_RUN_DIR' --lr 3e-4 --seed 0
```

A preset holds defaults shared by many runs (any `sq run` setting; flags override it):

```toml
run_root = "/archive/runs"
local_root = "/scratch/sq"
snapshot_every = 14400
progress_cmd = "cat $SQ_STATE_DIR/checkpoints/step.txt"
stall_file = "metrics.jsonl"
stall_seconds = 7200
env_files = ["~/.tracker_env"]

[env]
TRACKER_RUN_ID = "$SQ_RUN_ID"

[best]
file = "metrics.jsonl"
key = "eval/return"
mode = "max"
smooth = 5
source = "checkpoints"
```

To run an existing run again from its saved spec (after it used up its retries, or with more memory), use
`sq resubmit <run dir> [--mem 20G] [--cpus N] [--shards N] [--nodelist ...]`. It resumes from the run's state like a
requeue and starts with a fresh retry budget.

A sweep TOML with a `[run]` table submits one array job whose tasks are full `sq run` runs (`{seed}` and `{sweep}` are
substituted in `command` and `[run].name`; `$SEED` is exported):

```toml
name = "lr_sweep"
command = "python train.py --logdir $SQ_RUN_DIR --seed {seed}"
seeds = [0, 1, 2]

[run]
preset = "my_preset.toml"
name = "{sweep}_s{seed}"
shards = 50
```

Requirements: `sq` installed on every compute node (the batch script runs `sq exec`), the run root on a filesystem
shared by all nodes (it must be reachable when a job starts, to read the spec), and a local root on each node's own
disk. Specs saved before layouts existed keep the split layout. Setting `kill_wait_seconds` in `cluster.toml` gives the
supervisor time for the final snapshot after `scancel`.

---

## Running Tests

```bash
uv run python -m unittest discover -s tests -v
```

## License

MIT License. See [`LICENSE`](LICENSE).
