# `slurm-autoshard` (`sq`)

**Auto-Profiling GPU Shard & Experiment Orchestrator for Heterogeneous Slurm ML Clusters**

`slurm-autoshard` (CLI executable: **`sq`**, for *Shard Queue / Sweep Queue*) bridges the gap between Slurm's static resource allocation (`gres/shard` + `select/cons_tres`) and the dynamic resource usage of machine learning and reinforcement learning workloads across heterogeneous GPU nodes.

Academic and research ML clusters frequently combine multiple GPU architectures (for example, Turing, Ampere, and Hopper cards with 11 GB, 12 GB, 24 GB, or 80 GB VRAM) and different CPU-to-GPU ratios. Standard Slurm has no visibility into post-JIT GPU utilization or actual VRAM consumption: requesting `--gres=gpu:1` locks an entire 24 GB GPU even if a run only uses 35% SM compute and 3 GB VRAM, while manually guessing shard counts risks out-of-memory kills or SM contention.

`slurm-autoshard` automates this workflow while staying completely framework- and tracker-agnostic:
1. **Multi-Node or Single-Machine Topology:** Supports either a dedicated control-plane node (`slurmctld` + NFS `/shared` and `/archive`) managing heterogeneous GPU workers, or a standalone single-machine workstation generated in one command via `sq init --local`.
2. **Post-JIT NVML Auto-Profiling:** Workloads are fingerprinted by `(project, model_size, env_backend, batch_or_train_ratio, dtype)`. On an unseen fingerprint, `sq` waits past JIT compilation warmup, samples live NVML (`nvidia-smi`) SM compute utilization, peak VRAM, and CPU core usage, and caches the resulting shard count (`1..100` shards per GPU) in SQLite.
3. **Architecture-Aware Precision Routing:** Automatically routes `bfloat16` sweeps (`--constraint="bf16"`) to Ampere/Hopper workers while prioritizing older Turing workers (via Slurm node `Weight`s) for `float32` jobs so `bf16`-capable hardware stays available.
4. **Framework-Agnostic Execution (`uv` & Apptainer):** Generates `sbatch` array scripts with generic `env_files` sourcing (for chmod-0600 credentials or site defaults), arbitrary `[env]` exports (for JAX/PyTorch memory flags, W&B/MLflow variables, etc.), thread-cap guards (`OMP_NUM_THREADS`), and a 0-throughput stalled-run watchdog.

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

The package uses only the Python standard library (`tomllib` / `sqlite3`) with zero third-party runtime dependencies.

---

## Quickstart

### 1. Define Your Cluster Topology (`cluster.toml` or Single-Machine `init --local`)

Site-specific hostnames, IPs, and GPU counts live in your local `cluster.toml` (see [`examples/cluster.example.toml`](examples/cluster.example.toml)):

```bash
uv run sq render-slurm-conf examples/cluster.example.toml -o slurm.conf
uv run sq render-gres-conf examples/cluster.example.toml -o gres.conf
uv run sq render-cgroup-conf -o cgroup.conf
```

For a standalone single-VM or workstation setup (running both `slurmctld` and `slurmd` on `127.0.0.1` with no separate controller or NFS), auto-probe local CPU, RAM, and GPUs in one command:

```bash
uv run sq init --local --out-dir ./slurm-local
```

### 2. Record or Probe a Workload Resource Profile

```bash
# Compute and cache a shard profile from measured telemetry (or pass --live-nvml on a worker):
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
  --cpu-cores 0.8

# Inspect cached profiles:
uv run sq profiles
```

### 3. Generate & Submit a Shard-Aware Sweep (`sweep.toml`)

Configure any framework flags (such as `XLA_PYTHON_CLIENT_PREALLOCATE=false` for JAX or PyTorch allocator settings) and experiment tracker variables (W&B, MLflow, etc.) in your site-local `sweep.toml` via `env_files` and `[env]`, or override them on the CLI with `--env-file` / `--env`:

```bash
uv run sq submit examples/sweep.example.toml --gpu-model a10g --dry-run
```

---

## Running Tests

```bash
uv run python -m unittest discover -s tests -v
```

## License

MIT License. See [`LICENSE`](LICENSE).
