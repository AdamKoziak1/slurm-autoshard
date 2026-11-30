"""Unit tests for slurm-autoshard profiler, constraint routing, env exports, and Slurm config generation."""

from __future__ import annotations

import dataclasses
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from slurm_autoshard.cli import main as cli_main
from slurm_autoshard.config import ClusterConfig
from slurm_autoshard.profiler import (
    Fingerprint,
    ResourceDatabase,
    TelemetrySample,
    compute_shard_allocation,
)
from slurm_autoshard.scheduler import (
    SweepSpec,
    build_sbatch_script,
    detect_local_cluster_toml,
    render_cgroup_conf,
    render_gres_conf,
    render_slurm_conf,
    render_slurmdbd_conf,
    resolve_slurm_constraints,
)


class TestSlurmAutoshard(unittest.TestCase):
    def test_gpu_saturated_workload_gets_100_shards(self) -> None:
        """A GPU-bound run at 91% SM utilization on a 16 GB GPU gets 100 shards (exclusive)."""
        fp = Fingerprint("vision_train", "medium", "dataset_a", "256", "float32")
        samples = [
            TelemetrySample(sm_util_pct=91.0, vram_used_mb=2400.0, cpu_cores_used=0.6, ram_used_mb=4200.0)
            for _ in range(10)
        ]
        res = compute_shard_allocation(fp, gpu_model="t4", gpu_vram_mb=16384, samples=samples)
        self.assertEqual(res.shards_per_run, 100)
        self.assertEqual(res.max_concurrent_per_gpu, 1)
        self.assertGreaterEqual(res.cpus_per_run, 2)

    def test_medium_workload_packs_two_per_24gb_gpu(self) -> None:
        """A workload at 40% SM and 3.5 GB VRAM on a 24 GB GPU packs 2 runs/GPU (50 shards)."""
        fp = Fingerprint("seq_model", "medium", "sim_v1", "128", "bfloat16")
        samples = [
            TelemetrySample(sm_util_pct=40.0, vram_used_mb=3500.0, cpu_cores_used=1.2, ram_used_mb=5000.0)
            for _ in range(10)
        ]
        res = compute_shard_allocation(fp, gpu_model="a10g", gpu_vram_mb=24576, samples=samples)
        self.assertEqual(res.shards_per_run, 50)
        self.assertEqual(res.max_concurrent_per_gpu, 2)

    def test_cpu_bound_workload_packs_four_per_gpu(self) -> None:
        """A CPU-bound run at 12% SM and 1.8 GB VRAM on a 16 GB GPU packs 4 runs/GPU (25 shards)."""
        fp = Fingerprint("rl_policy", "small", "sim_v1", "64", "float32")
        samples = [
            TelemetrySample(sm_util_pct=12.0, vram_used_mb=1800.0, cpu_cores_used=1.8, ram_used_mb=3200.0)
            for _ in range(10)
        ]
        res = compute_shard_allocation(fp, gpu_model="t4", gpu_vram_mb=16384, samples=samples)
        self.assertEqual(res.shards_per_run, 25)
        self.assertEqual(res.max_concurrent_per_gpu, 4)

    def test_bfloat16_auto_constrains_to_bf16_feature_without_framework_hardcoding(self) -> None:
        """bfloat16 sweeps add --constraint='bf16' and emit no hardcoded framework env vars."""
        fp = Fingerprint("my_project", "medium", "sim_v1", "256", "bfloat16")
        sweep = SweepSpec(name="bf16_test", command="train.py", fingerprint=fp)
        constraint = resolve_slurm_constraints(sweep, min_vram_mb=4000)
        self.assertEqual(constraint, "bf16")

        script = build_sbatch_script(sweep)
        self.assertIn('#SBATCH --constraint="bf16"', script)
        self.assertNotIn("XLA_PYTHON_CLIENT_PREALLOCATE", script)
        self.assertNotIn("WANDB_", script)

    def test_generic_env_files_and_env_table_exports(self) -> None:
        """Sweep TOML env_files and [env] render cleanly without hardcoding secrets or tools."""
        example_sweep = Path(__file__).resolve().parent.parent / "examples" / "sweep.example.toml"
        sweep = SweepSpec.from_toml(example_sweep)
        self.assertEqual(sweep.env_files, ("~/.experiment_env",))
        script = build_sbatch_script(sweep)
        self.assertIn('source "$HOME/.experiment_env"', script)
        self.assertIn('export EXPERIMENT_GROUP="$SWEEP_NAME"', script)
        self.assertIn('export RUN_NAME="${SWEEP_NAME}_seed${SEED}"', script)
        self.assertIn('export RUN_OUTPUT_DIR="$RUN_SCRATCH_DIR"', script)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "submit",
                    str(example_sweep),
                    "--env-file",
                    "~/.extra_env",
                    "--env",
                    "CUSTOM_FLAG=1",
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        rendered = buf.getvalue()
        self.assertIn('source "$HOME/.extra_env"', rendered)
        self.assertIn('export CUSTOM_FLAG="1"', rendered)

    def test_sqlite_profile_roundtrip(self) -> None:
        fp = Fingerprint("vision_train", "medium", "dataset_a", "256", "float32")
        sample = TelemetrySample(sm_util_pct=88.0, vram_used_mb=3000.0, cpu_cores_used=1.0, ram_used_mb=4096.0)
        prof = compute_shard_allocation(fp, "t4", 16384, [sample])

        with tempfile.TemporaryDirectory() as tmpdir:
            db = ResourceDatabase(Path(tmpdir) / "profiles.sqlite3")
            db.upsert(prof)
            loaded = db.get(fp, "t4")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.shards_per_run, 100)
            self.assertEqual(loaded.fingerprint_hash, fp.digest())

    def test_render_slurm_gres_cgroup_and_stall_watchdog(self) -> None:
        example_toml = Path(__file__).resolve().parent.parent / "examples" / "cluster.example.toml"
        cluster = ClusterConfig.from_toml(example_toml)
        conf = render_slurm_conf(cluster)
        self.assertIn("SlurmUser=slurm", conf)
        self.assertIn("DefMemPerCPU=4000", conf)
        self.assertIn("SrunPortRange=60001-63000", conf)
        self.assertIn("GresTypes=gpu,shard", conf)
        self.assertIn("Gres=gpu:a10g:4,shard:400", conf)

        self.assertNotIn("AccountingStorageType", conf)
        with self.assertRaises(ValueError):
            render_slurmdbd_conf(cluster)
        acct = dataclasses.replace(cluster, mainframe=dataclasses.replace(cluster.mainframe, accounting_host="slurm-ctrl"))
        conf = render_slurm_conf(acct)
        self.assertIn("AccountingStorageType=accounting_storage/slurmdbd", conf)
        self.assertIn("AccountingStorageHost=slurm-ctrl", conf)
        self.assertIn("JobAcctGatherType=jobacct_gather/cgroup", conf)
        self.assertIn("SelectTypeParameters=CR_Core_Memory,CR_Pack_Nodes\n", conf)
        site = dataclasses.replace(acct, mainframe=dataclasses.replace(
            acct.mainframe, select_type_parameters=("CR_Core_Memory", "CR_Pack_Nodes", "LL_SHARED_GRES"),
            slurm_conf_extra=("ReturnToService=1", "SchedulerParameters=bf_continue")))
        conf = render_slurm_conf(site)
        self.assertIn("SelectTypeParameters=CR_Core_Memory,CR_Pack_Nodes,LL_SHARED_GRES\n", conf)
        self.assertIn("ReturnToService=1\n", conf)
        self.assertNotIn("ReturnToService=2", conf)
        self.assertIn("SchedulerParameters=bf_continue\n", conf)
        self.assertLess(conf.index("SchedulerParameters=bf_continue"), conf.index("NodeName="))
        with self.assertRaises(ValueError):
            render_slurm_conf(dataclasses.replace(site, mainframe=dataclasses.replace(site.mainframe, slurm_conf_extra=("bogus",))))
        dbd = render_slurmdbd_conf(acct)
        self.assertIn("StorageType=accounting_storage/mysql", dbd)
        self.assertIn("StorageLoc=slurm_acct_db", dbd)
        self.assertNotIn("StoragePass", dbd)

        gres = render_gres_conf(cluster)
        self.assertIn("NodeName=node-ampere-01 Name=gpu Type=a10g File=/dev/nvidia[0-3]", gres)
        self.assertIn("NodeName=node-ampere-01 Name=shard Count=100 File=/dev/nvidia3", gres)
        self.assertEqual(gres.count("NodeName=node-ampere-01 Name=shard"), 4)
        w0 = dataclasses.replace(cluster.workers[0], gpu_count=4, gpu_devices=(0, 2, 3))
        partial = dataclasses.replace(cluster, workers=(w0,))
        gres = render_gres_conf(partial)
        self.assertIn(f"Name=gpu Type={w0.gpu_model} File=/dev/nvidia[0-3]", gres)  # all GPUs stay gres
        self.assertIn("Name=shard Count=100 File=/dev/nvidia2", gres)
        self.assertNotIn("Name=shard Count=100 File=/dev/nvidia1", gres)
        self.assertIn(f"Gres=gpu:{w0.gpu_model}:4,shard:300", render_slurm_conf(partial))
        big = dataclasses.replace(cluster.workers[0], gpu_count=4, shards_per_gpu=200)
        bigc = dataclasses.replace(cluster, workers=(big,))
        self.assertIn(f"Gres=gpu:{big.gpu_model}:4,shard:800", render_slurm_conf(bigc))
        self.assertIn("Name=shard Count=200 File=/dev/nvidia3", render_gres_conf(bigc))
        self.assertEqual(big.total_shards, 800)
        with self.assertRaises(ValueError):
            dataclasses.replace(cluster.workers[0], shards_per_gpu=0)
        for bad in ((0, 4), (1, 1), ()):
            with self.assertRaises(ValueError):
                dataclasses.replace(cluster.workers[0], gpu_count=4, gpu_devices=bad)

        cgroup = render_cgroup_conf()
        self.assertIn("ConstrainDevices=yes", cgroup)

    def test_vram_alternatives_are_bracketed_when_combined_with_other_features(self) -> None:
        """Slurm reads & and | left to right, so an alternative list joined to another feature needs brackets."""
        fp = Fingerprint(project="p", model_size="m", env_backend="e", batch_or_train_ratio="1", dtype="bfloat16")
        sweep = SweepSpec(name="big", command="train.py", fingerprint=fp)
        self.assertEqual(resolve_slurm_constraints(sweep, min_vram_mb=20000), "bf16&(vram24|vram40|vram80)")
        fp32 = dataclasses.replace(fp, dtype="float32")
        self.assertEqual(resolve_slurm_constraints(dataclasses.replace(sweep, fingerprint=fp32), min_vram_mb=20000),
                         "vram24|vram40|vram80")

    def test_single_vm_init_local_generator(self) -> None:
        toml_text = detect_local_cluster_toml(
            cluster_name="workstation",
            hostname="gpu-box-01",
            cpus=16,
            total_mem_mb=32768,
            nvidia_smi_rows=[("NVIDIA GeForce RTX 4090", 24576, "8.9")],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "cluster.toml"
            p.write_text(toml_text, encoding="utf-8")
            cluster = ClusterConfig.from_toml(p)
            self.assertEqual(cluster.mainframe.hostname, "gpu-box-01")
            self.assertEqual(cluster.mainframe.control_addr, "127.0.0.1")
            self.assertEqual(len(cluster.workers), 1)
            self.assertEqual(cluster.workers[0].gpu_model, "rtx4090")
            self.assertIn("bf16", cluster.workers[0].features)
            self.assertIn("vram24", cluster.workers[0].features)
            gres = render_gres_conf(cluster)
            self.assertIn("File=/dev/nvidia0", gres)


if __name__ == "__main__":
    unittest.main()
