"""End-to-end MD step benchmark for A/B comparisons of Simulator + a real model.

Drives the same calls as Simulator.run() (drift check, scheduled repartition, halo rebuild,
step), but synchronizes after every step so each step gets its own wall time. Rebuild and
repartition steps are reported separately from plain steps: a few 100 ms outliers otherwise
dominate a mean over short windows.

    torchrun --standalone --nproc_per_node=2 benchmarks/bench_md_ab.py \
        --model orb --xyz /projects/bcpt/distnnp/data/ch4_o2/ch4_63999_splited.xyz --tag base

Prints one JSON line on rank 0 (and appends it to --out if given):
  setup_s            Simulator.setup() wall time
  setup_mem_mb       memory_allocated() right after setup (persistent state)
  setup_peak_mb      max_memory_allocated() during setup
  step_ms            plain steps (no rebuild/repartition): mean, median, trimmed mean, p10, p90
  rebuild_ms         steps preceded by a drift-triggered halo rebuild: mean and count
  repart_ms          steps preceded by a scheduled repartition (repartition + step): mean and count
  run_peak_mb        max_memory_allocated() over the timed window
"""

import argparse
import json
import statistics as st
import time

import torch
import torch.distributed as dist

from dynamis import Simulator, SimulatorConfig
from dynamis_integrator import Verlet
from dynamis_state import TorchDistEnv, TrajectoryReader


def build_model(args, device):
    if args.model == "uma":
        from dynamis_model.nnp import UMAModel

        return UMAModel(
            args.uma_model,
            dataset=args.uma_task,
            device=device.type,
            inference_settings=args.uma_settings,
            fused=args.uma_fused,
            fused_graph=args.uma_fused,
        )
    from dynamis_model.nnp.orb import ORBModel

    kwargs = {}
    if args.orb_chunk is not None:
        kwargs["edge_chunk_size"] = args.orb_chunk if args.orb_chunk > 0 else None
    return ORBModel(args.orb_model, precision="float32-high", device=device.type, **kwargs)


def sync():
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()


def stats(xs):
    if not xs:
        return None
    s = sorted(xs)
    k = len(s) // 10
    trimmed = s[k : len(s) - k] or s
    return {
        "n": len(s),
        "mean": round(st.fmean(s), 3),
        "median": round(st.median(s), 3),
        "trim10": round(st.fmean(trimmed), 3),
        "p10": round(s[len(s) // 10], 3),
        "p90": round(s[min(len(s) - 1, (9 * len(s)) // 10)], 3),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["uma", "orb"], required=True)
    p.add_argument("--xyz", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--out", default=None, help="append the JSON result line here")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--rebalance-interval", type=int, default=100)
    p.add_argument("--no-edge-weighted", action="store_true")
    p.add_argument("--dt-fs", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=300.0)
    p.add_argument("--orb-model", default="orb_v3_direct_20_omat")
    p.add_argument("--orb-chunk", type=int, default=None, help="None = ORBModel default, 0 = unchunked")
    p.add_argument("--uma-model", default="uma-s-1p2")
    p.add_argument("--uma-task", default="omol")
    p.add_argument("--uma-settings", default="default")
    p.add_argument("--uma-fused", action="store_true")
    args = p.parse_args()

    env = TorchDistEnv(is_distributed=True)
    dist_env, device = env.dist_env, env.device
    rank0 = dist_env.global_rank == 0

    mol, cell, _ = TrajectoryReader.read(args.xyz)
    side = float(cell[0, 0])
    assert torch.allclose(cell, torch.eye(3) * side), "Simulator only supports cubic boxes"
    # The xyz momenta are not in Dynamis units; sample at --temperature instead.
    mol.atom_velocities = torch.zeros_like(mol.atom_velocities)
    n_atoms = int(mol.num_atoms)

    config = SimulatorConfig(
        initial_temperature_K=args.temperature,
        velocity_seed=0,
        timestep_fs=args.dt_fs,
        total_steps=args.warmup + args.steps,
        side_length_angstrom=side,
        cutoff_angstrom=6.0,
        partition_algorithm="sfc_morton",
        edge_weighted_partition=not args.no_edge_weighted,
        rebalance_interval=args.rebalance_interval,
        traj_interval=0,
        output_dir="/tmp/dynamis_bench_md_ab",
        backend="nccl",
    )
    model = build_model(args, device)
    sim = Simulator(model, Verlet(dt=args.dt_fs), dist_env, config, device)
    torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    sim.setup(mol)
    sync()
    setup_s = time.perf_counter() - t0
    setup_mem = torch.cuda.memory_allocated() / 2**20
    setup_peak = torch.cuda.max_memory_allocated() / 2**20

    plain, rebuild, repart = [], [], []
    total = args.warmup + args.steps
    for i in range(total):
        if i == args.warmup:
            sync()
            torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        tripped = i > 0 and sim.drift_watchdog_tripped()
        rebalance = i > 0 and sim.should_rebalance(i)
        if rebalance:
            sim.sync_and_repartition()
        elif tripped:
            sim.drift_rebuild_steps.append(i)
            sim.rebuild_halo()
        sim.step(config.timestep_fs)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t) * 1e3
        if i < args.warmup:
            continue
        (repart if rebalance else rebuild if tripped else plain).append(ms)
    sync()
    run_peak = torch.cuda.max_memory_allocated() / 2**20

    # Every rank's numbers: rank skew is part of what is measured.
    local = {
        "setup_mem_mb": round(setup_mem, 1),
        "setup_peak_mb": round(setup_peak, 1),
        "run_peak_mb": round(run_peak, 1),
        "n_local": int(sim.state.local_state.num_atoms),
    }
    gathered = [None] * dist_env.world_size
    dist.all_gather_object(gathered, local)
    if rank0:
        res = {
            "tag": args.tag,
            "model": args.model if args.model == "uma" else args.orb_model,
            "xyz": args.xyz.rsplit("/", 1)[-1],
            "n_atoms": n_atoms,
            "world": dist_env.world_size,
            "setup_s": round(setup_s, 3),
            "step_ms": stats(plain),
            "rebuild_ms": stats(rebuild),
            "repart_ms": stats(repart),
            "drift_breaches": len(sim.drift_breach_steps),
            "ranks": gathered,
        }
        line = json.dumps(res)
        print(line, flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(line + "\n")
    sim.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
