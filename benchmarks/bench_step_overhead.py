"""Per-step framework overhead of Simulator, with the model replaced by a stub.

The stub does one GPUDirect halo push of the positions (so the drift watchdog rides on
a real IPC handshake), then busy-waits the GPU for --model-ms (standing in for the NNP's
kernels), and returns zero forces. Whatever the step costs beyond --model-ms is Dynamis
overhead: integrator, drift watchdog, halo exchange, host gaps the GPU cannot hide.

    torchrun --standalone --nproc_per_node=2 benchmarks/bench_step_overhead.py \
        --xyz /projects/bcpt/distnnp/data/CH4_11250/CH4_med_298.xyz

Reports (rank 0):
  steady   ms/step of Simulator.run() over --steps steps, minus --model-ms, and the
           number of drift-triggered halo rebuilds in that window
  host     host ms per step() call with the GPU already busy (launch overhead only; a
           host sync inside step() shows up as host time >= GPU time)
  rebuild  ms per Simulator.rebuild_halo() call (synchronized)
"""

import argparse
import json
import statistics as st
import time

import torch
import torch.distributed as dist

from dynamis import Simulator, SimulatorConfig
from dynamis_integrator import Verlet
from dynamis_model import DynamisModel
from dynamis_model.comm.exchanger import GPUDirectExchanger
from dynamis_state import TorchDistEnv, TrajectoryReader



class StubModel(DynamisModel):
    def __init__(self, gpu_ms: float, cycles_per_ms: float):
        super().__init__()
        self.cycles = int(gpu_ms * cycles_per_ms)
        self.exchanger = GPUDirectExchanger(max_feature_dim=3)

    @property
    def position_exchanger(self):
        return self.exchanger

    def initialize_buffers(self, partition_info, device) -> None:
        self.exchanger.setup_exchanger(feature_dim=3, partition_info=partition_info, device=device)

    def __call__(self, distributed_state, *args, **kwargs):
        pos = distributed_state.local_molecular_info.atom_positions
        with torch.no_grad():
            self.exchanger.push(pos, distributed_state)
        if self.cycles > 0:
            torch.cuda._sleep(self.cycles)
        return pos.new_zeros(()), torch.zeros_like(pos)


def cycles_per_ms() -> float:
    torch.cuda._sleep(1_000_000)  # warm up
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    torch.cuda._sleep(50_000_000)
    b.record()
    b.synchronize()
    return 50_000_000 / a.elapsed_time(b)


def sync_all():
    torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xyz", required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--model-ms", type=float, default=2.0)
    p.add_argument("--rebuilds", type=int, default=10, help="timed rebuild_halo() calls (W > 1)")
    p.add_argument("--no-watchdog", action="store_true")
    p.add_argument("--label", default="")
    p.add_argument("--sync-debug", action="store_true", help="report host syncs in one step(), then exit")
    args = p.parse_args()

    env = TorchDistEnv(is_distributed=True)
    dist_env, device = env.dist_env, env.device
    W, rank0 = dist_env.world_size, dist_env.global_rank == 0

    mol, cell, _ = TrajectoryReader.read(args.xyz)
    side = float(cell[0, 0])
    assert torch.allclose(cell, torch.eye(3) * side), "Simulator only supports cubic boxes"
    mol.atom_velocities = torch.zeros_like(mol.atom_velocities)

    cpm = cycles_per_ms()
    config = SimulatorConfig(
        initial_temperature_K=300.0,
        timestep_fs=0.5,
        total_steps=args.steps,
        side_length_angstrom=side,
        cutoff_angstrom=6.0,
        ghost_buffer_angstrom=0.5,
        partition_algorithm="sfc_morton",
        rebalance_interval=0,
        enable_drift_watchdog=not args.no_watchdog,
        traj_interval=0,
        log_interval=0,
        output_dir="/tmp/dynamis_bench_overhead",
    )
    model = StubModel(args.model_ms, cpm)
    sim = Simulator(model, Verlet(dt=0.5), dist_env, config, device)
    sim.setup(mol)
    n_atoms = int(sim.state.global_molecular_info.atom_types.shape[0])

    # Warm up (allocator, first-step force call, drift mode selection).
    for _ in range(args.warmup):
        sim.step(config.timestep_fs)
    sync_all()

    if args.sync_debug:
        import traceback, warnings

        def show(msg, cat, fname, lineno, file=None, line=None):
            if rank0:
                print(f"SYNC {msg}\n" + "".join(traceback.format_stack(limit=12)[:-2]), flush=True)

        warnings.showwarning = show
        torch.cuda.set_sync_debug_mode("warn")
        sim.step(config.timestep_fs)
        torch.cuda.set_sync_debug_mode(0)
        v = sim.state.vel.norm(dim=1)
        if rank0:
            print(f"|v| mean {v.mean().item():.4g} max {v.max().item():.4g} A/fs", flush=True)
        dist.barrier()
        dist.destroy_process_group()
        return

    # host: per-call host time of step() while the GPU is kept busy, so that only a sync
    # inside the call makes it wait. No halo rebuilds here (the flag is not read).
    host = []
    for _ in range(20):
        torch.cuda._sleep(int(50 * cpm))  # 50 ms of queued GPU work
        t0 = time.perf_counter()
        sim.step(config.timestep_fs)
        host.append((time.perf_counter() - t0) * 1e3)
        torch.cuda.synchronize()
    sync_all()

    rebuild = []
    if W > 1:
        for _ in range(args.rebuilds):
            sync_all()
            t0 = time.perf_counter()
            sim.rebuild_halo()
            torch.cuda.synchronize()
            rebuild.append((time.perf_counter() - t0) * 1e3)
        sync_all()

    # steady: the real driver loop (Simulator.run(): drift read, halo rebuilds, steps).
    # run() closes the timing registry, so it goes last and runs once.
    sim.drift_rebuild_steps.clear()
    sync_all()
    t0 = time.perf_counter()
    sim.run()
    sync_all()
    step_ms = (time.perf_counter() - t0) * 1e3 / args.steps

    if rank0:
        out = {
            "label": args.label,
            "atoms": n_atoms,
            "W": W,
            "watchdog": not args.no_watchdog,
            "model_ms": args.model_ms,
            "step_ms": round(step_ms, 4),
            "overhead_ms": round(step_ms - args.model_ms, 4),
            "rebuilds": len(sim.drift_rebuild_steps),
            "host_step_ms": round(st.median(host), 4),
            "rebuild_halo_ms": round(st.median(rebuild), 3) if rebuild else None,
        }
        print("RESULT " + json.dumps(out), flush=True)
    sim.close()
    model.exchanger.reset_buffers()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
