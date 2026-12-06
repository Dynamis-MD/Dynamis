"""Halo-exchange microbenchmark: GPUDirectExchanger (IPC / Fabric one-sided push) on a real partition.

    torchrun --standalone --nproc_per_node=4 benchmarks/comm/bench_push.py --system ch4_16k_mixed \
        [--data-dir DIR] [--feature-dims 1,3,128,1152] [--iters 200] [--partition sfc_morton]

The partition and halo maps come from Simulator.setup on the given system (cheap LJ model, same SimulatorConfig as
benchmarks/uma_fused/dist_bench.py: cutoff 6 A, sfc_morton, edge-weighted), so the halo sizes are those of the UMA runs.
A fresh GPUDirectExchanger(max_feature_dim=max F) is set up on that partition and timed per feature width F:

  aligned   every push starts after a host sync + barrier on all ranks: latency of one push when nobody is late
            (copy-in, push kernel, counter write, waits on all peers, clone). F=1 ~ the sync cost alone.
  stream    back-to-back pushes, no barrier: steady-state time per push (what a layer loop sees)
  host      CPU wall time per push call when the GPU is not the bottleneck (Python + C++ launch path)
  bwd       feature_push_backward (gather ghost grads, push, index_add_), back-to-back
  kernels   torch.profiler over aligned pushes: device time per call of each kernel (push kernel, copies,
            index_add) -> what part of a push is data movement and what is waiting

Per rank it prints n_local, n_ghost, total_send, number of peers it sends to / receives from, and bytes per push.
"""

import argparse
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist


def lattice_side(xyz):
    with open(xyz) as f:
        f.readline()
        hdr = f.readline()
    import re
    m = re.search(r'Lattice="([^"]+)"', hdr)
    v = [float(x) for x in m.group(1).split()]
    return v[0]


def ev_time(fn, iters, aligned):
    """Median / p10 / p90 ms per call measured with CUDA events."""
    out = []
    if not aligned:
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record(); torch.cuda.synchronize()
        return s.elapsed_time(e) / iters, None, None
    for _ in range(iters):
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record()
        torch.cuda.synchronize()
        out.append(s.elapsed_time(e))
    out.sort()
    return statistics.median(out), out[len(out) // 10], out[(9 * len(out)) // 10]


def host_time(fn, iters):
    """CPU wall time per call (us) of back-to-back calls; GPU work queues up, so this is the launch-path cost."""
    torch.cuda.synchronize(); dist.barrier()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    torch.cuda.synchronize()
    return (t1 - t0) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_16k_mixed")
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR"),
                    help="directory with <system>.xyz (default: $DYNAMIS_DATA_DIR)")
    ap.add_argument("--feature-dims", default="1,3,128,1152")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--partition", default="sfc_morton")
    ap.add_argument("--no-kernels", action="store_true", help="skip the torch.profiler kernel breakdown")
    args = ap.parse_args()
    if not args.data_dir and not args.system.endswith(".xyz"):
        ap.error("--data-dir (or $DYNAMIS_DATA_DIR) is required")

    from dynamis import Simulator, SimulatorConfig
    from dynamis_state import TorchDistEnv
    from dynamis_integrator import Verlet
    from dynamis_model.empirical.lj_potential_model import LennardJonesPotentialModel
    from dynamis_model.comm.exchanger import GPUDirectExchanger

    xyz = args.system if args.system.endswith(".xyz") else os.path.join(args.data_dir, args.system + ".xyz")
    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W = de.global_rank, de.world_size
    dev = tde.device
    ones = torch.ones(100, dtype=torch.float32, device=dev)
    lj = LennardJonesPotentialModel(ones, ones)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"bench_push_{os.getpid()}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=0.5, total_steps=1, side_length_angstrom=lattice_side(xyz),
                          cutoff_angstrom=6.0, partition_algorithm=args.partition, edge_weighted_partition=True,
                          rebalance_interval=0, traj_interval=0, enable_drift_watchdog=False, output_dir=out_dir,
                          backend="nccl")
    sim = Simulator(lj, Verlet(dt=0.5), de, cfg, dev)
    sim.setup(xyz)
    info = sim.state.local_partition_info

    so = info.send_offsets.cpu().tolist()
    ro = info.recv_offsets.cpu().tolist()
    n_local = int(info.partition_indices.numel())
    n_ghost, n_send = ro[-1], so[-1]
    peers_s = sum(1 for r in range(W) if so[r + 1] > so[r])
    peers_r = sum(1 for r in range(W) if ro[r + 1] > ro[r])
    Fs = [int(x) for x in args.feature_dims.split(",")]

    ex = GPUDirectExchanger(max_feature_dim=max(Fs))
    ex.setup_exchanger(max(Fs), info, dev)

    lines = [f"rank {rank}/{W} {os.uname().nodename} gpu {torch.cuda.current_device()}  n_local {n_local}  n_ghost {n_ghost}  "
             f"total_send {n_send}  send_peers {peers_s}  recv_peers {peers_r}  fabric {ex.exchanger.use_fabric()}"]
    for F in Fs:
        x = torch.randn(n_local, F, device=dev)
        g = torch.randn(n_local + n_ghost, F, device=dev)
        fwd = lambda: ex.feature_push_forward(x, info)
        bwd = lambda: ex.feature_push_backward(g, x.shape, info)
        for _ in range(args.warmup):
            fwd(); bwd()
        torch.cuda.synchronize()
        a_med, a_p10, a_p90 = ev_time(fwd, args.iters, aligned=True)
        s_ms, _, _ = ev_time(fwd, args.iters, aligned=False)
        h_us = host_time(fwd, args.iters)
        b_ms, _, _ = ev_time(bwd, args.iters, aligned=False)
        mb = n_send * F * 4 / 1e6
        lines.append(f"  F={F:5d}  send {mb:8.3f} MB | aligned {a_med * 1e3:8.1f} us (p10 {a_p10 * 1e3:.1f}, p90 {a_p90 * 1e3:.1f}) | "
                     f"stream {s_ms * 1e3:8.1f} us -> {mb / s_ms:7.1f} GB/s | host {h_us:6.1f} us | bwd {b_ms * 1e3:8.1f} us")

        if not args.no_kernels:
            from torch.profiler import profile, ProfilerActivity
            n = 20
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for _ in range(n):
                    torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()
                    fwd()
                torch.cuda.synchronize()
            per = {}
            for e in prof.key_averages():
                if e.device_time_total > 0 and "nccl" not in e.key.lower():
                    per[e.key] = e.device_time_total / n
            top = sorted(per.items(), key=lambda kv: -kv[1])[:5]
            lines.append("      kernels/push: " + "; ".join(f"{k[:48]} {v:.1f} us" for k, v in top))

    for r in range(W):
        if r == rank:
            print("\n".join(lines), flush=True)
        dist.barrier()
    ex.teardown()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
