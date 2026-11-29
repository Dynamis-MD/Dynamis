"""Micro-benchmark: repeated GPUDirectExchanger.setup_exchanger with changing halos.

Mimics MD halo rebuilds: every call gets a new random topology whose sizes jitter by
+-``--jitter`` around a base (n_local atoms per rank, ``--halo`` atoms sent to each
peer). Reports the per-call wall time (max over ranks) and how many calls reused the
transport. Compare ``--no-reuse`` (full teardown + handle exchange on
every call, the pre-reuse behaviour) with the default.

    torchrun --nproc-per-node 4 benchmarks/bench_exchanger_setup.py --n-local 512 --halo 300
"""

import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist
from dynamis_state import PartitionMessagePassingInfo
from dynamis_model.comm.exchanger import GPUDirectExchanger


def topology(seed, world_size, rank, n_local, halo, jitter, device):
    g = torch.Generator().manual_seed(seed)
    scale = [1.0 + jitter * (2 * float(torch.rand(1, generator=g)) - 1) for _ in range(world_size)]
    nl = [int(n_local * s) for s in scale]
    sends = {}
    for r in range(world_size):
        for c in range(world_size):
            k = 0 if r == c else min(nl[r], int(halo * scale[r] * (1 + 0.05 * float(torch.rand(1, generator=g)))))
            sends[(r, c)] = torch.randperm(nl[r], generator=g)[:k].sort().values
    so, ro, idx = [0], [0], []
    for c in range(world_size):
        idx.append(sends[(rank, c)])
        so.append(so[-1] + sends[(rank, c)].numel())
        ro.append(ro[-1] + sends[(c, rank)].numel())
    info = PartitionMessagePassingInfo()
    info.partition_indices = torch.arange(nl[rank], dtype=torch.int64, device=device)
    info.send_offsets = torch.tensor(so, dtype=torch.int64, device=device)
    info.send_local_indices = torch.cat(idx).to(device)
    info.recv_offsets = torch.tensor(ro, dtype=torch.int64, device=device)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-local", type=int, default=512)
    ap.add_argument("--halo", type=int, default=300)
    ap.add_argument("--jitter", type=float, default=0.05)
    ap.add_argument("--max-feature-dim", type=int, default=1152)
    ap.add_argument("--calls", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--no-reuse", action="store_true", help="GPUDirectExchanger(reuse=False): full setup on every call")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()

    ex = GPUDirectExchanger(max_feature_dim=args.max_feature_dim, reuse=not args.no_reuse)
    times = []
    for i in range(args.warmup + args.calls):
        info = topology(i, world, rank, args.n_local, args.halo, args.jitter, device)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        ex.setup_exchanger(args.max_feature_dim, info, device)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        # one push so the connection is exercised like in MD
        x = torch.randn(info.partition_indices.numel(), 128, device=device)
        ex.feature_push_forward(x, info)
        if i >= args.warmup:
            times.append(dt)
    t = torch.tensor(times, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    t = t.cpu().tolist()
    if rank == 0:
        reuse = int(not args.no_reuse)
        n_full = getattr(ex, "n_full_setups", None)
        n_reused = getattr(ex, "n_reused_setups", None)
        print(
            f"W={world} reuse={reuse} n_local={args.n_local} halo={args.halo} "
            f"maxF={args.max_feature_dim}: setup median {statistics.median(t) * 1e3:.3f} ms "
            f"mean {statistics.mean(t) * 1e3:.3f} ms p90 {sorted(t)[int(0.9 * len(t))] * 1e3:.3f} ms "
            f"(full={n_full} reused={n_reused} incl. warmup)"
        )
    ex.teardown()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
