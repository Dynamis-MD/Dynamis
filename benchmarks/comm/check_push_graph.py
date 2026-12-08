"""Multi-rank check of the replay-safe halo push (FeatureExchanger *_dev, device-side generation + halo state).

    torchrun --standalone --nproc_per_node=4 benchmarks/comm/check_push_graph.py [--system ch4_16k_mixed] [--F 128]

Real partition from Simulator.setup (as bench_push.py). Two exchangers on the same halo: REF = legacy host-counter
path (DYNAMIS_PUSH_SYNC=host at construction), DEV = PaddedGPUDirectExchanger on the device path. Features are
integer-valued floats (global atom id + a per-call / per-column offset), so every result is exact.

  1. eager DEV forward / backward == REF (ghost rows, padding rows = row 0, gradient sums incl. atoms sent to
     several peers)
  2. one CUDA graph holding [fwd push -> x * 2 + 1 -> bwd push], captured once, replayed --replays times with new
     input values each time (and an eager REF + DEV push in between some replays, so the generations interleave):
     every replay == REF on the same input -> the generation / slot / waits are live, not frozen
  3. halo rebuild without re-capture: both exchangers re-set up on a re-partitioned halo of the same system (other
     partitioner seed via positions jitter -> other ghosts, same row capacity if it fits), the SAME graph replayed
     again == REF (DevPushMeta refreshed in place). Skipped (reported) when the new halo needs another n_full.
  3b. persistent slots (PaddedGPUDirectExchanger.persistent_slots): push k received straight into slot k == REF, an
     earlier slot stays intact when a later one is pushed, and a slot keeps its address from call to call.
  4. timing: graph replay of [fwd + bwd] vs the same eager on DEV and on REF.
Prints PASS / FAIL per rank.
"""
import argparse
import os
import time

import torch
import torch.distributed as dist


def lattice_side(xyz):
    import re
    with open(xyz) as f:
        f.readline()
        hdr = f.readline()
    return float(re.search(r'Lattice="([^"]+)"', hdr).group(1).split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_16k_mixed")
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR"),
                    help="directory with <system>.xyz (default: $DYNAMIS_DATA_DIR)")
    ap.add_argument("--F", type=int, default=128)
    ap.add_argument("--replays", type=int, default=50)
    args = ap.parse_args()
    if not args.data_dir and not args.system.endswith(".xyz"):
        ap.error("--data-dir (or $DYNAMIS_DATA_DIR) is required")

    from dynamis import Simulator, SimulatorConfig
    from dynamis_state import TorchDistEnv
    from dynamis_integrator import Verlet
    from dynamis_model.empirical.lj_potential_model import LennardJonesPotentialModel
    from dynamis_model.comm.exchanger import GPUDirectExchanger, PaddedGPUDirectExchanger

    xyz = os.path.join(args.data_dir, args.system + ".xyz")
    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W, dev = de.global_rank, de.world_size, tde.device
    ones = torch.ones(100, dtype=torch.float32, device=dev)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"test_push_graph_{os.getpid()}")
    os.makedirs(out_dir, exist_ok=True)

    def make_sim(part):
        cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=0.5, total_steps=1,
                              side_length_angstrom=lattice_side(xyz), cutoff_angstrom=6.0, partition_algorithm=part,
                              edge_weighted_partition=True, rebalance_interval=0, traj_interval=0,
                              enable_drift_watchdog=False, output_dir=out_dir, backend="nccl")
        sim = Simulator(LennardJonesPotentialModel(ones, ones), Verlet(dt=0.5), de, cfg, dev)
        sim.setup(xyz)
        return sim

    sim = make_sim("sfc_morton")
    info = sim.state.local_partition_info
    F = args.F

    os.environ["DYNAMIS_PUSH_SYNC"] = "host"
    ref = GPUDirectExchanger(max_feature_dim=F)
    ref.setup_exchanger(F, info, dev)
    os.environ.pop("DYNAMIS_PUSH_SYNC")
    dx = PaddedGPUDirectExchanger(max_feature_dim=F)
    dx.setup_exchanger(F, info, dev)
    assert not ref.exchanger.replay_safe() and dx.replay_safe, (ref.exchanger.replay_safe(), dx.replay_safe)

    fails = []

    def check(name, a, b):
        if a.shape != b.shape or not torch.equal(a, b):
            d = (a - b).abs().max().item() if a.shape == b.shape else float("nan")
            fails.append(f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)} max|diff| {d}")

    def inputs(k, n_local, gid):
        col = torch.arange(F, device=dev, dtype=torch.float32)
        x = gid[:, None] + ((k * 7 + col[None, :]) % 13) * 1e5
        return x.contiguous()

    def ref_fwd_bwd(x, n_full):
        y = ref.feature_push_forward(x, info)                     # [n_local + n_ghost, F]
        n_real = y.shape[0]
        y_pad = torch.cat([y, y[:1].expand(n_full - n_real, F)]) if n_full > n_real else y
        g = (y_pad * 2 + 1)[:n_real].contiguous()                  # pad rows' gradient dropped (Padded semantics)
        return y_pad, ref.feature_push_backward(g, x.shape, info)

    def dev_fwd_bwd(x):
        y = dx.feature_push_forward(x, info)
        return y, dx.feature_push_backward((y * 2 + 1).contiguous(), x.shape, info)

    def run_phase(tag, graph, sx, sy, sg):
        n_local = int(info.partition_indices.numel())
        gid = info.partition_indices.to(dev).float()
        # 1. eager
        for k in range(3):
            x = inputs(k, n_local, gid)
            ry, rg = ref_fwd_bwd(x, dx.n_full)
            dy, dg = dev_fwd_bwd(x)
            check(f"{tag} eager fwd k={k}", dy, ry)
            check(f"{tag} eager bwd k={k}", dg, rg)
        # 2. graph replays (interleaved with eager pushes on both exchangers)
        for k in range(args.replays):
            x = inputs(100 + k, n_local, gid)
            sx.copy_(x)
            graph.replay()
            ry, rg = ref_fwd_bwd(x, dx.n_full)
            check(f"{tag} replay fwd k={k}", sy, ry)
            check(f"{tag} replay bwd k={k}", sg, rg)
            if k % 7 == 3:
                dev_fwd_bwd(x)                                        # extra eager DEV generation in between

    # capture once
    n_local = int(info.partition_indices.numel())
    sx = torch.zeros(n_local, F, device=dev)
    for _ in range(2):          # warm-up on a side stream (allocations, flag wiring)
        dev_fwd_bwd(sx)
    torch.cuda.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        graph.capture_begin()
        sy, sg = dev_fwd_bwd(sx)
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    dist.barrier()

    run_phase("halo0", graph, sx, sy, sg)
    n_full0 = dx.n_full

    # 3. halo rebuild (other partition), same graph
    sim2 = make_sim("sfc_hilbert")
    info2 = sim2.state.local_partition_info
    flag = torch.tensor([0 if int(info2.partition_indices.numel()) == n_local else 1], device=dev)
    dist.all_reduce(flag)
    ref.setup_exchanger(F, info2, dev)       # always: other halo (buffers may re-allocate, DevPushMeta refreshed)
    dx.setup_exchanger(F, info2, dev)
    same = int(flag) == 0
    if same:
        flag = torch.tensor([0 if dx.n_full == n_full0 else 1], device=dev)
        dist.all_reduce(flag)
        same = int(flag) == 0
    if same:
        info = info2
        run_phase("halo1", graph, sx, sy, sg)
        phase3 = "new halo, same graph"
    else:
        # other sizes on some rank: the graph cannot run on halo 1; back to halo 0 (2nd refresh) and replay
        ref.setup_exchanger(F, info, dev)
        dx.setup_exchanger(F, info, dev)
        assert dx.n_full == n_full0
        run_phase("halo0-again", graph, sx, sy, sg)
        phase3 = "halo1 had other sizes -> re-setup on halo 0, same graph"

    # 3b. persistent receive slots
    px = PaddedGPUDirectExchanger(max_feature_dim=F)
    px.persistent_slots = 2
    px.setup_exchanger(F, info, dev)
    gid = info.partition_indices.to(dev).float()
    ptrs = None
    for k in range(3):
        xs = [inputs(200 + 2 * k + j, n_local, gid) for j in range(2)]
        ys = [px.feature_push_forward(xs[j], info, j) for j in range(2)]
        for j in range(2):      # after both pushes: slot 0 must not have been touched by push 1
            ry = ref.feature_push_forward(xs[j], info)
            check(f"slot {j} fwd k={k}", ys[j][:ry.shape[0]], ry)
            if ys[j].shape[0] != px.n_full:
                fails.append(f"slot {j}: {ys[j].shape[0]} rows, n_full {px.n_full}")
        if ptrs is not None and ptrs != [y.data_ptr() for y in ys]:
            fails.append("slot addresses changed between calls")
        ptrs = [y.data_ptr() for y in ys]
    if ptrs[0] == ptrs[1]:
        fails.append("slots 0 and 1 share an address")
    del ys
    px.reset_buffers()
    dist.barrier()

    # 4. timing
    def t(fn, n=200):
        for _ in range(10):
            fn()
        torch.cuda.synchronize(); dist.barrier(); torch.cuda.synchronize()
        a = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - a) / n * 1e6
    xg = inputs(0, n_local, info.partition_indices.to(dev).float())
    t_graph = t(graph.replay)
    t_dev = t(lambda: dev_fwd_bwd(xg))
    t_ref = t(lambda: ref_fwd_bwd(xg, dx.n_full))

    msg = (f"rank {rank}: n_local {n_local} n_full {n_full0} F {F} | phase3 {phase3} | fwd+bwd us: graph {t_graph:.1f} "
           f"dev-eager {t_dev:.1f} host-eager {t_ref:.1f} | " + ("PASS" if not fails else f"FAIL {len(fails)}: " +
                                                                   "; ".join(fails[:4])))
    for r in range(W):
        if r == rank:
            print(msg, flush=True)
        dist.barrier()
    del graph
    dx.reset_buffers(); ref.reset_buffers()
    dist.barrier()


if __name__ == "__main__":
    main()
