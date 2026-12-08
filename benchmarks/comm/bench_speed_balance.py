"""Speed-aware load balancing, end to end: Verlet MD of fused UMA-s (whole-call CUDA graph, skin list) with a
repartition every --interval steps, with or without SimulatorConfig.speed_balance.

    torchrun --nproc_per_node=4 benchmarks/comm/bench_speed_balance.py --data-dir DIR --system ch4_128k_mixed \\
        [--speed-balance] [--mode auto|on] [--no-compile]

Per window (the steps between two repartitions, minus the first --skip): median / mean / max ms per step, owned
atoms per rank, the first steps after the repartition, and the balancer's log (loads, imbalance, capacities).
A gain needs ranks of different speed (e.g. a node with a GPU that runs at a lower clock)."""
import argparse
import os
import statistics
import time

import torch


def lattice_side(xyz):
    with open(xyz) as f:
        f.readline()
        hdr = f.readline()
    return float(hdr.split('Lattice="')[1].split('"')[0].split()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR"))
    ap.add_argument("--system", default="ch4_16k_mixed")
    ap.add_argument("--interval", type=int, default=20, help="repartition every N steps")
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--skip", type=int, default=3, help="steps after a repartition left out of a window")
    ap.add_argument("--speed-balance", action="store_true")
    ap.add_argument("--mode", default="auto", choices=["auto", "on"])
    ap.add_argument("--skin", type=float, default=0.5)
    ap.add_argument("--no-compile", action="store_true", help="lean fused path (no torch.compile)")
    a = ap.parse_args()
    if not a.data_dir:
        ap.error("--data-dir (or DYNAMIS_DATA_DIR) is required")

    import torch.distributed as dist
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_state import Level, Timer, TorchDistEnv
    from fairchem.core.units.mlip_unit import InferenceSettings

    xyz = os.path.join(a.data_dir, a.system + ".xyz")
    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W = de.global_rank, de.world_size
    torch.backends.cuda.matmul.allow_tf32 = True
    settings = InferenceSettings(tf32=True, merge_mole=True, compile=not a.no_compile,
                                 activation_checkpointing=False, external_graph_gen=True)
    model = UMAModel("uma-s-1p2", dataset="omol", device=tde.device.type, inference_settings=settings,
                     fused=True, fused_graph=True, skin=a.skin)
    Timer.set_level(Level.Off)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"bench_sb_{os.getpid()}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = SimulatorConfig(
        initial_temperature_K=298.0, timestep_fs=0.5, total_steps=a.interval * a.windows,
        side_length_angstrom=lattice_side(xyz), cutoff_angstrom=6.0, partition_algorithm="sfc_morton",
        edge_weighted_partition=True, rebalance_interval=a.interval, traj_interval=0, log_interval=10**9,
        output_dir=out_dir, backend="nccl")
    if a.speed_balance:
        from dynamis.speed_balance import SpeedBalanceConfig
        cfg.speed_balance = SpeedBalanceConfig(mode=a.mode, skip_steps=a.skip)
    sim = Simulator(model, Verlet(dt=0.5), de, cfg, tde.device)
    sim.setup(xyz)

    times, owned = [], []
    step = sim.step

    def timed(dt=None):
        owned.append(int(sim.state.local_partition_info.partition_indices.numel()))
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = step(dt)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
        return r

    sim.step = timed
    t0 = time.perf_counter()
    sim.run()
    total_s = time.perf_counter() - t0

    allt, allo = [None] * W, [None] * W
    dist.all_gather_object(allt, times)
    dist.all_gather_object(allo, owned)
    if rank == 0:
        print(f"settings: W={W} system={a.system} compile={not a.no_compile} speed_balance={a.speed_balance} "
              f"mode={a.mode} interval={a.interval} windows={a.windows} run {total_s:.1f} s")
        # a step takes as long as its slowest rank (they synchronise in every layer)
        per_step = [max(allt[r][i] for r in range(W)) for i in range(len(times))]
        for k in range(a.windows):
            lo, hi = k * a.interval + a.skip, (k + 1) * a.interval
            w = per_step[lo:hi]
            print(f"window {k}: steps {lo}-{hi - 1}  ms/step median {statistics.median(w) * 1e3:7.2f}  "
                  f"mean {statistics.mean(w) * 1e3:7.2f}  max {max(w) * 1e3:7.2f}  owned "
                  + " ".join(f"{allo[r][lo]:6d}" for r in range(W)))
            print("    first steps after the repartition (s): "
                  + " ".join(f"{x:.3f}" for x in per_step[k * a.interval:lo]))
        for e in (sim.speed_balancer.log if getattr(sim, "speed_balancer", None) is not None else []):
            n1 = max(e["steps"] - 1, 1)
            print(f"  balance @ step {e['step']}: load ms/step " + " ".join(f"{b / n1:6.2f}" for b in e["load_ms"])
                  + f"  imbalance {e['imbalance'] * 100:5.1f}%  loss {e['loss'] * 100:5.2f}%  "
                  + f"step {e['step_ms']:.1f} ms  {e['state']}/{e['action']}"
                  + ("  limited" if e["limited"] else "") + "  cap " + " ".join(f"{c:.3f}" for c in e["capacity"]))
    sim.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
