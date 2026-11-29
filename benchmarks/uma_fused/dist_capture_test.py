"""Can the per-layer halo exchange live inside a CUDA graph? Demonstrates why a whole-call graph is unsafe with
GPUDirectExchanger at W > 1 (the reason for the piecewise graphs, docs/uma_fused/README.md section 3).

    torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_capture_test.py [--system ch4_2k_splited]

GPUDirectExchanger (CUDA-IPC push + cuStreamWriteValue32/WaitValue32 generation counter): capture one forward
push in a CUDA graph on every rank, replay it with new inputs while the LAST rank is delayed inside the graph
(torch.cuda._sleep before its push) and compare the ghost rows against an eager push of the same input.
The generation number is a host-side counter frozen into the captured mem-op nodes -> from the 2nd replay on,
the wait is already satisfied and the reader can see stale ghost rows.
"""
import argparse
import os

import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--replays", type=int, default=6)
    ap.add_argument("--sleep", type=int, default=200_000_000, help="cycles the last rank sleeps inside the graph")
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../experiments/exp_datasets/baselines")),
                    help="directory of <system>.xyz (default $DYNAMIS_DATA_DIR or experiments/exp_datasets/baselines)")
    args = ap.parse_args()
    from dynamis import Simulator, SimulatorConfig
    from dynamis_state import TorchDistEnv
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.comm.exchanger import GPUDirectExchanger
    import importlib.util
    spec = importlib.util.spec_from_file_location("db", os.path.join(os.path.dirname(__file__), "dist_bench.py"))
    db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(db)

    xyz = args.system if args.system.endswith(".xyz") else os.path.join(args.data_dir, args.system + ".xyz")
    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W = de.global_rank, de.world_size
    dev = tde.device
    model = UMAModel("uma-s-1p2", dataset="omol", device=dev.type)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dist_cap_{os.getpid()}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=0.5, total_steps=1, side_length_angstrom=db.lattice_side(xyz), cutoff_angstrom=6.0,
                          partition_algorithm="sfc_morton", rebalance_interval=0, traj_interval=0,
                          enable_drift_watchdog=False, output_dir=out_dir)
    sim = Simulator(model, Verlet(dt=0.5), de, cfg, dev)
    sim.setup(xyz)
    pinfo = sim.state.local_partition_info
    n_local = sim.state.local_state.num_atoms
    F = 1152   # one layer's feature width (9 * 128)
    gen = torch.Generator(device=dev).manual_seed(rank)
    base = torch.randn(n_local, F, device=dev, generator=gen)
    last = rank == W - 1

    def run(name, push):
        static_in = base.clone()
        ref0 = push(static_in).clone()     # eager warm-up (also sets up IPC lazily)
        torch.cuda.synchronize()
        dist.barrier()
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.cuda.graph(g):
                if last:
                    torch.cuda._sleep(args.sleep)
                out = push(static_in)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        dist.barrier()
        bad = []
        for k in range(args.replays):
            static_in.copy_(base + (k + 1))
            torch.cuda.synchronize()
            dist.barrier()
            g.replay()
            got = out.clone()
            torch.cuda.synchronize()
            dist.barrier()
            ref = push(base + (k + 1)).clone()   # eager, correct sync
            torch.cuda.synchronize()
            dist.barrier()
            ghost_err = (got[n_local:] - ref[n_local:]).abs().max().item() if got.shape[0] > n_local else 0.0
            bad.append(ghost_err)
        errs = [None] * W
        dist.all_gather_object(errs, bad)
        if rank == 0:
            for r in range(W):
                print(f"{name}: rank {r} max |ghost(replay) - ghost(eager)| per replay: "
                      + " ".join(f"{e:.3g}" for e in errs[r]))

    ex = GPUDirectExchanger()
    ex.setup_exchanger(F, pinfo, dev)
    run("GPUDirect (IPC + stream mem-op generation counter)", lambda x: ex.feature_push_impl(x, pinfo))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
