"""Distributed NVE MD through Dynamis' Simulator (velocity Verlet) with halo rebuilds (drift watchdog) and periodic
repartitions, stock vs fused (piecewise / whole-call) CUDA graphs.

    torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_md.py --model fused-graph --system ch4_2k_splited \
        --steps 1000 --rebalance 250 [--out x.npz]

Mirrors Simulator.run's loop (repartition every --rebalance steps, rebuild_halo when the drift watchdog trips) but logs
Etot = sum over ranks of (Epot + Ekin), the per-step wall time, the number of halo rebuilds / repartitions and (graph
mode) graph captures per rank. Velocities: Maxwell-Boltzmann at --temp K (default 298) per rank, replacing the file's
momenta. Ends with release_graphs + barrier + destroy_process_group.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def set_velocities(state, T, seed=1234):
    """Maxwell-Boltzmann velocities at T (A/fs) on this rank's atoms, zero net momentum (replaces the file's momenta)."""
    from dynamis_state import ATOMIC_MASSES
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2
    mi = state.local_molecular_info
    m = ATOMIC_MASSES.to(mi.atom_positions.device)[mi.atom_types.reshape(-1).long()].double()
    g = torch.Generator(device="cpu").manual_seed(seed)
    kT = 8.617333262e-5 * T * EV_PER_A_TO_AMU_A_PER_FS2
    v = torch.randn(m.shape[0], 3, generator=g, dtype=torch.float64).to(m.device) * (kT / m[:, None]).sqrt()
    v -= (m[:, None] * v).sum(0) / m.sum()
    mi.atom_velocities.copy_(v.to(mi.atom_velocities.dtype))


def kinetic_ev(state):
    from dynamis_state import ATOMIC_MASSES
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2
    mi = state.local_molecular_info
    m = ATOMIC_MASSES.to(mi.atom_positions.device)[mi.atom_types.reshape(-1).long()]
    return 0.5 * (m[:, None] * mi.atom_velocities.double() ** 2).sum() / EV_PER_A_TO_AMU_A_PER_FS2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--model", choices=("stock", "fused", "fused-graph"), default="fused-graph")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--rebalance", type=int, default=0, help="repartition every N steps (0 = never)")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--ghost-buffer", type=float, default=0.5,
                    help="SimulatorConfig.ghost_buffer_angstrom (drift watchdog threshold = buffer / 2)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--temp", type=float, default=298.0, help="initial Maxwell-Boltzmann temperature (K)")
    ap.add_argument("--exchanger", choices=("default", "gpudirect"), default="default",
                    help="default: UMAModel's choice (fused graph, W > 1: PaddedGPUDirectExchanger); gpudirect: GPUDirectExchanger")
    ap.add_argument("--skin", type=float, default=0.0, help="UMAModel(skin=...): Verlet skin (A), whole-call graph only")
    ap.add_argument("--graph-edge-pad", type=float, default=1.01, help="UMAModel(graph_edge_pad=...)")
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../experiments/exp_datasets/baselines")),
                    help="directory of <system>.xyz (default $DYNAMIS_DATA_DIR or experiments/exp_datasets/baselines)")
    ap.add_argument("--halo-log", default=None, help="npz: per-rank halo stats at every rebuild + per-step E/N")
    args = ap.parse_args()

    import torch.distributed as dist
    from dynamis import Simulator, SimulatorConfig
    from dynamis_state import TorchDistEnv
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as K
    from fairchem.core.units.mlip_unit import InferenceSettings
    from dist_bench import lattice_side

    xyz = args.system if args.system.endswith(".xyz") else os.path.join(args.data_dir, args.system + ".xyz")
    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W = de.global_rank, de.world_size
    torch.backends.cuda.matmul.allow_tf32 = True
    settings = InferenceSettings(tf32=True, merge_mole=True, compile=True, activation_checkpointing=False,
                                 external_graph_gen=True)
    fused = args.model != "stock"
    # exchanger=None -> UMAModel's default (graph, W > 1: PaddedGPUDirect, piecewise graphs; else GPUDirect)
    from dynamis_model.comm.exchanger import GPUDirectExchanger
    ex = {"gpudirect": GPUDirectExchanger, "default": None}[args.exchanger]
    model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings, exchanger=ex,
                     fused=fused, fused_graph=args.model == "fused-graph",
                     skin=args.skin, graph_edge_pad=args.graph_edge_pad)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dist_md_{os.getpid()}")
    os.makedirs(out_dir, exist_ok=True)
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=args.dt, total_steps=args.steps, side_length_angstrom=lattice_side(xyz),
                          cutoff_angstrom=6.0, partition_algorithm="sfc_morton", edge_weighted_partition=True,
                          rebalance_interval=args.rebalance, traj_interval=0, log_interval=0,
                          enable_drift_watchdog=True, output_dir=out_dir, backend="nccl",
                          ghost_buffer_angstrom=args.ghost_buffer)
    sim = Simulator(model, Verlet(dt=args.dt), de, cfg, tde.device)

    ib_ms = []
    _ib = model.initialize_buffers

    def timed_ib(*a, **k):          # exchanger re-setup share of a halo rebuild / repartition
        torch.cuda.synchronize()
        t_ = time.perf_counter()
        r_ = _ib(*a, **k)
        torch.cuda.synchronize()
        ib_ms.append((time.perf_counter() - t_) * 1e3)
        return r_
    model.initialize_buffers = timed_ib
    # --- halo-size instrumentation partition sizes at every initialize_buffers + per-step E/N_full
    halo_sets, step_EN = [], []
    _ib2 = model.initialize_buffers

    def logged_ib(partition_info, *a, **k):
        nl = len(partition_info.partition_indices)
        so = partition_info.send_offsets.cpu().long()
        ro = partition_info.recv_offsets.cpu().long()
        halo_sets.append(dict(step=len(step_EN), n_local=nl, n_ghost=int(ro[-1]), send=(so[1:] - so[:-1]).tolist(),
                              recv=(ro[1:] - ro[:-1]).tolist()))
        return _ib2(partition_info, *a, **k)
    model.initialize_buffers = logged_ib
    from dynamis_model.nnp.uma_fused import graphed_predict as _gpm
    _gcall = _gpm.GraphedPredict.__call__
    _cur = {}

    def logged_call(self_, data):
        _cur["E"], _cur["N"] = int(data.edge_index.shape[1]), int(data.pos.shape[0])
        try:
            _cur["nl"] = int(data["num_local"])
        except Exception:
            _cur["nl"] = -1
        return _gcall(self_, data)
    _gpm.GraphedPredict.__call__ = logged_call
    # round 5: per re-capture diagnostics (step, ms, realloc flag) to explain one-off slow steps
    recap_log = []
    _grecap = _gpm.GraphedPredict._recapture

    def logged_recapture(self_, *a, **k):
        rl = bool(getattr(self_, "_realloc", False))
        t_ = time.perf_counter()
        out_ = _grecap(self_, *a, **k)
        torch.cuda.synchronize()
        recap_log.append((len(step_EN), round((time.perf_counter() - t_) * 1e3, 1), rl))
        return out_
    _gpm.GraphedPredict._recapture = logged_recapture
    sim.setup(xyz)
    set_velocities(sim.state._state, args.temp, seed=1234 + rank)
    rows, times, events = [], [], []
    t_first = time.time()
    for step in range(args.steps):
        t0 = time.perf_counter()
        if step > 0 and sim.should_rebalance(step):
            sim.sync_and_repartition()
            torch.cuda.synchronize()
            events.append((step, "repartition", round((time.perf_counter() - t0) * 1e3, 1)))
        elif step > 0 and sim.drift_watchdog_tripped():
            sim.rebuild_halo()
            torch.cuda.synchronize()
            events.append((step, "halo", round((time.perf_counter() - t0) * 1e3, 1)))
        epot, _ = sim.step(args.dt)
        step_EN.append((_cur.get("E", -1), _cur.get("N", -1), _cur.get("nl", -1)))
        if step % args.log_every == 0 or step == args.steps - 1:
            st = sim.state._state
            v = torch.stack([epot.double().sum() / K, kinetic_ev(st).double(),
                             torch.tensor(float(st.local_molecular_info.num_atoms), device=epot.device,
                                          dtype=torch.float64)])
            dist.all_reduce(v)
            rows.append((step, float(v[0]), float(v[1]), float(v[0] + v[1]), float(v[2])))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
        if step == 0 and rank == 0:
            print(f"first step (incl. compile / capture) {time.time() - t_first:.1f} s", flush=True)
        if rank == 0 and step % 250 == 0:
            print(f"step {step}: Epot {rows[-1][1]:.4f} Ekin {rows[-1][2]:.4f} Etot {rows[-1][3]:.6f} eV "
                  f"N {rows[-1][4]:.0f} step {times[-1]:.2f} ms", flush=True)
    r, t = np.array(rows), np.array(times)
    s, etot = r[:, 0], r[:, 3]
    N = int(r[0, 4])
    slope = np.polyfit(s, etot, 1)[0]
    resid = etot - np.polyval(np.polyfit(s, etot, 1), s)
    gp = getattr(model, "_graphed", None)
    ev_ms = [e[2] for e in events]
    ev_step = [t[e[0]] for e in events]
    info = (f"[rank {rank}] {len(events)} events (first 6: {events[:6]}); rebuild/repartition ms median "
            f"{np.median(ev_ms) if ev_ms else 0:.1f}, whole step incl. it median {np.median(ev_step) if ev_step else 0:.1f}, of which initialize_buffers median "
            f"{np.median(ib_ms) if ib_ms else 0:.1f}; captures {getattr(gp, 'ncapture', None)} E_cap {getattr(gp, 'E_cap', None)} "
            f"step ms median {np.median(t[20:]):.2f} p99 {np.percentile(t[20:], 99):.2f} max {t[20:].max():.1f}; "
            f"re-captures (step, ms, realloc): {recap_log}")
    allinfo = [None] * W
    dist.all_gather_object(allinfo, info)
    if rank == 0:
        print(f"== NVE W={W} {args.model} {args.system} N={N} dt={args.dt} fs steps={args.steps} rebalance {args.rebalance} "
              f"ghost buffer {args.ghost_buffer} A; total wall {t.sum() / 1e3:.2f} s, mean step (steps 1+) {t[1:].mean():.2f} ms")
        print(f"Etot(0) {etot[0]:.6f} eV  Etot(end) {etot[-1]:.6f}  drift end-start {etot[-1] - etot[0]:.4e} eV  "
              f"slope {slope * 1000:.4e} eV/1000 steps  std {etot.std():.4e} (detrended {resid.std():.4e})  "
              f"max-min {etot.max() - etot.min():.4e};  N constant {bool((r[:, 4] == N).all())}")
        for l_ in allinfo:
            print(l_)
        slow = np.nonzero(t[20:] > 2 * np.median(t[20:]))[0] + 20
        print(f"steps slower than 2x median: {len(slow)} at {slow[:30].tolist()}")
        if args.out:
            np.savez(args.out, rows=r, times=t)
    if args.halo_log:
        import json
        np.savez(args.halo_log.replace(".npz", f"_r{rank}.npz"), step_EN=np.array(step_EN),
                 halo=json.dumps(halo_sets), events=json.dumps(events))
    t_ = time.time()
    model.release_graphs()
    dist.barrier()
    dist.destroy_process_group()
    print(f"[rank {rank}] clean exit {time.time() - t_:.2f} s", flush=True)


if __name__ == "__main__":
    main()
