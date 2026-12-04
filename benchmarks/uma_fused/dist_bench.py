"""Distributed (domain-decomposed) UMA-s benchmark through Dynamis' Simulator + UMAModel.

    torchrun --nproc_per_node=W benchmarks/uma_fused/dist_bench.py --system ch4_2k_splited --dump out_W.npz
    torchrun --nproc_per_node=W benchmarks/uma_fused/dist_bench.py --system ch4_16k_mixed --fused --graph

Per rank: ms per model call (energy + forces incl. ghost-force push-back), time inside the halo
exchanges (forward per layer + backward + position/type pushes; includes waiting for slower peers),
N_local / N_ghost / E. Rank 0 gathers forces (eV/A, ordered by global vertex id) and the total energy
into --dump so W=2/3 can be compared against W=1 (compare with --compare a.npz b.npz).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch


def lattice_side(xyz):
    with open(xyz) as f:
        f.readline()
        hdr = f.readline()
    lat = hdr.split('Lattice="')[1].split('"')[0].split()
    a = float(lat[0])
    assert all(abs(float(lat[i]) - a) < 1e-9 for i in (4, 8)), "cubic cell expected"
    return a


def compare(a, b):
    A, B = np.load(a), np.load(b)
    assert np.array_equal(A["vid"], B["vid"])
    fa, fb = A["forces"].astype(np.float64), B["forces"].astype(np.float64)
    rel = np.linalg.norm(fa - fb) / np.linalg.norm(fb)
    print(f"{a} vs {b}: forces rel {rel:.3e}  max abs {np.abs(fa - fb).max():.3e} eV/A  "
          f"energy {float(A['energy']):.6f} vs {float(B['energy']):.6f} (diff {float(A['energy'] - B['energy']):.3e} eV)")


class ExTimer:
    """cuda-event timing of every exchanger push (forward and backward)."""

    def __init__(self):
        self.ev = []
        self.on = False
        self.it = 0

    def wrap(self, ex, tag):
        for meth in ("feature_push_impl", "feature_push_backward_impl"):
            orig = getattr(ex, meth)

            @torch.compiler.disable
            def w(*a, _o=orig, _t=f"{tag}.{'back' if 'backward' in meth else 'fwd'}", **k):
                if not self.on:
                    return _o(*a, **k)
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                r = _o(*a, **k)
                e.record()
                self.ev.append((self.it, _t, s, e))
                return r
            setattr(ex, meth, w)

    def summary(self, iters):
        torch.cuda.synchronize()
        per = {}
        for it, t, s, e in self.ev:
            per.setdefault(t, [0.0] * iters)[it] += s.elapsed_time(e)
        return {k: float(np.median(v)) for k, v in per.items()}, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_splited")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--settings", default="turbo", help="fairchem inference settings: turbo (tf32+compile) | tf32eager")
    ap.add_argument("--exchanger", default="gpudirect", choices=("gpudirect", "nccl", "default"),
                    help="default = UMAModel(exchanger=None): PaddedGPUDirect for --graph on several ranks, GPUDirect otherwise")
    ap.add_argument("--partition", default="sfc_morton")
    ap.add_argument("--dump", default=None)
    ap.add_argument("--fused", action="store_true", help="UMAModel(fused=True): fused edge blocks")
    ap.add_argument("--graph", action="store_true", help="--fused + whole-call CUDA graph (fused_graph=True)")
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--cprofile", action="store_true", help="rank 0: cProfile of iters calls (top cumulative)")
    ap.add_argument("--perturb", type=float, default=0.0,
                    help="after timing: 3 rounds of displacing every atom by sigma*N(0,1) (seeded per global vertex id, "
                         "halo kept), call the model twice per round; the dump then holds the forces of the last call")
    ap.add_argument("--static-topo", action="store_true",
                    help="timing only: after the warm-up, stop bumping the fused topology epoch (positions are static, so the "
                         "neighbour list is identical) -> no per-call GPU re-pack; measures the re-pack cost")
    ap.add_argument("--breakdown", action="store_true", help="extra loop: synced wall ms of radius graph / predict / backbone fwd")
    ap.add_argument("--recapture-test", action="store_true",
                    help="after timing: (A) contract rank 0's local atoms by 2 %% about their centroid (more edges on rank 0 "
                         "only -> per-rank E_cap overflow), 2 calls; (B) sim.rebuild_halo() (new ghosts, new exchanger "
                         "buffers), 2 calls; (C) sim.sync_and_repartition(), 2 calls. Prints per-rank graph captures; the "
                         "dump holds the last call")
    ap.add_argument("--timer", action="store_true",
                    help="keep Dynamis' Timer ON (Level.Basic) in graph mode (capture-aware FeaturePushToExchange)")
    ap.add_argument("--kprof", action="store_true",
                    help="torch.profiler (CUDA kernels, incl. graph-replayed ones) over 5 calls; per rank: top kernels + "
                         "time in NCCL / barrier kernels (= peer waits inside the graph)")
    ap.add_argument("--clean-exit", action="store_true",
                    help="end with model.release_graphs() + dist.barrier() + destroy_process_group() instead of os._exit")
    ap.add_argument("--no-release", action="store_true",
                    help="with --clean-exit: skip model.release_graphs() (shows the teardown hang with live graphs)")
    ap.add_argument("--skin", type=float, default=0.0, help="UMAModel(skin=...): Verlet skin (A), whole-call graph only")
    ap.add_argument("--graph-edge-pad", type=float, default=1.01, help="UMAModel(graph_edge_pad=...)")
    ap.add_argument("--delay-cycles", type=int, default=0,
                    help="delayed-peer probe (--graph, W > 1): the last rank sleeps this many GPU cycles before every "
                         "eager halo push of every replay; forces must equal an undelayed run bitwise")
    ap.add_argument("--kprof-top", type=int, default=12, help="--kprof: number of kernels listed")
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../experiments/exp_datasets/baselines")),
                    help="directory of <system>.xyz (default $DYNAMIS_DATA_DIR or experiments/exp_datasets/baselines)")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return

    import torch.distributed as dist
    from dynamis import Simulator, SimulatorConfig
    from dynamis_state import TorchDistEnv
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.comm.exchanger import GPUDirectExchanger, PythonNCCLExchanger
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as K
    from fairchem.core.units.mlip_unit import InferenceSettings

    xyz = args.system if args.system.endswith(".xyz") else os.path.join(args.data_dir, args.system + ".xyz")
    side = lattice_side(xyz)

    tde = TorchDistEnv(is_distributed=True)
    de = tde.dist_env
    rank, W = de.global_rank, de.world_size
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.settings == "turbo":   # tf32 + compile + merged MOLE, external graph (= what the fused path uses)
        settings = InferenceSettings(tf32=True, merge_mole=True, compile=True, activation_checkpointing=False,
                                     external_graph_gen=True)
    elif args.settings == "tf32eager":
        settings = InferenceSettings(tf32=True, merge_mole=True, compile=False, activation_checkpointing=False,
                                     external_graph_gen=True)
    elif args.settings in ("turbo_ac", "tf32eager_ac"):   # fairchem activation checkpointing (stock path OOMs at 64k atoms)
        settings = InferenceSettings(tf32=True, merge_mole=True, compile=args.settings == "turbo_ac",
                                     activation_checkpointing=True, external_graph_gen=True)
    else:
        raise ValueError(args.settings)
    model_kw = {}
    if args.fused:
        model_kw = dict(fused=True, fused_graph=args.graph, skin=args.skin, graph_edge_pad=args.graph_edge_pad)
    model = UMAModel("uma-s-1p2", dataset="omol", device=tde.device.type, inference_settings=settings,
                     exchanger={"gpudirect": GPUDirectExchanger, "nccl": PythonNCCLExchanger,
                                "default": None}[args.exchanger],
                     **model_kw)
    out_dir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dist_bench_{os.getpid()}")
    cfg = SimulatorConfig(initial_temperature_K=298.0, timestep_fs=0.5, total_steps=1, side_length_angstrom=side, cutoff_angstrom=6.0,
                          partition_algorithm=args.partition, edge_weighted_partition=True, rebalance_interval=0,
                          traj_interval=0, enable_drift_watchdog=False, output_dir=out_dir, backend="nccl")
    os.makedirs(out_dir, exist_ok=True)
    sim = Simulator(model, Verlet(dt=0.5), de, cfg, tde.device)
    sim.setup(xyz)
    if args.graph and not args.timer:
        # Dynamis' Timer off in graph mode unless --timer: no device-event spans in the measured calls
        from dynamis_state import Timer as _T, Level as _L
        _T.set_level(_L.Off)

    if rank == 0:
        print("exchanger class:", type(model.exchanger).__name__)
    extimer = ExTimer()
    # one pooled exchanger since #148: positions, atom types and every feature layer go through model.exchanger
    extimer.wrap(model.exchanger, "feat")

    stats = {}
    orig_predict = model.predict

    def predict(data, *a, **k):
        stats["N"] = int(data.pos.shape[0])
        stats["E"] = int(data.edge_index.shape[1])
        stats["E_local_tgt"] = int((data.edge_index[1] < int(data["num_local"])).sum())
        return orig_predict(data, *a, **k)
    model.predict = predict

    if args.delay_cycles and rank == W - 1:
        # correctness probe for the piecewise graphs (--graph, W > 1): the last rank sleeps on the GPU (stream-ordered, inside the
        # call) before every eager halo push of every replay -> its peers must wait for its pushes (live GPUDirect
        # generation), else they read stale ghost rows and the forces differ from an undelayed run
        from dynamis_model.nnp.uma_fused.graphed_predict import PiecewiseGraph
        _cyc = args.delay_cycles

        def _delayed_replay(self_):
            for i, g in enumerate(self_.graphs):
                g.replay()
                if i < len(self_.steps):
                    torch.cuda._sleep(_cyc)
                    fn, x, out = self_.steps[i]
                    r = fn(x)
                    if r.data_ptr() != out.data_ptr():
                        out.copy_(r)
        PiecewiseGraph.replay = _delayed_replay
    state = sim.state._state
    t0 = time.time()
    energy, forces = model(state)
    torch.cuda.synchronize()
    t_first = time.time() - t0
    for _ in range(args.warmup):
        model(state)
    torch.cuda.synchronize()
    dist.barrier()
    if args.static_topo:
        import dynamis_model.nnp.uma_fused.dynamis_fused as DF
        DF.new_topology = lambda: DF._EPOCH[0]
    ts = []
    for it in range(args.iters):     # timing loop, exchange timer off
        torch.cuda.synchronize()
        t = time.time()
        energy, forces = model(state)
        torch.cuda.synchronize()
        ts.append((time.time() - t) * 1e3)
    dist.barrier()
    extimer.on = True
    for it in range(args.iters):     # exchange-timing loop
        extimer.it = it
        model(state)
    extimer.on = False
    ex, per = extimer.summary(args.iters)
    for k_ in ("N", "E", "E_local_tgt"):
        stats.setdefault(k_, -1)
    if args.perturb > 0:
        lm = state.local_molecular_info
        vid_t = sim.state.local_partition_info.partition_indices[:lm.num_atoms].long()
        n_glob = state.global_molecular_info.num_atoms
        tp = []
        for k in range(3):
            g_ = torch.Generator(device="cpu").manual_seed(100 + k)
            noise = torch.randn(n_glob, 3, generator=g_).to(lm.atom_positions.device, lm.atom_positions.dtype)
            lm.atom_positions.add_(args.perturb * noise[vid_t])
            for _ in range(2):
                torch.cuda.synchronize()
                t_ = time.time()
                energy, forces = model(state)
                torch.cuda.synchronize()
                tp.append((time.time() - t_) * 1e3)
        if rank == 0:
            print("perturbed-call ms: " + " ".join(f"{t:.1f}" for t in tp))
    if args.recapture_test:
        lm = state.local_molecular_info
        ncap = lambda: getattr(getattr(model, "_graphed", None), "ncapture", -1)  # noqa: E731
        log = [f"start ncap {ncap()}"]

        def calls(tag):
            for j in range(2):
                torch.cuda.synchronize()
                t_ = time.time()
                e_, f_ = model(state)
                torch.cuda.synchronize()
                log.append(f"{tag}{j}: {1e3 * (time.time() - t_):.1f} ms ncap {ncap()} own {getattr(getattr(model, '_graphed', None), 'need_local', None)} Ecap {getattr(getattr(model, '_graphed', None), 'E_cap', None)} "
                           f"nloc {state.local_molecular_info.num_atoms}")
            return e_, f_
        if rank == 0:
            p_ = lm.atom_positions
            c_ = p_.mean(0, keepdim=True)
            p_.copy_(c_ + 0.98 * (p_ - c_))
        energy, forces = calls("A")
        sim.rebuild_halo()
        energy, forces = calls("B")
        sim.sync_and_repartition()
        state = sim.state._state
        energy, forces = calls("C")
        allog = [None] * W
        dist.all_gather_object(allog, f"[rank {rank}] " + " | ".join(log))
        if rank == 0:
            print("recapture-test:")
            for l_ in allog:
                print("  " + l_)
    if args.kprof:
        from torch.profiler import profile, ProfilerActivity
        torch.cuda.synchronize()
        dist.barrier()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                model(state)
            torch.cuda.synchronize()
        ka = prof.key_averages()
        tot = sum(e.self_device_time_total for e in ka) / 5e3
        cat = {}
        for e in ka:
            n = e.key.lower()
            k_ = ("nccl" if "nccl" in n else "symm/barrier" if ("barrier" in n or "symm" in n or "signal" in n) else
                  "copy/index" if ("index" in n or "copy" in n or "memcpy" in n or "cat" in n) else
                  "fused-op (cute/cutlass)" if ("cute" in n or "kernel_cutlass" in n or "cutlass" in n) else
                  "gemm" if ("gemm" in n or "sm100" in n or "nvjet" in n or "cublas" in n) else
                  "triton" if "triton" in n else "other")
            cat[k_] = cat.get(k_, 0.0) + e.self_device_time_total / 5e3
        top = sorted(ka, key=lambda e: -e.self_device_time_total)[:args.kprof_top]
        txt = (f"[rank {rank}] kernel time per call {tot:.2f} ms; by category: "
               + ", ".join(f"{k} {v:.2f}" for k, v in sorted(cat.items(), key=lambda x: -x[1]))
               + "\n   top: " + "\n        ".join(f"{e.self_device_time_total / 5e3:7.3f} ms x{e.count // 5:<4} {e.key[:110]}" for e in top))
        allk = [None] * W
        dist.all_gather_object(allk, txt)
        if rank == 0:
            for t_ in allk:
                print(t_)
    if args.cprofile:
        import cProfile
        import pstats
        pr = cProfile.Profile()
        torch.cuda.synchronize()
        pr.enable()
        for _ in range(args.iters):
            model(state)
        torch.cuda.synchronize()
        pr.disable()
        if rank == 0:
            pstats.Stats(pr).sort_stats("cumulative").print_stats(45)
            pstats.Stats(pr).sort_stats("tottime").print_stats(25)
    bd = ""
    if args.breakdown:
        import dynamis_model.nnp.uma as U
        acc = {}

        def timed_wrap(fn, key):
            def w(*a, **k):
                torch.cuda.synchronize()
                t_ = time.time()
                r = fn(*a, **k)
                torch.cuda.synchronize()
                acc[key] = acc.get(key, 0.0) + (time.time() - t_) * 1e3
                return r
            return w
        rg0, pr0 = U.radius_graph_pbc_cuda, model.predict
        bb = model.predictor.model.module.backbone
        bbf0 = bb.forward
        gr0 = getattr(model, "_graphed", None)
        U.radius_graph_pbc_cuda = timed_wrap(rg0, "radius_graph")
        if gr0 is not None:
            model._graphed = timed_wrap(gr0, "graphed_call")
            ex0 = {"exchanger": model.exchanger}
            for n, e_ in ex0.items():
                e_.feature_push_impl = timed_wrap(e_.feature_push_impl, n[:4] + "_push")
                e_.feature_push_backward_impl = timed_wrap(e_.feature_push_backward_impl, n[:4] + "_push_bwd")
        else:
            model.predict = timed_wrap(pr0, "predict")
            bb.forward = timed_wrap(bbf0, "backbone_fwd")
        torch.cuda.synchronize()
        t_ = time.time()
        for _ in range(args.iters):
            model(state)
        torch.cuda.synchronize()
        acc["total"] = (time.time() - t_) * 1e3
        U.radius_graph_pbc_cuda, model.predict = rg0, pr0
        if gr0 is not None:
            model._graphed = gr0
        else:
            bb.forward = bbf0
        bd = "  breakdown ms: " + " ".join(f"{k} {v / args.iters:.2f}" for k, v in acc.items())
    n_local = sim.state.local_state.num_atoms
    ms = float(np.median(ts))
    tot_it = lambda f: float(np.median([sum(v[i] for k, v in per.items() if f(k)) for i in range(args.iters)]))  # noqa
    feat_fwd = tot_it(lambda k: k.startswith("feat") and k.endswith("fwd"))
    feat_bwd = tot_it(lambda k: k.startswith("feat") and k.endswith("back"))
    other = tot_it(lambda k: not k.startswith("feat"))
    line = (f"[rank {rank}/{W}] {args.system} N_local {n_local} N_ghost {stats['N'] - n_local} E {stats['E']} "
            f"(local-target {stats['E_local_tgt']})  first {t_first:.1f} s  ms/call median {ms:.2f} "
            f"{bd} (min {min(ts):.2f}, max {max(ts):.2f})  exchange: feat fwd {feat_fwd:.2f} + feat bwd {feat_bwd:.2f} + pos/type {other:.2f} ms")
    gp = getattr(model, "_graphed", None)
    if gp is not None:
        g_ = gp.graph
        line += (f"\n    graph: {type(g_).__name__} segments {getattr(g_, 'nsegments', 1)} captures {gp.ncapture} "
                 f"timings {getattr(gp, 'timings', None)}")
    line += (f"\n    mem: max_allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB reserved "
             f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB  dynamis_model from {os.path.dirname(UMAModel.__module__ and sys.modules[UMAModel.__module__].__file__)}")
    allines = [None] * W
    dist.all_gather_object(allines, line)
    vid = sim.state.local_partition_info.partition_indices[:n_local].cpu().numpy()
    payload = (vid, (forces / K).double().cpu().numpy(), float(energy.sum().item() / K))
    gathered = [None] * W
    dist.all_gather_object(gathered, payload)
    if rank == 0:
        print(f"settings {args.settings} exchanger {args.exchanger} partition {args.partition} fused {args.fused} graph {args.graph}")
        for l_ in allines:
            print(l_)
        print("per-exchanger ms (rank 0):", {k: round(v, 3) for k, v in sorted(ex.items())})
        vids = np.concatenate([g[0] for g in gathered])
        F = np.concatenate([g[1] for g in gathered])
        Etot = sum(g[2] for g in gathered)
        order = np.argsort(vids)
        print(f"total energy {Etot:.6f} eV  n atoms {len(vids)}")
        if args.dump:
            np.savez(args.dump, vid=vids[order], forces=F[order], energy=Etot)
    if args.clean_exit:
        t_ = time.time()
        if not args.no_release:
            model.release_graphs()
        print(f"[rank {rank}] released graphs ({not args.no_release}); barrier", flush=True)
        dist.barrier()
        print(f"[rank {rank}] barrier done; destroy_process_group", flush=True)
        dist.destroy_process_group()
        print(f"[rank {rank}] clean exit in {time.time() - t_:.2f} s", flush=True)
        return
    # without --clean-exit: hard exit once everything is printed / dumped (live graphs with captured NCCL
    # collectives hang destroy_process_group unless release_graphs() runs first, docs/uma_fused/README.md section 6)
    torch.cuda.synchronize()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
