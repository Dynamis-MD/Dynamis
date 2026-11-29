# Benchmarks for the fused UMA-s path

Drivers behind the numbers in `docs/uma_fused/README.md`. All of them run UMA-s (`uma-s-1p2`, `omol`) through Dynamis'
`UMAModel` + `Simulator` with the fused path's settings (TF32, `torch.compile`, merged MoLE, external graph). The model
switches are command-line flags passed as `UMAModel` arguments; the library reads no environment fallbacks.
Requirements: an sm_100 GPU, the `uma-fused` extra (`pip install -e "./dynamis_model[uma-fused]"`), `nvcc`, the
fairchem checkpoint (Hugging Face access to `facebook/UMA`).

| script | measures |
|---|---|
| `dist_bench.py` | ms per `UMAModel` call (energy + forces, incl. neighbour list and ghost-force push-back), time in the halo exchanges, N_local / N_ghost / E per rank; `--dump` writes the gathered forces + energy, `--compare a.npz b.npz` compares two dumps (W = 1 vs W = 2, before vs after a change); `--delay-cycles` is the delayed-peer probe for the piecewise graphs |
| `dist_md.py` | NVE MD (velocity Verlet) through `Simulator` with drift-watchdog halo rebuilds and periodic repartitions: Etot drift, per-step time, rebuild (`initialize_buffers`) cost, graph captures per rank |
| `dist_capture_test.py` | why a whole-call CUDA graph is unsafe with `GPUDirectExchanger` at W > 1: a captured push replayed while the last rank is delayed reads stale ghost rows (the generation counter is frozen into the graph) |
| `fp32_reference.py` | fairchem's own eager predict in true FP32 (TF32 off) or FP64 on the same external graph: the reference for the precision numbers |
| `compare_reference.py` | dE, dE/atom, relative and max force error of `dist_bench.py --dump` files against a reference |
| `gen_wigner_l2_kernels.py` | (from #165) prints the explicit-term Triton kernels of `wigner_l2.py` |

## Data

`--system NAME` reads `<--data-dir>/NAME.xyz` (default `$DYNAMIS_DATA_DIR`, else `experiments/exp_datasets/baselines`);
`--system path/to/file.xyz` reads that file. Extended XYZ with a cubic `Lattice=` header. The numbers in
`docs/uma_fused/README.md` were measured on equilibrated CH4/O2 boxes of 2k and 16k atoms (`ch4_2k_mixed`,
`ch4_16k_mixed`, 298 K) that are not part of the repository. The public CH4/O2 sets of Zenodo record 24487955
(`experiments/exp_datasets/scripts/download_zenodo.sh --scaling`, files `ch4_<N>_splited.xyz`, N = 8001, 16002, 32004, ...) and the
generated baselines (`experiments/exp_datasets/scripts/setup_data.sh`, `ch4_2k_splited`) work with every driver;
per-call times on them differ from the table by the different edge counts.

## Reproducing `docs/uma_fused/README.md`

Run from the repository root. `torchrun --nproc_per_node=1` is W = 1. Use a dedicated compile cache
(`DYNAMIS_COMPILE_CACHE_DIR=...`) for bitwise comparisons between runs.

Section 7, per-call time on one GPU (median of `--iters` calls after `--warmup`):

```bash
torchrun --nproc_per_node=1 benchmarks/uma_fused/dist_bench.py --system ch4_2k_mixed  --fused --graph --dump w1_2k.npz
torchrun --nproc_per_node=1 benchmarks/uma_fused/dist_bench.py --system ch4_16k_mixed --fused --graph --dump w1_16k.npz
torchrun --nproc_per_node=1 benchmarks/uma_fused/dist_bench.py --system ch4_2k_mixed   # stock UMAModel (turbo)
```

Section 3, several ranks (piecewise graphs, default exchanger = `PaddedGPUDirectExchanger`), forces vs W = 1, and the
delayed-peer probe (forces must equal the undelayed W = 2 dump bitwise):

```bash
torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_16k_mixed --fused --graph \
    --exchanger default --iters 60 --dump w2_16k.npz --clean-exit
python benchmarks/uma_fused/dist_bench.py --compare w1_16k.npz w2_16k.npz
torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_2k_mixed --fused --graph \
    --exchanger gpudirect --delay-cycles 20000000 --dump w2_2k_delay.npz
torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_bench.py --system ch4_2k_mixed --fused --graph \
    --exchanger gpudirect --dump w2_2k.npz
python benchmarks/uma_fused/dist_bench.py --compare w2_2k.npz w2_2k_delay.npz
torchrun --nproc_per_node=2 benchmarks/uma_fused/dist_capture_test.py --system ch4_2k_mixed
```

Section 3, halo rebuild cost and MD stability (2 and 4 ranks; the log prints rebuilds, their ms, captures, step
times and Etot):

```bash
torchrun --nproc_per_node=4 benchmarks/uma_fused/dist_md.py --model fused-graph --system ch4_16k_mixed \
    --steps 220 --rebalance 0
torchrun --nproc_per_node=4 benchmarks/uma_fused/dist_md.py --model stock --system ch4_16k_mixed --steps 220
```

Section 4, precision vs FP32 (TF32 off) reference, W = 1:

```bash
python benchmarks/uma_fused/fp32_reference.py <data>/ch4_2k_mixed.xyz ref_2k_fp32.npz fp32
torchrun --nproc_per_node=1 benchmarks/uma_fused/dist_bench.py --system ch4_2k_mixed --fused --graph --dump fused_2k.npz
torchrun --nproc_per_node=1 benchmarks/uma_fused/dist_bench.py --system ch4_2k_mixed --dump stock_2k.npz
python benchmarks/uma_fused/compare_reference.py ref_2k_fp32.npz fused_2k.npz stock_2k.npz
```

Not reproduced by these drivers: the graph-replay-only times of section 7 (~7.3 / ~44.6 ms) and the "+0.0 / +0.6 ms vs
one whole-call graph with a replay-safe exchanger" comparison of section 3 (that exchanger was removed). The kernel
timings (K2 alone) come from the op tests in `dynamis_model/tests/uma_fused/`.

## Flags

`dist_bench.py`: `--fused` (`UMAModel(fused=True)`), `--graph` (`fused_graph=True`), `--skin A`, `--graph-edge-pad X`,
`--exchanger gpudirect|nccl|default`, `--settings turbo|tf32eager|turbo_ac|tf32eager_ac`, `--partition`,
`--iters/--warmup`, `--breakdown` (synchronised wall ms of radius graph / predict / backbone), `--kprof` (torch
profiler over 5 calls, `--kprof-top N`), `--timer` (keep Dynamis' Timer on in graph mode), `--perturb`,
`--static-topo`, `--recapture-test` (capacity overflow on one rank, halo rebuild, repartition), `--clean-exit`
(`release_graphs()` + barrier + `destroy_process_group()`; `--no-release` shows the teardown hang).
`dist_md.py`: `--model stock|fused|fused-graph`, `--steps`, `--dt`, `--rebalance`, `--temp`, `--exchanger`,
`--skin`, `--graph-edge-pad`, `--ghost-buffer`, `--out` / `--halo-log` (npz).
