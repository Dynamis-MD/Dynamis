# UMA stock path: determinism, int64 kernels, per-call overhead

Changes to the `UMAModel` stock path (no fused kernels, no CUDA graphs). None of them changes the
physics; they change the floating-point evaluation order or skip work whose result is never read. The int64
kernels and the host-overhead changes are unconditional; the determinism items are mostly opt-in.

## Determinism: `UMAModel(..., deterministic=False)`

By default the stock path only has to be *accurate to the TF32 noise*, not bitwise reproducible. Six determinism
items exist (`det_ops.DET_ITEMS`); the default (`det_ops.DEFAULT_DET_ITEMS`) keeps the two that are free, and
`deterministic=True` (a debug option: constructor argument, no environment variable) turns on all six:
bitwise reproducible energies and forces on one rank (W = 1), call to call and process to process (fresh inductor
caches), eager or `torch.compile`, with fairchem's `umas_fast_gpu` backend (what fairchem selects for UMA-s on CUDA).
Every item is per model instance (backbone attributes, patched backend object / GateActivation instances, an
inductor `config.patch` around the model's own calls): building a deterministic model has no effect on other models.

Cost per item: CH4/O2 `ch4_*_mixed`, GB200 (one GPU of a shared node), TF32, `torch.compile`, W = 1, median of >= 30
calls (37 at 2k, 30 at 16k), one fresh process (fresh inductor cache) per number; "none + item" = only that item
on; percentages relative to "none".

| Configuration | 16k ms/call | 16k peak GiB | 2k ms/call (1-2 processes) | 2k peak GiB |
|---|---|---|---|---|
| none (no item) | 123.7 | 48.7 | 23.3 / 23.9 | 6.13 |
| **default** (`gamma0` + `fixed_sums`) | **122.8** (-0.7 %) | 48.7 | 23.5 / 24.7 | 6.13 |
| none + `gamma0` | 123.1 (-0.5 %) | 48.7 | 23.8 | 6.13 |
| none + `pos_diff` | 123.0 (-0.5 %) | 48.7 | 24.7 | 6.13 |
| none + `gate` | 129.4 (**+4.7 %**) | 54.4 (**+11.6 %**) | 25.8 / 26.1 | 6.89 (+12 %) |
| none + `fixed_sums` | 123.0 (-0.5 %) | 48.7 | 24.0 / 24.6 | 6.13 |
| none + `backend` | 137.8 (**+11.4 %**) | 47.9 (-1.6 %) | 28.0 / 29.8 | 6.04 |
| none + `inductor` | 123.6 (-0.1 %) | 48.7 | 26.1 / 24.4 | 6.14 |
| **`deterministic=True`** (all six) | **143.2** (+15.8 % vs none, +16.6 % vs default) | 54.4 (+11.6 %) | 29.5 / 30.6 | 6.89 |
| origin/main 2096124 (random gamma, before the host-overhead commit) | 141.8 | 56.4 | 37.7 | 7.09 |

16k is GPU-bound and reproducible to ~0.5 % between processes. 2k is host-bound on the shared test node (load
average ~60): the same configuration differs by up to ~1.5 ms between processes, so at 2k only `gate`, `backend` and
`deterministic=True` are resolved. The default costs nothing against no item at all and is faster than origin/main
(the host-overhead and int64 commits are unconditional). `pos_diff` and `inductor` are free as well but stay off by
default: alone they do not reduce the spread (it is set by the atomics of `backend` / `gate`), they only matter
together with the other items.

Measured spread (call to call: max over the calls of one process vs its first call, 37 / 30 calls; process to
process: first calls of two processes; ranges over 2 processes):

| Configuration | | 2k | 16k |
|---|---|---|---|
| **default** | call to call: rel. norm of dF / max abs dF / abs dE | 4.8-5.0e-4 / 3.4-4.6e-3 eV/A / 0.011-0.020 eV | 4.8-4.9e-4 / 4.1-5.0e-3 eV/A / 0.039-0.043 eV |
| **default** | process to process (first calls) | 4.8e-4 / 2.8-3.6e-3 eV/A / 2-9e-3 eV | 4.8e-4 / 3.8e-3 eV/A / 0.023 eV |
| none (fairchem's random roll; origin/main: 8.8e-4 / 6.4e-3 / 0.020 at 2k) | call to call | 8.7-8.9e-4 / 5.7-7.1e-3 eV/A / 0.026 eV | 8.4-8.5e-4 / 6.6-7.2e-3 eV/A / 0.05-0.07 eV |
| `deterministic=True` | call to call, process to process | bitwise (3 processes: 40 + 10 calls, and the 1f87f88 run) | bitwise (vs the 1f87f88 runs) |

This is the "reasonable error" of the default path: the TF32 noise floor of UMA-s (any change of the summation
order moves the forces by ~5e-4 rel). It is a third of the TF32-vs-FP32 difference of the forces (same 2k structure,
compiled, default items, `tf32=False` as reference: 1.4-1.5e-3 rel, max 7-8e-3 eV/A, dE 0.35-0.42 eV; 16k 1.5e-3 rel, max 9e-3 eV/A, dE 2.9 eV;
FP32 itself repeats to 7e-7 rel call to call) and far below the model error. fairchem's own predict (random roll
angle, origin/main) is ~1.8x noisier from call to call. `deterministic=True` vs the default: 2k 4.6-4.8e-4 rel (max
2.5-3.3e-3 eV/A, dE 7e-3 to 1.5e-2 eV), 16k 4.8e-4 rel (max 3.5e-3 eV/A, dE 0.018 eV), i.e. inside the default
spread. gamma = 0 vs the random roll also shifts the energy by a constant ~0.3 eV at 16k (2e-5 eV/atom, 2e-8 rel; the TF32 rounding of one fixed frame vs the average
over random frames), irrelevant for dynamics.

| Item (`det_ops.DET_ITEMS`) | Default | Where | Effect |
|---|---|---|---|
| `gamma0`: Wigner roll angle gamma = 0 | **on** | `DistributedESCNMDBackbone._get_rotmat_and_wigner` | fairchem draws a random per-edge roll angle on every call (`torch.rand`; SO(2) data augmentation meant for training). UMA is exactly invariant to it, but TF32/FP16 GEMMs are not: with the random roll the forces change by ~9e-4 rel from call to call (vs ~5e-4 with gamma = 0). With a fixed frame the forces are the exact gradient of one energy surface (energy conservation in NVE does not see a per-step random frame). This deviates from fairchem's predict on purpose; same physics. Off -> fairchem's method. |
| `fixed_sums`: fixed-order single-system sums | **on** | `balance_channels_batched`; element references in `UMAModel._process_outputs` | `balance_channels`: plain `sum(0)` instead of `index_add_` into one row (fp32 atomics). Element references: fixed-order sum instead of fairchem's `scatter_reduce` (fp64 atomics, ~5e-10 eV). |
| `pos_diff`: edge vectors via `det_ops.pos_diff` | off | `_generate_graph` (external graph, one system) | forward bitwise equal to `pos[src] - pos[tgt]`; backward (the forces) is a sorted `index_put_` instead of inductor's fp32 atomic scatter. |
| `gate`: `det_ops.patch_gate_activations` | off | GateActivation instances, after the predictor's lazy init | gate expansion as expand + cat (both layouts: l-major in the atom-wise FFN, m-major in the edge-wise SO(2) gate): same values, the backward is a plain sum instead of an `index_add` over the m components. Costs the +12 % peak memory. |
| `backend`: `det_ops.patch_execution_backend` | off | the `umas_fast_gpu` backend object, after the lazy init | fairchem's backend scatters edge results into nodes with `index_add_` (fp32 atomics): edge-degree embedding, message aggregation (fused and plain edgewise path), node gradient of the fused conv1 gather. The subclass (same Triton kernels) uses `det_ops.index_add_det` (aten's sorted `index_put_` accumulation, backward = gather). The dominant noise source and the dominant cost: the opaque op cannot be fused into its producers by inductor (sorted accumulation ~2.1 ms/call at 2k + bounds checks + radix sorts). |
| `inductor`: fixed reduction configs | off | `det_ops.fixed_inductor_reduction_configs_patch()` around the model's calls when compiling | inductor times several configs per reduction kernel (different summation order) and caches the pick by kernel source: cold compiles in different processes gave different results. Fixed rule instead (inductor's deterministic-mode filter, `dynamic_scale_rblock` off). `det_ops.fixed_inductor_reduction_configs()` sets the same flags process-wide (for a compile cache that wants autotuning-independent kernels). |

Reference values with `deterministic=True` (`ch4_2k_mixed` / `ch4_16k_mixed`, compiled TF32, W = 1): 2k
E -2060640.987716 eV, 16k E -16503708.573471 eV, identical in every process tested (2k: 6, 16k: 4). Before any of these changes every call differed (2k: |dE| up to
0.015 eV, max |dF| 3.6e-3 eV/A); the sources were found with `torch.use_deterministic_algorithms` (eager: bitwise
with it) and an op log.

Not covered by `deterministic=True`:
* the `general` / `umas_fast_pytorch` backends (CPU, other UMA sizes) keep fairchem's `index_add_` (on CUDA: atomics);
* several ranks (W = 2, 2k, measured): eager is bitwise equal process to process; compiled, every rank's energy is
  bitwise equal and its forces are bitwise equal call to call and between processes sharing a warm inductor cache, but
  two cold caches gave forces differing by 1.5e-4 rel (max 9e-4 eV/A) on one rank and 1.6e-5 on the other. The two
  caches differed only in pointwise autotune picks (XBLOCK / num_warps); which kernel changes the values was not
  identified. Measured again on 2 GPUs: with one cold cache shared by both ranks, 1 of 4 runs differed (forces
  1.4e-4 / 1.6e-5 rel, energy bitwise; that cache held an extra, differently fused backward graph); with one cache
  directory per rank (`TORCHINDUCTOR_CACHE_DIR=<dir>/rank<r>`) 3 of 3 cold runs were bitwise, at 16k 2 of 2.
  For bitwise runs at W > 1 use a per-rank inductor cache directory or a cache warmed by an earlier run.
  Results at W > 1 differ from W = 1 by the usual partition-dependent TF32 noise (4.8e-4 rel forces measured at
  2k and 16k with this branch; 8.4e-4 on origin/main).

The remaining aten `index_put_(accumulate=True)` in the backward (wigner_inv column select) writes each element once
(unique indices) and is exact.

## int64 row offsets in fairchem's Triton edge kernels

fairchem's UMA Triton kernels index with the int32 `tl.program_id(0)`. Above ~932k edges on one GPU
(>= ~26k CH4/O2 atoms) the flat offsets overflow and the kernels fault (illegal address).
`dynamis_model.nnp.fairchem_int64.patch_fairchem_triton_int64()` (called by every `UMAModel`) loads a copy
of the kernel module with the program id cast to int64 and rebinds the kernel names in the modules that
launch them. Idempotent; no measurable cost. The copy is written to `<tmp>/dynamis-<uid>/fairchem_kernels_i64/`.

## Per-call host overhead

| Change | Effect |
|---|---|
| `_needs_exchange()` | no feature pushes on a single rank (the exchangers are identities there). |
| skip the all-True local-target mask | when ghost-target edges were already dropped (or every atom is owned) the boolean indexing (a host sync) and the per-layer Wigner / edge-feature filtering are skipped; same result. |
| `num_systems = 1` | no `batch.max().item()` host sync per call. |
| `_block_local_atomwise` (W > 1) | the node-side half of each eSCNMD block (edge-message residual, norm_2, FFN, residual) runs on the owned rows only: ghost rows are overwritten by the next halo exchange. Ghost rows of the result keep the block input. `test_uma_block_local_atomwise.py` checks values and gradients against `eSCNMD_Block.forward` on the owned rows. |

## Tests

`test_uma_deterministic.py` (CH4 2k eager, CUDA: default model leaves fairchem's backend / gates untouched and two
calls agree within 5e-3 rel; `deterministic=True` patches them, two calls bitwise equal, forces within 5e-3 rel of
the default), `test_det_ops.py` (pos_diff and index_add_det vs the plain expressions, eager and compiled, run-to-run bitwise; gate
patch in both layouts; deterministic backend vs fairchem's umas_fast_gpu backend on random inputs, CUDA),
`test_uma_block_local_atomwise.py`
(CPU), `test_uma_large_system.py` (int64 patch; opt-in 32k single-GPU run with `DYNAMIS_TEST_LARGE=1`, `deterministic=True`, bitwise 2 calls).
