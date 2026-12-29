# Fused UMA-s path (`dynamis_model.nnp.uma_fused`)

Fused CUDA / CuTe-DSL kernels for the edge-wise blocks of fairchem's UMA-s (`uma-s-1p2`) and the integration that runs
the UMA call (forward + forces) as CUDA graphs. Inference only, Blackwell (sm_100: B200 / GB200) only.

The package itself only provides the kernels and the `FusedEdgeBlock` op; nothing imports it by default.
`UMAModel` wires it in through two opt-in switches (added with the UMA integration):

| switch | what it does |
|---|---|
| `fused=True` | replaces each `Edgewise` block (and the edge-degree embedding, the l=2 Wigner) with the fused ops below; the model still runs op by op (eager / `torch.compile`) |
| `fused_graph=True` | (only together with `fused=True`) additionally captures the UMA call (forward + forces) as CUDA graphs with fixed capacities, which removes the host / launch overhead that dominates small systems: one graph for the whole call on one rank, one graph per segment between the halo exchanges on several ranks (section 3) |

```python
from dynamis_model.nnp import UMAModel
model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings,
                 fused=True, fused_graph=True)
```

**Fallback.** The fused kernels need an sm_100 GPU, the CuTe DSL (`nvidia-cutlass-dsl`), Triton and `nvcc` at run
time. `dynamis_model.nnp.uma_fused.check_available()` (also called when a `FusedEdgeBlock` is built) raises a clear
error naming whatever is missing; `missing_requirements()` returns the list without raising. On such systems use the
stock fairchem path, `UMAModel(fused=False)` (the default), which is also the reference for debugging the physics.
The Python requirements are the `uma-fused` extra of `dynamis_model` (`pip install -e "./dynamis_model[uma-fused]"`:
fairchem-core + `nvidia-cutlass-dsl[cu13]==4.8.1`, the CuTe DSL version the kernels are validated with, same pin as
`orb-fused`); Triton comes with PyTorch.

## 1. What is replaced

| fairchem module (per UMA-s backbone) | replaced by | file |
|---|---|---|
| `Edgewise` (4 blocks): rotate, SO(2) conv1, gate, conv2, rotate back, scatter | one custom op `dynamis::uma_edge_block` (+ `_bwd`) per block | `edge_block.py` + kernels below |
| `UnifiedRadialMLP` last Linear (fc3, 128 -> 1536) | folded into the edge op (K0r computes the radial in SMEM / TMEM) | `fairchem_patches.patch_unified_radial_hidden` |
| `EdgeDegreeEmbedding` scatter | fused Triton gather / scatter (no [E, 9, C] intermediate) | `ede_fused.py` |
| l = 2 Wigner einsum (a TF32 GEMM under `allow_tf32`) | exact fp32 Triton fwd / bwd custom op `dynamis_fused::wigner_l2` | `wigner_l2.py` |
| RMS-norm SH, SpectralAtomwise gate | broadcast form / 2-D GEMM | `fairchem_patches.py` |
| radial MLP fc1 / fc2, EDE rad_func, node FFN GEMMs | FP16 operands, fp32 accumulation | `fp16_patches.py` |
| `UMAModel.__call__` predict | one CUDA graph (one rank) or graph segments between eager halo pushes (several ranks), edges padded to a capacity | `graphed_predict.py`, `dynamis_fused.graphed_uma_call` |

## 2. The edge-block op

Contract (`FusedEdgeBlock.op(x, edge_index, wigner, wigner_inv_env, h)`):
* `x` [N, 9, 128] fp32 (N may include ghost rows), `edge_index` [2, E] grouped by target (contiguous segments, any
  segment order; the target is the LOCAL row of x), `wigner` / `wigner_inv_env` [E, 9, 9] fp32 block diagonal
  (`inv_env` = envelope * D^T), `h` [E, 128] = the radial MLP's last hidden layer.
* returns [N, 9, 128] fp32 messages (exactly zero rows for nodes that are no edge's target);
  backward: dx, d wigner, d wigner_inv_env (block-diagonal entries, others exactly zero), dh.
* UMA-s shapes only (lmax = mmax = 2, C = H = 128), frozen weights. No limit on the number of edges of a target
  (more than 128: several tiles, see below).

Math per edge (fp64 ground truth: `reference.edge_block_reference`): rotate `y = D x[src|tgt]`, permute L -> M rows,
scale by the radial (`h W_last^T + b_last`), conv1 (three m-block GEMMs + bias), gate (SiLU on M0, sigmoid gates on
M1..M8), conv2, permute back, rotate with `Dinv_env`, sum into the target.

Tiles: edges are packed into 128-edge tiles holding whole target segments of at most 7 targets (`MAX_SLOTS`), filled
greedily from a look-ahead window of 32 segments (94-97 % fill). Packing runs on the GPU without host sync
(`gpu_pack.py`, chunked greedy, 1024 segments per warp). Padding slots carry `Dinv = 0` and contribute nothing in the
forward and backward.

Targets with more than 128 edges (dense systems: proteins, solvated systems, high pressure; also a target at 127-128
neighbours plus the padding self-loops of the graph path). The packer cuts such a target's edges into chunks of 128
(the last one shorter) and packs every chunk as a segment of its own, so the target spans several tiles. K2 writes
one output row per tile slot without accumulation, and two tiles must never write the same row: the first chunk
keeps the target's row, every continuation chunk gets a *virtual row* behind the node rows of K2's output
(`E_cap // 128` rows: enough for every list within the edge capacity, since a continuation chunk follows 128 edges of
the same target; uninitialised, only rows written in the call are read). After K2 one small kernel
(`gpu_pack.virt_reduce`) adds the virtual rows to their target's row in chunk order (fixed order: still bitwise
reproducible). Its launch does not depend on the data (the grid is fixed by the capacity, the number of virtual rows
in use is read on the device), so the captured graphs are unchanged when a neighbour-list change takes an atom above
128: the list is re-packed in place and the graph replayed, no re-allocation and no re-capture. K0r, K1 and the
backward (S1 gathers per edge by target, S3 walks a per-node CSR) work per edge / per node and do not see the chunks.
Without such targets the tiles are the same as before and `virt_reduce` returns at once. Cost: `E_cap // 128` extra
output rows per block (36 bytes per edge of capacity) and two small packer kernels per neighbour list.

Kernels (one CUDA graph per block for the forward, one for the backward):

| stage | kernel | what |
|---|---|---|
| K0r | `k0r_cute.py` (CuTe, tcgen05) | radial = h W_last^T + b (TMEM), `A = radial * D x[src|tgt]` in M-row order, FP16 [Ep, 2304]; also writes the FP16 packed radial for S3 |
| K1 | `k1_cute.py` (CuTe, paired-CTA tcgen05) | conv1 GEMMs + bias + sigmoid epilogue -> saved `zp` [Ep, 1152], `g` [Ep, 256] FP16, tile-interleaved layout |
| K2 | `k2_cute.py` (CuTe, tcgen05 TS MMAs) | `z = act(zp) * g`, conv2, inverse rotation + node reduction as an MMA (one output row per tile slot: no atomics); `gpu_pack.virt_reduce` then sums the rows of targets that span several tiles |
| S0 + S1 | `s1_mma.py` (Triton prep + cuBLAS + generated CUDA, mma.sync) | per node `dOut . V`; per edge dz -> dh (dgate, dzp) and dDinv |
| S2 | cuBLAS FP16 | `da = dh . W` (3 GEMMs, reduced-precision reduction off) |
| S3 | `node_geo_cu.py` (generated CUDA) | dx, dD, d radial (FP16, packed) node-parallel over a CSR; `dh = d radial . W_last` (Triton, `edge_block.dh_gemm`) |

Generated CUDA (`gpu_pack`, S1, S3) is built with nvcc on first use (`common.nvcc_build`: cache key = source + nvcc
command line + nvcc version, private temp files + atomic rename, so concurrent ranks may build at once). `nvcc` must be
on `PATH`; CUDA headers are taken from `$CUDA_HOME/include` (or `$CUDA_PATH/include`) and, in a conda environment, from
`$CONDA_PREFIX/targets/<sbsa|x86_64>-linux/include`. Builds are cached in `<tempdir>/uma_fused_<uid>/` (`$TMPDIR`).
CuTe kernels are compiled per shape (`common.KERNELS`, shared by the 4 blocks; first compile ~10-40 s each).

## 3. Capacity mode and CUDA graphs

All kernel shapes and buffer addresses depend on a capacity, not on the current graph: E_cap = 1.15 E, N_cap = 1.15 N
(`DYNAMIS_UMA_CAP_HEADROOM`, `DYNAMIS_UMA_CAP_N_HEADROOM`; UMAModel passes a node headroom of 1.5 to the fused blocks
(`enable_fused(n_headroom=...)`) with the padded halo on several ranks), tile capacity = 1.15 x the measured tile count. A new neighbour list (`dynamis_fused.new_topology()`
bumps an epoch; otherwise detected by tensor identity) is re-packed in place on the GPU; the block graphs are replayed
unchanged. E > E_cap or N > N_cap re-allocates (new generation: re-compile + re-capture). Tile-capacity overflow and
edges that are not grouped by target are flagged on the device and checked lazily at the next rebuild
(`OverflowError` / `ValueError`; the graph path checks every new list at once and re-allocates on a tile overflow).
The messages name the rank, the largest target degree and the limit that was hit; the packer's device counters
(`GPUTopology.d["counts"]`: tiles, segments, flags, largest degree, virtual rows in use, targets above 128) are part
of every check. A degree above 128 is not an error (section 2); the first allocation logs how many targets are split.
The packed Wigner matrices are shared by the 4 blocks of a predict (`_cap_geo`).
Inside an outer capture (`graphed_predict`: whole-call graph or segment) the blocks record their kernels directly.
Large systems (> 1M packed edges) share one graph memory pool (`DYNAMIS_UMA_SHARED_POOL`).

### Graphs of the UMA call (`fused_graph=True`)

* **One rank: one CUDA graph** for the whole predict (compiled forward, fused ops, autograd forces, denorm /
  element references; `graphed_predict.GraphedPredict`). Edges are padded to E_cap = `graph_edge_pad` x E with
  zero-contribution self-loops, so a new neighbour list is re-packed in place and the graph replayed; re-capture
  only when E > E_cap or the atom count changes. Optional Verlet skin list (`skin`).
* **Several ranks: piecewise graphs** (`graphed_predict.PiecewiseGraph`, chosen automatically from the world size).
  The predict contains halo pushes (UMA-s: 5 in the forward, 5 in their backward). A whole-call capture would freeze
  the exchanger's host-side state into the graph: `GPUDirectExchanger` waits for its peers on a host-side generation
  counter, so from the 2nd replay on a late peer's ghost rows would be read stale. Instead every push is a graph
  break: one graph per segment between the pushes (11 for UMA-s, one private memory pool), the pushes run eagerly
  between the segment replays with their live state, so any exchanger works. Only shapes / addresses and the
  `balance_channels` NCCL all_reduces are in the graphs; a re-capture happens on all ranks at the same call (one
  all_reduce of the "must re-capture" flag per call). Cost vs. one whole-call graph with a replay-safe exchanger
  (2 GPUs): +0.0 ms / call at 2k atoms, +0.6 ms at 16k (the eager pushes), same memory; forces equal to 2-3e-4
  relative, energy bitwise; a deliberately delayed peer gives bitwise identical forces.
* **Capture mode `relaxed`** for the segments: autograd runs the backward on its own device thread, so the
  backward segments are begun and ended on that thread while the first and the forward segments belong to the
  caller's thread. The default (`global`) and `thread_local` modes refuse ending a capture from another thread
  (`cudaErrorStreamCaptureWrongThread`). Relaxed mode does not flag unsafe CUDA calls made by other threads during a
  segment capture; nothing else uses the GPU during a Dynamis predict.
* **Halo padding**: the default exchanger with `fused_graph` on several ranks is `PaddedGPUDirectExchanger`
  (`pad_halo=True`): rows [local | ghosts | pad], capacity n_local + 1.3 n_ghost + 16, kept while n_local is
  unchanged and the ghosts fit; pad rows get atom type 0 and no edges. A halo rebuild that fits keeps the captured
  segments, otherwise the capacity grows and all ranks re-capture.
  A halo rebuild re-runs `GPUDirectExchanger.setup_exchanger`, which keeps its Fabric / IPC buffers and the peer
  mappings while the new halo fits their capacity (over-allocated by `buffer_growth_factor`) and only swaps the
  offsets and push targets: ~0.6 ms at 2 ranks (16k atoms, MD with a rebuild every ~7 steps: `initialize_buffers`
  median 0.6 ms of a 4.0 ms rebuild; 4 ranks not re-measured). Before the reuse every rebuild did an IPC handle
  all_gather and opened every peer's buffers: ~4-5 ms at 2 ranks, ~21-22 ms at 4 ranks.
  `PaddedGPUDirectExchanger` takes the same constructor arguments (`backend`, `buffer_growth_factor`).
* The exchanger's `feature_push_forward` / `feature_push_backward` are never compiled (`@torch.compiler.disable`):
  inductor rewrote an in-place write into a peer-mapped buffer as a copy of the whole peer buffer (cross-GPU race,
  NaN). `GraphedPredict` raises on an empty neighbour list (typically non-finite positions after a NaN step) and on a
  non-finite result at (re-)capture.

### Lean path (`compile=False`)

With `fused=True` and `inference_settings.compile=False` the backbone forward is `lean_backbone.lean_forward`: no
`torch.compile` anywhere. Every node-side op of a layer (norm_1, halo push, fused edge op, residual, norm_2, gate MLP,
SO(3) linears, gating, charge balance) is one `autograd.Function` with a hand-written backward (`node_ops`: Triton
kernels + cuBLAS FP16 GEMMs); the radial MLPs (`edge_mlp_ops`) and the edge geometry (`geo_ops`: distance, Wigner D,
envelope) are one Function each. All shapes are runtime arguments, so
* several ranks: the halo push is a plain call inside the Function. Under `torch.compile` it is a graph break in the
  layer loop, which makes dynamo run the backbone's top-level forward eagerly (extra copies, adds and fills between
  the compiled blocks);
* a repartition or halo rebuild never recompiles anything (the whole-call CUDA graph is re-captured when N changes,
  as before).

Each layer pushes its norm_1 output (the only ghost data a block reads), so the blocks carry owned rows only. Same
numerics as the compiled fused path up to fp32 summation order. Requirements: uma-s, single system, the fixed Wigner
frame (default), a replay-safe exchanger on several ranks (whole-call graph).

## 4. Precision

FP16 operands with fp32 accumulation everywhere in the edge block (same mantissa width as TF32);
sigmoid / SiLU, rotations, reductions and the radial bias in fp32.
* Op vs fp64 reference (synthetic weights, `tests/uma_fused/test_uma_fused_edge_block.py`): output 6.3e-4,
  dx 7.3e-4, dD 7.4e-4, dDinv 7.4e-4, dh 7.1e-4 relative.
* Whole model, CH4/O2 mixed (W = 1, fused graph, FP64 energy head) vs an FP32 reference: forces 1.48e-3 relative
  (2k and 16k), energy -0.14 eV (2k) / -1.04 eV (16k, -6.5e-5 eV/atom). Stock TF32 path: forces 1.4-1.5e-3.
* Wigner l = 2: exact fp32 (max abs 1e-7 vs fp64); EDE: fp32 FMAs (1e-7).

## 5. Determinism

No atomics and fixed reduction orders in every kernel -> the op is bitwise reproducible (tested). The rest of the
model is made reproducible by the stock-path items of `docs/uma_stock_changes.md`. The stock default has only the
fixed per-edge rotation frame (roll angle 0 instead of fairchem's random one) and fixed-order sums in
`balance_channels` and the element references; `UMAModel(fused=True)` always adds `det_ops.FUSED_DET_ITEMS`, whatever
`deterministic` is: edge vectors through `det_ops.pos_diff` (sorted, not atomic, force accumulation) and the
deterministic gate expansion. The `backend` item (index_add_det in fairchem's execution backend, ~+11 % on the stock
path) stays opt-in (`deterministic=True`): the fused path replaces the node scatters it covers. In the torch.compile'd
parts, inductor chooses the Triton reduction configs by a fixed rule instead of by timing
(`dynamis_model/compile_cache.py` -> `det_ops.fixed_inductor_reduction_configs()`, process-wide, so also for the stock
default path), so energies /
forces do not depend on which process populated the inductor cache (with timing-based autotuning,
independent cold caches gave forces up to 5e-3 eV/A apart at 2k atoms). The persistent cache
(`~/.cache/dynamis/inductor`) then only saves compile time; its entries are keyed by the node count as well.

## 6. Switches

`UMAModel` arguments (no environment fallbacks: the benchmark drivers read their own env / CLI switches and pass
them). With `fused_graph` on several ranks call `UMAModel.release_graphs()` (or `Simulator.close()`) on every rank
before `destroy_process_group()`: the graphs hold captured NCCL collectives and the teardown hangs while they are alive.

| argument | env | default | effect |
|---|---|---|---|
| `fused` | - | `False` | fused edge blocks + fairchem patches (forces TF32 settings) |
| `fused_graph` | - | `False` | with `fused`: CUDA graphs of the call, one whole-call graph on one rank, piecewise on several (section 3) |
| `skin` | - | `0` | whole-call graph, one rank: Verlet skin (A) of the reused neighbour list; 0 = rebuild every call |
| `graph_edge_pad` | - | `1.01` | whole-call graph: edge capacity = pad x E |
| `pad_halo` | - | `True` | `fused_graph`, several ranks, default exchanger: `PaddedGPUDirectExchanger` (capacity-padded ghost block, halo rebuilds that fit keep the graph segments); `False` = `GPUDirectExchanger` |
| `fp16_parts` | - | `"all,wig32"` | FP16 GEMMs outside the edge op (`rad1,rad2,ede,node` = `all`) + exact fp32 l = 2 Wigner (`wig32`); `"off"` = fairchem precision outside the edge op |
| `energy_head_fp64` | - | `True` | per-atom energy MLP in FP64 (removes the TF32 energy bias of the head, ~-6.8e-5 eV/atom); both paths |

Environment only (read once at import):

| env | default | effect |
|---|---|---|
| `DYNAMIS_UMA_CAP_HEADROOM` | `1.15` | fused op: edge and tile capacity headroom |
| `DYNAMIS_UMA_CAP_N_HEADROOM` | `= CAP_HEADROOM` (UMAModel passes 1.5 with `pad_halo` on several ranks unless set) | fused op: node capacity headroom (`enable_fused(n_headroom=...)` overrides it) |
| `DYNAMIS_UMA_SHARED_POOL` | `auto` | one CUDA-graph pool for all blocks above `DYNAMIS_UMA_SHARED_POOL_MIN_EP` [1e6] packed edges (`1` always, `0` never) |
| `DYNAMIS_COMPILE_CACHE_DIR` | `~/.cache/dynamis/inductor` | inductor cache directory (`TORCHINDUCTOR_CACHE_DIR`, if set, wins) |
| `DYNAMIS_COMPILE_CACHE` | `1` | `0`: leave torch's cache location / switches alone |
| `DYNAMIS_DATA_DIR`, `DYNAMIS_TEST_LARGE` | - | tests: structure directory; `1` runs the 32k-atom test |

## 7. Performance (GB200, one GPU, CH4/O2 mixed, `fused=True, fused_graph=True`)

| system | E | ms / call (fused graph) | stock UMAModel (turbo) |
|---|---|---|---|
| 2k atoms | 69k | 12.1-13.1 | ~23 |
| 16k atoms | 558k | 50.1-52.6 | - |
Per-call time includes the neighbour list and host work (median of 20 calls; +-1 ms with other jobs on the node).
K2 alone (16k-like synthetic graph, 4,877 tiles): 0.99 ms.

## 8. Tests

`dynamis_model/tests/uma_fused/` (skipped without an sm_100 GPU):
* `test_uma_fused_edge_block.py`: op fwd + bwd vs fp64 autograd on synthetic weights / graphs, bitwise repeat,
  neighbour-list change within capacity (epoch and identity), capacity growth; targets with more than 128 edges
  (129 .. 700: static, appearing at a neighbour-list change without re-allocation, and under an outer CUDA graph
  replayed after the in-place re-pack); text of the remaining capacity errors.
* `test_uma_fused_small_kernels.py`: Wigner l = 2 and EDE vs fairchem in fp64, GPU packer validity (incl. the chunks
  of over-full targets) and flags, `virt_reduce`.
* `test_uma_fused_model.py`: `UMAModel` fused graph (compiled and lean) vs stock on `ch4_2k_splited.xyz` over
  neighbour-list changes, bitwise repeat (`DYNAMIS_DATA_DIR`, default `experiments/exp_datasets/baselines`).
* `test_uma_fused_dense.py`: `UMAModel` fused graph vs stock on synthetic dense carbon (`dense_carbon.py`: 1728 atoms,
  up to 273 neighbours inside 6 A): atoms pushed from <= 128 to > 128 neighbours without re-capture, bitwise return,
  larger capacities.

## 9. Files (`dynamis_model/src/dynamis_model/nnp/uma_fused/`, lines)

| file | lines | role |
|---|---:|---|
| `common.py` | 103 | constants, M-row tables, CuTe compile cache, `set_regs`, `ilv_alloc`, `nvcc_build` |
| `reference.py` | 143 | fp64-capable reference of the edge block (`edge_block_reference`, `EdgeBlockWeights`) |
| `gpu_pack.py` | 429 | GPU tile packer (chunks of over-full targets, chunked greedy) + CSR, `GPUTopology`, `virt_reduce` |
| `ede_fused.py` | 148 | fused edge-degree-embedding scatter (Triton) |
| `wigner_l2.py` | 302 | exact fp32 l = 2 Wigner (Triton fwd / bwd, custom op) |
| `k0r_cute.py` | 296 | K0r (CuTe): radial GEMM + rotation -> A, packed radial |
| `k1_cute.py` | 346 | K1 (CuTe, 2-CTA): conv1 GEMMs + bias + gate -> zp, g |
| `k2_cute.py` | 588 | K2 (CuTe): gate, conv2, inverse rotation, node reduction |
| `s1_mma.py` | 456 | S0 (Triton + cuBLAS) + S1 (generated CUDA, mma.sync) |
| `node_geo_cu.py` | 251 | S3 (generated CUDA): dx, dD, d radial |
| `edge_block.py` | 426 | `FusedEdgeBlock`: capacity state, CUDA graphs, custom ops, backward glue |
| `dynamis_fused.py` | 381 | `enable_fused`, UMA adaptor, skin neighbour list, graph entry |
| `fairchem_patches.py` | 153 | radial fold, RMS-norm / gate / EDE patches of the fairchem backbone |
| `fp16_patches.py` | 153 | FP16 GEMMs outside the edge op, exact Wigner switch |
| `graphed_predict.py` | 412 | whole-predict and piecewise CUDA graphs with padded edges |
| `lean_backbone.py` | 240 | lean path (`compile=False`): per-layer autograd Functions, `enable_lean`, `lean_forward` |
| `node_ops.py` | 354 | lean path: rms_sh norm, gate, residual kernels (Triton fwd / bwd), SO(3) GEMMs |
| `edge_mlp_ops.py` | 235 | lean path: radial MLPs of the 4 layers + EDE (FP16 GEMMs, LayerNorm + SiLU kernels) |
| `geo_ops.py` | 340 | lean path: edge geometry (distance, quaternion, Wigner D, envelope) fwd / bwd |

