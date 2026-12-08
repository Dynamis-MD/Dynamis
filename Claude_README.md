# Claude_README: multi-GPU fused UMA-s halo exchange series

Review notes for an AI code reviewer (and for humans who want the details). This file covers PRs A–C, which are
meant to be read together, and PR D (padded-capacity re-fit, at the end), which builds on PR B:

| PR | Branch | What | Depends on |
|---|---|---|---|
| A | `pr/halo-push-row-kernels` | vectorised warp-per-row halo push kernels | main |
| B | `pr/uma-multirank-skin` | UMA: skin neighbour list on several ranks, fewer per-call pushes | main |
| C | `pr/halo-push-device-sync` | device-side push synchronisation; the whole UMA call in one CUDA graph | A and B |
| D | `pr/uma-ecap-refit` | re-fit padded edge capacities at a repartition; re-capture warm-up OOM | B |

Every change keeps the previous behaviour behind a runtime switch, so A/B runs need no rebuild:

| Switch | Effect |
|---|---|
| `DYNAMIS_PUSH_KERNEL=legacy` | PR A off (element-wise push kernels) |
| `DYNAMIS_UMA_OPT=` (empty) | PR B's push trims off |
| `skin=0` | PR B's skin list off (`UMAModel(skin=...)`, dist_bench `--skin`) |
| `DYNAMIS_PUSH_SYNC=host` | PR C off (host generation counter, piecewise graphs) |
| `DYNAMIS_UMA_PIECEWISE=1` | PR C's push, but still piecewise graphs |

## Context and measurements

All measurements were taken on a GB200 node (4 GPUs, NVLink 5, CUDA Fabric handles active) with fused UMA-s
(`uma-s-1p2`, fused edge op, CUDA graph of the call), periodic CH4 boxes of 2k and 16k atoms, and the sfc_morton
edge-weighted partition. The driver is `benchmarks/uma_fused/dist_bench.py` (PR #176). Times are ms per force call,
median.

| W=4 | main | + B | + A | + C | W=1 (skin 0.5) |
|---|---|---|---|---|---|
| 16k | 22.94 | 18.00 | 17.10 | **16.56** | 46.3 |
| 2k | 10.27 | 6.01 | 5.84 | **5.33** | 8.16 |

Each step was A/B-tested on the same node in the same batch. Steps from different batches are accurate to ±0.2 ms.

The profiles behind each PR (16k, W=4):

- **main:** most of the GPU idle time in a call came from the eager per-call neighbour-list rebuild: radius graph,
  ghost-target filter (`nonzero`, a host sync), `pad_edges`, topology re-pack, i.e. hundreds of small launches with
  syncs in between. The call was 11 CUDA-graph segments with eager halo pushes between them. → PR B
- **Push kernels:** about 1.1 ms/call at ~85-90 GB/s, about 10% of NVLink 5. → PR A
- **Per push:** ~60 µs of host work (Python + C++ launch path + stream memops), and graph segment boundaries. → PR C
- **After all three:** the GPU is ~91% busy. What remains above the ideal W=1/4 time is kernel time, not
  communication:

  | Kernel group | Excess over ideal |
  |---|---|
  | NL compaction / tile re-pack | 0.9 ms |
  | Fused edge op | 0.8 ms |
  | aten fill/add/index | 0.7 ms |
  | triton | 0.65 ms |
  | Push (kernels + waits) | ~0.45 ms |
  | NCCL `balance_channels` | 0.24 ms |

---

## PR A: vectorised push kernels

**File:** `dynamis_model/src/csrc/exchange/ipc_exchange_kernels.cu`. Microbenchmark: `benchmarks/comm/bench_push.py`.

**Old kernels** (`gather_and_push_kernel`, `gather_ghost_grad_and_push_kernel`, still present) use one thread per
float. Per element they do an int64 `/` and `%`, a `binary_search_segment` over the peer offsets, a `PushTarget`
load, and a 4 B remote store.

**New kernels** (`gather_and_push_rows_kernel`, `gather_ghost_grad_and_push_rows_kernel`) use one warp per row in a
grid-stride loop:

- the peer and both row addresses are computed once per row;
- `copy_row_warp` copies the row with 16 B `float4` loads and stores (4 loads in flight per lane) when `F % 4 == 0`
  and both row pointers are 16 B aligned, otherwise with scalar loads and stores;
- the kernel ends with the same `__threadfence_system()`.

The launchers select the new kernels when `F >= 32` (`use_row_kernels`), so small widths (positions F=3, types F=1)
keep the old kernels. The grid is capped at 16 blocks per SM of 8 rows each (`row_kernel_blocks`).

**What to check:**
- Destination arithmetic: it must be identical to the old kernels, `(remote_offset + row - send_start) * F` and
  `(remote_offset + g - recv_offsets[peer]) * F`.
- The alignment test covers both pointers.
- `copy_row_warp` is a template over the load type: `__ldg`, or `__ldcg` for rows that a peer wrote (PR C uses that).

**Evidence:**

| Measurement | Result |
|---|---|
| Forward push kernel (W=4 16k F=1152) | 147 → 23.6 µs (~520 GB/s) |
| Back-to-back forward / backward push | 198 → 100 µs / 204 → 102 µs |
| UMA 16k / 2k | 18.04 → 17.10 ms / 6.06 → 5.84 ms (same-node A/B, 2 runs) |
| Exchanger tests | 536 pass (`test_gpu_direct_exchanger`, `test_ipc_exchange`, `test_ipc_exchanger`, `test_push_buffer`) |
| Forces vs legacy | rel 4e-9 (existing `index_add_` atomics order); energies bitwise equal |

---

## PR B: UMA, skin neighbour list on several ranks, push trims

**Files:** `dynamis_model/src/dynamis_model/nnp/uma.py`, `.../nnp/uma_fused/dynamis_fused.py`. One-GPU check:
`benchmarks/comm/check_skin_ghost.py`.

### Skin (Verlet) list with ghosts

`SkinNeighborList` previously ran only for W=1 (`num_local == num_atoms`).

- **Arguments:** `__call__(..., n_rows, n_tgt, token)`.
  - `n_rows` is the number of real rows (owned + real ghosts, which is a prefix of `PaddedGPUDirectExchanger`'s
    layout).
  - `n_tgt` is `num_local`. `_build` keeps only candidate edges with target < `n_tgt`, and padding self-loops go
    only on owned rows.
  - `token = (_halo_epoch, _buffers_epoch, num_atoms, num_local)` forces a rebuild when the halo changes.
    `_halo_epoch` is new: `initialize_buffers` bumps it on every repartition or halo rebuild, including padded ones
    that keep all shapes.
- **Displacement test:** covers all real rows, ghosts included. Positions are never wrapped in Dynamis, so ghost
  displacement is well defined between halo rebuilds.
- **`fast_call(..., token)` on several ranks:**
  - the prep graph (measure displacement, compact candidates into the padded list, re-pack tiles) is followed by
    one host sync of 3 scalars;
  - then `gp.agree(not ok)` runs, so every rank takes the same branch. This matters because the call graph contains
    NCCL all_reduces and halo pushes, and a rank that replays while another falls back would hang. The old eager
    path also did one `agree` per call;
  - then the whole-call graph is replayed.
- **Correctness argument:** the skin is inside the halo. A neighbour within cutoff+skin of an owned atom that is not
  in the halo can only matter after it moves inside the cutoff, and the existing drift watchdog (threshold = halo
  skin / 2) rebuilds the halo before that. That rebuild changes the token, which rebuilds the candidates. In short,
  the halo validity argument is unchanged.

### A: no push after the last layer

`DistributedESCNMDBackbone` pushed after every layer. After the last one the ghost rows are never read:
`MaskedHeadWrapper` uses `node_embedding[:num_local]`, and the final norm is per row. Dropping that push removes one
forward and one backward push per call, and two graph segments (11 → 9).

### B: per-call pushes

- **Atom types** are pushed once per halo (cached on `_halo_epoch`). The decision is collective, so the pushes stay
  paired across ranks.
- **Ghost forces** go back to their owners with one `exchanger.feature_push_backward(forces)`. This is exactly the
  backward of a push. Before, the code did a dummy push plus `dummy_full.backward(forces)` (autograd engine, extra
  tensors).

### What to check in PR B

- **Indentation-only hunk:** most of the `uma.py` diff is the re-indentation of the slow path under
  `if fast_out is None:`. The logic of that block is unchanged except `prefiltered and not use_skin`, because the
  skin list is already filtered.
- **`use_skin` condition:** it no longer requires `real_rows is None and num_local == num_atoms`.
- **Collective-only token:** the token must contain only collective state. Every rank attempts the fast path at the
  same calls; then `agree` decides.

### Evidence

- **`check_skin_ghost.py` (1 GPU, 2k and 16k):** builds a synthetic owned + ghost + pad layout from a real box,
  random-walks 60 steps, and changes the halo midway. At every step the skin list equals the exact radius graph on the
  same rows: same (source, target, cell offset) set, grouped by target, padding only on owned rows. Only pairs at
  |d − cutoff| < 1e-4 Å may differ (fp rounding); 2 such pairs at 16k.
- **UMA W=4 forces, skin vs no skin:** rel ~1.7e-4. This equals the W=4-vs-W=1 floor of 1.8e-4: the model's forces
  are summation-order sensitive at that level (total energy ~1.6e7 eV).
- **A+B alone:** rel 5e-9, energy bitwise equal.
- **`dist_bench --recapture-test`** (edge-capacity overflow, halo rebuild, repartition) and **`--perturb`** (skin
  rebuilds): OK, no hang, forces within the same floor.

---

## PR C: device-side push synchronisation, whole-call CUDA graph

**Files:**
- `dynamis_model/include/dynamis_model/exchanger.hpp`
- `src/csrc/exchange/ipc_exchange_kernels.cu` (section "Device-sync push path")
- `src/csrc/exchange/ipc_exchanger.cpp` (`fill_dev_meta`)
- `src/csrc/exchanger.cu` (`refresh_dev_meta`, `feature_push_forward_dev`, `feature_push_backward_dev`, routing)
- `src/dynamis_model_bindings.cpp`
- `src/dynamis_model/comm/exchanger.py` (`replay_safe`, the Padded device path)
- `nnp/uma.py` (one hunk: graph-mode selection)

Multi-GPU check: `benchmarks/comm/check_push_graph.py`.

### Why the pushes could not be captured

The generation `g = ++call_counter_` lives on the host and is baked as an immediate into `cuStreamWriteValue32`
(own counter) and `cuStreamWaitValue32` (every peer's counter ≥ g). The slot (`next_slot()`), `num_local`,
`total_send`, `total_recv`, the index and target tensors, and `PaddedGPUDirectExchanger`'s padding (host slicing)
are host state too. A capture freezes all of that. Hence `PiecewiseGraph`: a graph break at every push.

### Design

Same protocol and same memory layout (two slots, sync words `[0]` generation and `[1 + (g & 1)]` drift flag).
Only where the state lives changes.

**`DevPushMeta`** (in `exchanger.hpp`):
- One device struct per `FeatureExchanger`. It is `cudaMalloc`ed on first use and never freed or moved until the
  destructor, so its address is stable.
- It holds the own `x` / grad buffer bases and slot strides, `send_idx`, `send_off`, `recv_off`, fwd/bwd
  `PushTarget`s, the own counter, `peer_words` (= the existing `sync_word_ptrs_`), the watchdog flag pointers,
  `num_local`, `total_send`, `total_recv`, W and rank.
- **`refresh_dev_meta()`** fills it (`IPCExchanger::fill_dev_meta` provides the backend fields) and uploads it with
  `cudaMemcpyAsync` on the current stream, then a stream synchronize (setup path only).
  - It runs at the end of `complete_setup` and on `set_watchdog_flags` / `clear_watchdog_flags`.
  - It `TORCH_CHECK`s that the stream is not capturing.

**Forward** (`feature_push_forward_dev(local, n_out)`):
1. `out = empty(n_out, F)`; `out[:num_local] = local`.
2. **`dev_push_fwd`:** slot = (own counter + 1) & 1, read on device. It gathers from `local` directly, so the old
   copy-in to the IPC buffer is gone. Same row/vector scheme as PR A, then `__threadfence_system()`.
3. **`dev_sync`**, one block:
   - thread 0: g = own + 1; writes the drift flag to word `1 + (g & 1)`; `__threadfence_system()`;
     `st.release.sys` own[0] = g;
   - thread r (one per peer, in parallel): spins on `ld.acquire.sys(peer_words[r]) - g >= 0` (signed, wrap-safe)
     with `__nanosleep(32)`;
   - then the watchdog OR over all ranks' word `1 + (g & 1)` into `wd_global`. Same semantics as
     `watchdog_or_kernel`.
4. **`dev_gather_ghosts`:** rows `[num_local, n_out)`. Ghost j < `total_recv` comes from slot g & 1 (`__ldcg`); the
   rest are copies of `local` row 0 (Padded's padding).

**Backward** (`feature_push_backward_dev(grad)`, grad has ≥ `num_local + total_recv` rows):
1. **`dev_push_bwd`** pushes the ghost rows.
2. `grad_in = grad[:num_local].clone()`.
3. **`dev_sync`**.
4. **`dev_index_add`:** `grad_in[send_idx[i]] += slot row i`, with `float4` `atomicAdd` on sm_90+ and scalar
   otherwise.

**Routing:**
- `feature_push_forward` / `feature_push_backward` (the existing entry points) take the device path whenever
  `replay_safe()` (`dev_sync_ && dev_meta_ready_`) holds.
- `DYNAMIS_PUSH_SYNC=host` sets `dev_sync_ = false` and gives the old code path unchanged.
- The legacy single-slot `setup_ipc` path keeps host sync.
- `PaddedGPUDirectExchanger` calls the `_dev` methods with `n_out = n_full`, so it does no host slicing.
- `drift_flags.capture()` (device-to-host copy + event) is skipped while capturing; the eager position push carries it
  every call.

**Host bookkeeping:**
- `note_device_push()` increments the host `call_counter_` per device push. It is used only for `push_count()` and
  the existing `counter_reset_threshold` re-allocation. That re-allocation re-creates every rank's sync words at the
  same setup, so the device counters restart from 0 together.
- The device comparison is wrap-safe anyway.

**UMA:**
- When `exchanger.replay_safe`, `graphed_uma_call(piecewise=False)` captures the whole call as one graph: forward,
  autograd backward, pushes, and the `balance_channels` NCCL all_reduces.
- The graph bakes only the `DevPushMeta` address, F, and `n_out`. It therefore survives halo rebuilds that keep
  `num_local` and `n_full`, because the Padded `generation` is unchanged and so is the graph key, as before. It also
  survives transport-buffer re-allocation, since the pointers live in `DevPushMeta`.

### Invariants to review

1. **Write-after-read on the slots.**
   - Ghost data of generation g is read after my wait for g.
   - A peer writes generation g+2 into the same slot only after its own wait for g+1, which needs my publication of
     g+1. My publication of g+1 comes after my gather/index_add of g in stream order. Same argument as the host
     path.
   - The forward and backward slots are different buffers (x vs grad), and both are indexed by the same generation
     parity.
2. **Visibility of the push data before the signal.** The push kernel's remote stores must be visible at the peer
   before my release store of g in the next kernel. The design relies on kernel completion plus the push kernel's
   trailing `__threadfence_system()`, exactly as the host path relies on it before `cuStreamWriteValue32`.
3. **Every rank issues the same sequence of pushes.**
   - The generation is per rank and implicitly matched by count, as before.
   - Graph replays bump it on device. Eager calls (position push, force pull, type push on a halo change) use the same
     kernels, so mixed graph/eager sequences stay consistent.
   - `check_push_graph.py` interleaves extra eager pushes between replays to test this.
4. **Setup must not happen during a capture.** `refresh_dev_meta` checks this. Setup always runs eagerly
   (`initialize_buffers` from `Simulator`), and flag wiring happens at the first push after setup, which is the eager
   position push.

### Known differences and limitations

- **Spinning:** the wait spins in one block, while `cuStreamWaitValue32` uses no SM. Inside a whole-call graph
  nothing runs concurrently, so the cost is small. There is no timeout if a peer dies (same as before).
- **Wait set:** still all W−1 peers, now in parallel. Not done: neighbour-only waits, or senders signalling into
  the receiver's local memory for an O(1) local poll. This matters only at large W (NVL72). At W=4 a wait is about
  3.5 µs per peer.
- **Atomics order:** `dev_index_add` adds in a different order from `torch.index_add_`. UMA forces vs the host path
  differ by rel 4e-5 to 1.4e-4 (below the model's own order floor of 1.8e-4); energies are bitwise equal. It could be
  made deterministic with an owner-side gather.
- **CE path:** the `cudaMemcpyAsync` path (`ce_threshold_bytes > 0`) is not used by the device path.

### Evidence

- **`check_push_graph.py`** (W=4 16k F=128, W=4 2k F=1152, W=2 16k):
  - REF = a host-path exchanger (`DYNAMIS_PUSH_SYNC=host` at construction); DEV = a Padded device-path exchanger on
    the same halo. Features are integer-valued floats (global id + per-call/per-column offsets), so every result is
    exact;
  - eager DEV forward/backward equal REF;
  - one CUDA graph [forward push → `x*2+1` → backward push] is captured once and replayed 50 times with new inputs
    (extra eager DEV pushes interleaved): every replay is **bitwise equal** to REF;
  - then both exchangers are re-set up on another partition and back, and the same graph is replayed again: bitwise
    equal.
  - **Gap:** both alternative partitions had other row counts, so "a new halo with the same `n_full` through the same
    graph" is covered only end to end by the UMA `--recapture-test` below.
  - Timing of one forward + backward: graph 46 µs, device path eager 125 µs, host path eager 215 µs.
- **Exchanger tests:** the 536 tests pass in both modes (the default device path and `DYNAMIS_PUSH_SYNC=host`).
- **UMA** (same node, same batch):

  | | host sync | device push, piecewise | device push, whole graph |
  |---|---|---|---|
  | 16k | 17.10 ms | 16.78 ms | 16.56 ms |
  | 2k | 5.72 ms | — | 5.33 ms |

  `--recapture-test` and `--perturb`: OK; energies equal the host path bitwise, forces within the floor above.

---

## Reproduce

Build the extensions (dynamis_model changed: C++/CUDA). Data: any periodic `.xyz` with a `Lattice=` header; we used
the CH4 mixed boxes `ch4_2k_mixed.xyz` and `ch4_16k_mixed.xyz` (ask Huanyi). Set `export DYNAMIS_DATA_DIR=<dir>`.

```bash
# PR A / C: push microbenchmark (latency with all ranks aligned, back-to-back time, host cost, backward, kernel split)
torchrun --standalone --nproc_per_node=4 benchmarks/comm/bench_push.py --system ch4_16k_mixed
DYNAMIS_PUSH_SYNC=host DYNAMIS_PUSH_KERNEL=legacy torchrun ... benchmarks/comm/bench_push.py ...   # main behaviour

# PR B: skin list with ghosts vs exact radius graph (1 GPU)
python benchmarks/comm/check_skin_ghost.py --system ch4_16k_mixed

# PR C: pushes inside a CUDA graph == host path (bitwise), across replays and re-setups
torchrun --standalone --nproc_per_node=4 benchmarks/comm/check_push_graph.py --system ch4_16k_mixed --F 128

# exchanger unit tests, both sync modes
pytest -q dynamis_model/tests/test_gpu_direct_exchanger.py dynamis_model/tests/test_ipc_exchange.py \
          dynamis_model/tests/test_ipc_exchanger.py dynamis_model/tests/test_push_buffer.py
DYNAMIS_PUSH_SYNC=host pytest -q ...

# end to end (needs benchmarks/uma_fused from PR #176)
DB="benchmarks/uma_fused/dist_bench.py --data-dir $DYNAMIS_DATA_DIR --fused --graph --exchanger default \
    --skin 0.5 --system ch4_16k_mixed --iters 40"
torchrun --standalone --nproc_per_node=4 $DB --dump new.npz
DYNAMIS_PUSH_SYNC=host torchrun --standalone --nproc_per_node=4 $DB --dump host.npz
python benchmarks/uma_fused/dist_bench.py --compare new.npz host.npz
torchrun --standalone --nproc_per_node=4 $DB --iters 5 --recapture-test      # overflow / halo rebuild / repartition
torchrun --standalone --nproc_per_node=4 $DB --kprof --kprof-top 400         # per-kernel times
```

---

## PR D: re-fit padded edge capacities at a repartition (+ re-capture warm-up OOM)

Branch `pr/uma-ecap-refit`, on top of PR B. Files: `nnp/uma_fused/{dynamis_fused.py, edge_block.py,
graphed_predict.py}`.

### Problem

The fused path pads every edge list to a fixed capacity so the captured CUDA graphs keep their shapes. The padding
edges are self-loops beyond the cutoff: they contribute exactly zero, but every kernel still computes them. Three
capacities only ever grew:

| Capacity | Where | Headroom when (re)sized |
|---|---|---|
| `SkinNeighborList.E_cap` | skin list output, the whole-call graph's edge buffers | `pad` (1 %) |
| `GraphedPredict.E_cap` | same, non-skin path | `pad` (1 %) |
| `edge_block._CAP[dev]["E_cap"]` (+ tile / node capacities) | fused-op topology; S2 GEMMs, dh GEMM and Wigner pack run over all capacity rows | `CAP_HEADROOM` (15 %) |

`SkinNeighborList` is created once per model, so after a repartition that gives a rank fewer edges the rank keeps
computing up to its historical maximum. Measured with speed-aware load balancing (a prototype that moves ~10 % of
the atoms off a slow GPU; not part of this PR): the slow rank lost 11 % of its atoms but its padded edges rose to
13 %, so its busy time fell by only 3–5 % instead of ~10 %. In a plain MD run with periodic repartitions the
per-rank edge count drifts by well under 1 %, so the waste there is small; it matters whenever partitions change
size (load balancing, density changes, a repartition after a bad initial partition).

### Change

All three re-fit **only when the caller re-captures anyway**, so no re-capture is added:

- `SkinNeighborList.__call__`: `resized` = the row count of `pos` (N) or the owned count `n_tgt` changed. Both are in
  `GraphedUMACall._make_key` and in the skin token, so the whole-call graph re-captures and `fast_call` is skipped on
  that call. Then `E_cap = int(E * max(pad, ECAP_REFIT_PAD)) + 1` if that is smaller; `self.prep = None`. A halo
  rebuild that changes only `n_rows` (ghosts inside the padded ghost block) does not re-fit (it would not re-capture).
- `GraphedPredict.__call__` (non-skin): re-fit when the atom count N changed (`N != self._last_N`), then the key is
  recomputed with the new `E_cap`.
- `edge_block._cap_topology(..., shrink=True)`: re-allocate when `(int(E * CAP_HEADROOM) + 1) * CAP_SHRINK <
  E_cap`. Called with `shrink=True` only from `GraphedPredict._recapture` (`_update_topology(shrink=True)`); the
  per-call path passes `shrink=False`. A re-allocation bumps `gen`, which invalidates the per-block graphs, the skin
  prep graph and the geometry cache. Grow at E > cap, shrink at E < cap / (1.15 * 1.05): hysteresis, no flapping.
- Re-fit headroom `ECAP_REFIT_PAD = 1.03` (vs the 1 % grow pad): right after a repartition the edge count still
  drifts, and a 1 % headroom would add grow re-captures.

`_recapture` warm-up OOM (64k atoms per GPU): a re-capture that needs a warm-up (capacity re-allocation, i.e. the
shrink above, or a growth) ran the warm-up outside the graph pool while the old whole-call graph still held its pool
(~94 GB of transients at 64k atoms per GPU): the next partition a few % larger OOMed. For large systems
(`E > edge_block._SHARED_POOL_MIN_EP`) the old graph is now dropped and the capture goes into a fresh pool. The old
pool is never captured into again, so its use count reaching zero cannot trip the allocator assert that the comment
above it describes; `empty_cache()` returns its blocks. Nothing else holds `self.pool` (`PiecewiseGraph` keeps its own
reference, which dies with the old graph; the skin prep graph and per-block graphs use other pools).

### Switches (all `1` by default; `0` restores the previous behaviour exactly)

| Switch | Effect |
|---|---|
| `DYNAMIS_UMA_ECAP_REFIT=0` | skin and non-skin `E_cap` only grow |
| `DYNAMIS_UMA_ECAP_REFIT_PAD=1.03` | headroom of a re-fit |
| `DYNAMIS_UMA_CAP_SHRINK=0` | fused-op capacity only grows (default `1.05`: shrink when oversized by > 5 %) |
| `DYNAMIS_UMA_RECAPTURE_FRESH_POOL=0` | keep the old graph's pool through the warm-up |

### What to check

- No path shrinks a capacity without a re-capture of every graph that baked the old size in (whole-call graph, skin
  prep graph, per-block fused graphs).
- Several ranks: a shrink is rank-local, so after an agreed re-capture one rank may warm up while another does not.
  Both paths run two predicts' worth of collectives (warm-up + capture, or capture + `g.replay()`), so they stay
  paired, but only while `warmup_recapture == 1`. That was true before; this PR makes rank-local re-allocations
  routine at repartitions.
- Each fused-op shrink compiles new CuTe kernels (seconds; the other ranks wait at the next collective). The kernel
  caches in `k2_cute.py` / `k0r_cute.py` are keyed by shape and never evicted; the 5 % hysteresis keeps the number of
  distinct shapes small.
- A repartition that keeps both N and the owned count unchanged (padded exchanger) does not re-capture and so does
  not re-fit: harmless, just not covered.

### Evidence (GB200, W=4, CH4 16k)

- `check_skin_ghost.py --system ch4_16k_mixed --steps 60` (1 GPU, a repartition at step 30): `grows 1, shrinks 1`,
  E_cap 138291 → 135340 for E 131398 (3 %), no missing / extra / bad pairs.
- `test_uma_fused_skin_pack.py`: pass.
- `dist_bench --recapture-test` (overflow / halo rebuild / repartition): OK.
- 16k timing and energies / forces vs all switches at 0: identical energies, forces rel 4e-9 (no repartition in this benchmark, so the same capacities), 17.96 vs 17.98 ms per call.
- With the speed-balance prototype on a GPU that is ~6 % slow (power capped): 32k atoms per GPU 110.9 → 107.9 ms per
  step, 64k 216.4 → 209.9 ms; without this PR the same prototype gave no gain at 64k.

```bash
python benchmarks/comm/check_skin_ghost.py --system ch4_16k_mixed --steps 60
pytest -q dynamis_model/tests/test_uma_fused_skin_pack.py
DB="benchmarks/uma_fused/dist_bench.py --data-dir $DYNAMIS_DATA_DIR --fused --graph --exchanger default --skin 0.5 \
    --system ch4_16k_mixed"
torchrun --standalone --nproc_per_node=4 $DB --iters 5 --recapture-test
torchrun --standalone --nproc_per_node=4 $DB --iters 40 --perturb 0.05 --dump new.pt
DYNAMIS_UMA_ECAP_REFIT=0 DYNAMIS_UMA_CAP_SHRINK=0 DYNAMIS_UMA_RECAPTURE_FRESH_POOL=0 \
    torchrun --standalone --nproc_per_node=4 $DB --iters 40 --perturb 0.05 --dump old.pt
python benchmarks/uma_fused/dist_bench.py --compare old.pt new.pt
```

## PR E: lean path, the fused UMA-s forward without torch.compile

Branch `pr/uma-lean-path`, on top of PR C and PR D. Only UMA-side Python: new
`nnp/uma_fused/{lean_backbone, node_ops, edge_mlp_ops, geo_ops}.py`; small edits in `nnp/uma.py` (dispatch),
`nnp/uma_fused/edge_block.py` (in-place buffers), `nnp/uma_fused/dynamis_fused.py` (assertion). Off by default:
used when `UMAModel(fused=True)` gets `inference_settings.compile=False` (`dist_bench --settings tf32eager`). The
compiled path is unchanged.

### Problem

On several ranks `torch.compile` does not compile the backbone's forward (torch 2.13):

- the halo push is called in the layer loop. It must not be traced (`exchanger.py`: inductor would functionalise
  the in-place writes into peer-mapped memory), so it is a graph break, and dynamo does not support graph breaks
  inside a `for` loop: "Skipping the frame and falling back to eager". The top-level forward (edge embedding, layer
  loop, `balance_channels`, final norm) then runs eagerly; only the blocks are compiled, each as its own frame;
- `torch.distributed.nn.functional.all_reduce` raises under compile, which makes `balance_channels` eager too.

One rank has neither call and compiles as one frame. Measured cost at W=2..16 (kprof, 64k atoms/GPU): 33 more
whole-tensor device copies per call, 24 more element-wise adds in the backward, 30 more fills, i.e. about 15 ms of
a 205 ms call. Making the frame compile (custom ops for the collective and the push) hits a second problem:
`num_local` is an int attribute of the module, so every repartition recompiles the frame.

### Change

No dynamo at all on this path. `lean_backbone.lean_forward` replaces `DistributedESCNMDBackbone.forward`:

| Piece | Function | Kernels |
|---|---|---|
| edge geometry: distance, Wigner D, envelope-scaled inverse | `geo_ops.GeoFn` | Triton, fp32, hand-written backward down to `d pos` (deterministic scatter) |
| 4 layer radial MLPs (to their last hidden) + the EDE radial MLP | `edge_mlp_ops.RadialFn` | one FP16 GEMM for the 5 first layers, Triton LayerNorm+SiLU, per-MLP FP16 GEMMs |
| edge-degree embedding scatter | existing fused op | |
| one message-passing layer | `lean_backbone._LayerFn` | `node_ops` (Triton) + cuBLAS FP16 GEMMs + the fused edge op + the exchanger push |
| charge balance + final norm (l=0 row only) | `lean_backbone._FinalNormFn` | `node_ops` |

`_LayerFn.forward`, in order: charge-balance correction `c` (one `all_reduce` of a [C] vector, from the second
layer on) -> `h = norm_1(x - c)` (+ system embedding) -> halo push of `h` -> fused edge op -> `x1 = m + (x - c)`
and `z = norm_2(x1)` in one kernel (m-major FP16 output) -> gate linear, per-degree SO(3) GEMMs, gate activation,
SO(3) GEMMs -> `x2 = x1 + v`. Points worth checking:

- **Each layer pushes `h`, not `x`.** Ghost rows are read only as edge sources, i.e. as `norm_1` output. The
  owner computes `norm_1` on its rows anyway; the receiver then needs no norm over ghost rows and the layer I/O is
  owned rows only (`[n, 9, C]`). Same number of pushes per call (one per layer). The backward returns the ghost
  gradient of `h` to the owner (`feature_push_backward`), which adds it before its own `norm_1` backward.
- **The balance correction is never materialised.** `x - c` is formed inside the norm kernels (`c`, `cb`
  arguments). Backward: `_balance_bwd` adds `-(column sum of gx)/natoms` on the l=0 row in place; the column sum is
  all-reduced (same structure as autograd through `balance_channels`).
- **Hand-written backward.** `_LayerFn.backward` returns gradients for `x_in`, the radial `h`, and both Wigner
  tensors. `node_ops` kernels have forward/backward pairs (`_norm_fwd/_norm_bwd`, `_gate_fwd/_gate_bwd`,
  `_resid_fwd`); `so3_mm` is the same GEMM with the transposed weight.
- **Layouts.** Block I/O is atom-major fp32 `[n, 9, C]`; the FFN operands are m-major FP16 `[9, n, C]`, so every
  degree l is one plain GEMM over a row range.
- **Runtime shapes.** n, N, E are kernel arguments. Triton compiles once per constexpr variant, never per size: a
  repartition recompiles nothing. The whole-call CUDA graph is re-captured when N changes, as before.
- **In-place buffers in the edge op** (`edge_block.py`): `hbuf_for` hands the radial MLP the block's fixed-address
  `h` buffer, and the norm backward writes `dOut` into the op's `dout` buffer; `_fwd` / `_bwd` skip their copy when
  the pointers are equal (`data_ptr()` guards). The compiled path still passes its own tensors and copies.
- **Numerics** follow the FP16-patched compiled path (`fairchem_patches`, `fp16_patches`): same casts, FP16 GEMM
  operands, fp32 norms. Differences are fp32 summation order only.
- **Requirements** (asserted in `enable_lean` / `lean_forward` / `UMAModel`): uma-s, one system per call, charge
  balance without spin-balanced channels, the fixed Wigner frame (`geo_ops.supported(backbone)`), and on several
  ranks the whole-call graph (replay-safe exchanger, PR C). The
  piecewise multi-rank graph with `compile=False` raises.

### Results

16 GPUs, 4 nodes, one NVLink domain, ms per call (energy + forces), fused + whole-call graph + skin 0.5 A. Measured
on the development branch, which also had PR F's counters and PR I's receive slots (worth about 1 %):

| atoms/GPU | path | W=1 | W=2 | W=4 | W=8 | W=16 | W=16 vs W=1 |
|---|---|---|---|---|---|---|---|
| 32k | lean | 78.1 | 84.7 | 85.6 | 84.8 | 88.7 | 88 % |
| 32k | compiled | 85.8 | | | | 105.3 | 81.5 % |
| 64k | lean | 156.5 | 166.1 | 166.9 | 172.9 | 173.0 | 90.5 % |
| 64k | compiled | 174.8 | | | | 205.3 | 85 % |

Lean is 9–10 % faster on one GPU and 15.8 % faster at W=16. Per-kernel profile at 64k, W=16 minus W=1: +25 ms,
of which 15.1 waiting in the push synchronisation, 4.5 NCCL, 2.0 device copies, 1.8 push data movement, 1.2 GEMMs.

### Verification of this branch

1 node, 4 GB200, uma-s-1p2, fused + whole-call graph + skin 0.5 A:

- **Kernel checks** (max |diff| / max |ref| against the patched fairchem modules): node ops h 1.6e-7, x2 3.4e-4,
  y0 2.1e-4, d/dm 1.8e-4, d/dx 1.7e-4; radial MLP forward <= 7.2e-4, d/d(dist) 3.1e-4; geometry dist 1.4e-7,
  Wigner D 2.2e-6, D^-1 with envelope 2.9e-6, d/d(pos) 4.8e-7.
- **`test_uma_fused_model.py`:** 2 passed (`compile=True` and `compile=False`; needs `DYNAMIS_DATA_DIR`).
- **Forces against the FP32 reference, 16k atoms:** rel 1.47e-3 (lean, W=1), 1.49e-3 (lean, W=4), 1.49e-3 (compiled,
  W=4), 1.49e-3 (lean, W=2, no CUDA graph). Lean against compiled at W=4: 7.1e-4; lean W=4 against W=1: 6.7e-4.
- **Speed:** 16k, W=4: 13.84 ms/call lean (first call 19.9 s) against 16.55 ms compiled (first call 56.9 s).
  32k/GPU, W=4: 85.20 ms/call, 64.65 GiB allocated.
- **`dist_bench --recapture-test`, W=2:** OK.
- **MD, 16k, W=4, repartition every 20 steps:** 14.07–14.20 ms/step, no hang.
- **`dynamis/tests`, W=2:** 68 passed, 17 skipped.

### Two problems on main found during this verification (neither is caused by this stack)

**1. Halo send and receive lists can disagree by one row.** `build_halo_maps` derives a rank's send lists and
receive lists from that rank's own radius graph and relies on the graph being symmetric. Across a periodic boundary
the two ranks compare different float32 expressions with the ghost cutoff (`x_i - (x_j + shift)` on one,
`x_j - (x_i - shift)` on the other), so a pair at the cutoff can be an edge on one rank only. The sender then pushes
one row more or fewer than the receiver's ghost block holds; until the next halo build every push shifts the rows
behind it and overwrites the first row of the next peer's block, or leaves the last row with stale data of the
shared buffer.

- Reproduced with `build_halo_maps` alone (main's `dynamis_state`, 128k atoms, W=4, positions jittered by 0.05 A):
  41 of 3000 builds have one pair of ranks that disagree (sender one row more 21 times, one fewer 20 times). All 41
  pairs cross a periodic boundary and are within 6e-6 A of the 6.5 A ghost cutoff.
- In MD (128k, W=4, 0.5 fs, 240 steps, halo rebuilt about every 6 steps) about a third of the runs leave the common
  energy trajectory by 50–80 meV (once 1.66 eV, once a device assert on a garbage atom type) from the step after
  such a build; runs without it agree to 2–4 meV of -1 273 892 eV. Lean and compiled paths, device and host
  synchronisation alike.
- With the send lists taken from the peers' receive lists after every halo build (two small all-gathers; branch
  `claude/halo-reconcile`, based on main, not part of this stack): 36 of 36 runs within 2.2–3.8 meV, 17 of them
  with at least one build that needed the correction.

**2. `dynamis/tests` on 2 ranks sometimes aborts with "CUDA error: an illegal memory access"** when the LJ reference
fixtures are missing (31 tests fail with FileNotFoundError; the abort comes in a later test). Rate: 2 of 8 runs on
main (347394d), 2 of 6 on this branch, 2 of 10 on PR H's branch. Not seen with the fixtures present (few runs).
Cause not investigated.

### Tests

- `benchmarks/uma_fused/check_node_ops.py`, `check_edge_mlp.py`, `check_geo.py`: each kernel group, forward and
  backward, against the patched fairchem modules with random upstream gradients (tolerances in the scripts; the FP16
  parts agree to about 1e-3 relative, the fp32 parts to 1e-5).
- `dynamis_model/tests/uma_fused/test_uma_fused_model.py` now runs with `compile=True` and `compile=False`.
- End to end against the FP32 reference (`fp32_reference.py` / `compare_reference.py` of PR #176), 16k atoms.

### Not in this PR

- Repartition still re-captures the whole-call graph when N changes (about 0.3 s). Padding N to a capacity is a
  separate change.
- `balance_channels` uses the plain collective; the lean path does not use `torch.distributed.nn`.

## PR F: device-side counters of the time a rank waits for its peers

Branch `pr/push-wait-counters`, on top of PR E. Files: `exchange/ipc_exchange_kernels.cu` (`dev_sync_kernel`),
`exchanger.{hpp,cu}`, bindings, `comm/exchanger.py`, new `comm/wait_timer.py`, two call sites in `nnp/uma.py`, one
in `uma_fused/lean_backbone.py`. No behaviour change; the counters are the load measurement PR H needs.

Why on the device: with the whole-call CUDA graph (PR C) the host sees one replay per step. Every rank's step takes
the same wall time, because all ranks synchronise in every layer. A slow rank is visible only as the time the
*other* ranks spend waiting, and that happens inside the graph.

- **Push synchronisation.** `dev_sync_kernel` already spins until every peer's generation counter has arrived.
  It now reads `%globaltimer` when it starts and when the last peer arrives and adds the difference to
  `DevPushMeta.wait_stats[0]` (ns) and 1 to `wait_stats[1]` (syncs). One thread, two 64-bit adds per sync; the
  buffer has a fixed address, so it is safe in a captured graph. `FeatureExchanger::copy_wait_stats(out)` enqueues
  a device copy of the two counters (no host sync), so a caller can snapshot them per step and read them later.
- **NCCL collectives.** `wait_timer.py`: one-thread Triton kernels record `globaltimer` before and after an
  `all_reduce` and accumulate the difference in a device tensor. Two forms: `timed_all_reduce` (custom op
  `dynamis::wait_timer_mark` around `dist_nn.all_reduce`, usable under `torch.compile`, used by the compiled
  `balance_channels`) and `timed_all_reduce_` (in place, used by the lean path). Disabled (`wait_timer.enable`
  not called): both are the plain collective.
- An `all_reduce` on the stream is not only waiting: it includes the reduction itself (tens of µs for a [C]
  vector). For load measurement the constant part cancels between ranks.

Checks: `benchmarks/comm/check_push_graph.py` step 5 (the last rank sleeps on its GPU before each of 20 graph
replays: every other rank must count at least 0.6x the sleep as waiting, the slow rank at most 0.4x, 2 syncs per
replay); `benchmarks/comm/check_wait_timer.py` (rank 1 sleeps before every `all_reduce`: eager, in place, and
inside `torch.compile` + CUDA graph; gradients equal to `dist_nn.all_reduce`).

### Verification of this branch

Run on a build of PR H's branch, whose `dynamis_model` tree is identical to this one (1 node, 4 GB200):

- **Exchanger suites** (`test_gpu_direct_exchanger.py`, `test_ipc_*`, `test_push_buffer*`): 537 passed, with the new
  `test_padded_exchanger_wait_counters_2gpu`.
- **`check_push_graph.py`, W=4:** PASS on every rank. For a 2.222 ms sleep per replay on the last rank, the three
  other ranks count 1.966–1.967 ms as waiting and the sleeping rank 0.009 ms.
- **`check_wait_timer.py`, W=2** (rank 1 sleeps about 1 ms before every `all_reduce`): rank 0 counts 0.94 ms/step
  eager, 0.96 in place, 1.10 compiled + graph; rank 1 counts 0.01–0.05; gradients match `dist_nn.all_reduce`.
- **UMA-s 16k, W=4, counters in the graph:** forces equal to PR E's within PR C's run-to-run floor (rel 5.1e-5
  compiled, 7.4e-5 lean; energies bitwise equal). 16.56 ms (compiled) and 13.87 ms (lean) per call against 16.55 and
  13.84 without the counters.

## PR G: SFCPartitioner per-rank capacities

Review notes for an AI code reviewer. Branch `pr/sfc-rank-capacity`, based on main, `dynamis_state` only. It is
the partitioner half of speed-aware load balancing (the controller is a later PR that needs the halo-exchange
series); on its own it adds an API and changes no result.

### What

`AbstractPartitioner::set_rank_capacity(capacities)`: relative shares of the total weight per rank (any positive
scale; empty = equal). `SFCPartitioner` cuts the curve so that rank k's share of the weight (edge counts when
`edge_weighted`, atoms otherwise) is proportional to its capacity. `KDTreePartitioner` and
`SimpleSpatialPartitioner` reject non-uniform capacities with an error (bisection by capacity is not implemented).

### How

- Capacities are stored as int64 fixed point with mean 2^16 (`capacity_prefix()`: W+1 prefix sums, exact).
- `assign_partition_capacity_kernel` (`sfc_kernels.cu`): with `cs` the inclusive weight prefix of an atom along
  the curve and `total` the sum, the atom goes to the largest k with `cap_prefix[k] * total <= cs * cap_prefix[W]`
  (binary search over W+1 entries, all int64). Atoms with weight 0 follow the same rule (they land with the
  preceding weight).
- Capacities that are equal after the fixed-point rounding (or none) give an empty prefix, and `do_partition` then
  takes the existing equal-split path: the partition is bit-identical to main (`test_equal_capacity_is_identical`).
- The CPU fallback applies the same integer rule (`test_cpu_matches_cuda`).
- Overflow: `cap_prefix[W]` is about `W * 2^16`, so the products stay below 2^63 while `total * W < 2^47` (about
  1.4e14 / W edges; 2e12 at W=72). This is a documented limit (comment in `sfc_kernels.cu`), not checked at run time.

### Tests

`dynamis_state/tests/test_rank_capacity.py`: equal capacities == the partition without capacities (unit and edge
weights, both curves), shares follow the capacities, CPU == CUDA, every rank computes the same labels, invalid
values and the partitioners without support raise.

### Verification of this branch

Run on a build of PR H's branch, whose `dynamis_state` tree is identical to this one (1 GB200 node):
`test_rank_capacity.py`, `test_sfc_partitioner.py`, `test_kdtree_partitioner.py`, `test_simple_partitioner.py`:
141 passed. This branch was not built on its own.

## PR H: speed-aware dynamic load balancing

Branch `pr/speed-balance-dlb`, on top of PR F, with `pr/sfc-rank-capacity` (PR G, based on main) merged in.
Files: new `dynamis/src/dynamis/speed_balance.py`, hooks in `dynamis/src/dynamis/simulator.py`,
`dynamis/tests/test_speed_balance.py`, `benchmarks/comm/bench_speed_balance.py`. Off by default
(`SimulatorConfig.speed_balance = None`).

### Problem

The partition balances edges, and it does so to 0.1–0.4 %. The GPUs are not equally fast: measured GEMM throughput
on healthy GB200 GPUs ranges over about 14 %, and one GPU that runs power-capped slows every kernel by about 8 %.
All ranks synchronise in every layer, so the step time is set by the slowest rank and the others wait (W=16, 64k
atoms/GPU, one slow GPU: about 22 ms of a 220 ms step).

### Rules: GROMACS dynamic load balancing (`-dlb auto`), on SFC capacities

The controlled quantity is the per-rank capacity of PR G (GROMACS moves cell boundaries; a space-filling curve
has one dimension, so a capacity per rank is the whole state).

1. **Load** of a rank in a window (the steps between two repartitions, minus the first `skip_steps`): step time
   minus the time waited for peers (PR F's counters), summed over the window, minus the largest step (GROMACS drops
   the slowest step too; here it absorbs neighbour-list rebuilds and re-captures). Per-step data are recorded with
   CUDA events and enqueued counter copies; nothing is read back before the repartition.
2. **Turn on** (mode `auto`): performance loss = sum over windows of (max load - mean load) / sum of step time.
   Checked at window `first_check` (3) and then every `check_on_interval` (100): on if the loss is at least
   `loss_on` (2 %). The step time before turning on is remembered.
3. **Update** (every window while on): `imb_r = (load_r - mean) / mean`; `cap_r *= 1 - sc * imb_r` with
   `sc = relax * min(1, max_change / max|relax * imb|)` (`relax` 0.5, `max_change` 10 %), then clipped to
   `[min_capacity, max_capacity]` = [0.8, 1.25] with the remaining ranks renormalised. The upper bound is ours
   (memory headroom of a rank that takes over work); GROMACS has only the lower one.
4. **Turn off**: every `check_off_interval` (20) windows, if the running average of the step time is above the
   remembered one, capacities go back to equal. If balancing is found worse twice within `forever_off_checks`
   checks it stays off.

Mode `on` skips rules 2 and 4 (tests, benchmarks).

### Code

- `SpeedBalancer.begin_step` (every step, no host sync) / `end_window` (reads the events and counters once) /
  `decide` (pure function of the gathered loads and the current capacities; `test_speed_balance.py` drives it with a
  rank model, no GPU needed).
- `Simulator.update_rank_capacity`: before each repartition, `end_window`, one `all_gather` so that every rank
  takes the same decision from the same numbers, `decide`, `partitioner.set_rank_capacity`.
- Requires an SFC partitioner (`ValueError` otherwise) and an exchanger with the device-side counters.

### Results

Real slow GPU (node b3-35, GPU 3: 1152–1159 TFLOPS vs 1265–1326 for its neighbours), compiled fused UMA-s, ms/step,
measured on the development branch:

| W | atoms/GPU | off | auto, converged | change | slow rank's capacity |
|---|---|---|---|---|---|
| 4 | 32k | 110.6 | 107.3 | -3.0 % | 0.948 |
| 4 | 64k | 216.8 | 209.9 | -3.2 % | 0.955 |
| 16 | 64k | 221 | 210–211 | -4.8 % | |
| 16 | 32k | 111.5–112 | 107.4–109.8 | about -3 % | |

The busy-time imbalance goes from 5–8 % to about 1 % within 3–5 windows. On equal GPUs the loss stays under 2 %
and balancing never turns on. What it cannot remove: drift faster than the repartition interval, and the per-segment
maximum over ranks (the slowest rank changes from layer to layer; about 5 ms of a 210 ms step at W=16).

An emulated slow rank is misleading unless every kernel is slowed in proportion: a sleep in one segment is not
removed by moving atoms.

### Verification of this branch

1 node, 4 equal GB200, UMA-s 16k atoms, repartition every 20 steps, 120 steps
(`benchmarks/comm/bench_speed_balance.py`):

| run | ms/step (median per window) | controller |
|---|---|---|
| lean, no controller (PR E build) | 14.07–14.20 | |
| lean, `mode="auto"` | 14.09–14.20 | loss 0.91–0.97 % < 2 %: stays off, capacities 1 |
| lean, `mode="on"` | 14.15–14.28 | on at the 3rd window; capacities 0.990 0.986 1.007 1.017 after 3 updates |
| compiled, `mode="on"` | 16.87–17.06 | on at the 3rd window; capacities 0.981 0.988 1.009 1.022 |

- **Tests:** `dynamis/tests/test_speed_balance.py` 10 passed (CPU, and under `torchrun --nproc_per_node=2`);
  `torchrun --nproc_per_node=2 -m pytest dynamis/tests` (with the LJ fixtures) 78 passed, 17 skipped;
  partitioner tests 141 passed.
- **Not re-measured on this branch:** the slow-GPU results above (development branch), and anything at W=16.
