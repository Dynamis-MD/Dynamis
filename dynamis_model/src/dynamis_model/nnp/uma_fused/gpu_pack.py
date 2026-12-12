"""GPU tile packing for the fused UMA-s edge block (edge_block.py, capacity mode).

Target segments are packed into 128-edge tiles with <= MAX_SLOTS segments; a tile starts at the next unassigned
segment in graph order and is filled greedily with the largest segment that still fits from a look-ahead window of
`window` segments (ties -> the earliest); on the GPU and with NO host sync:

    perm, slot, tile_nodes, counts = pack_node_tiles_gpu(tgt, tile_cap, window=32)

* tgt: [E] int (edges grouped by target, e.g. radius_graph_pbc_cuda output)
* tile_cap: capacity in tiles (buffers are sized tile_cap * 128); tiles >= counts[0] are empty
  padding tiles (perm -1, slot 0, tile_nodes -1) -> with zero Dinv rows they contribute nothing.
* A target with more than 128 edges is split into chunks of 128 edges (the last one shorter); every chunk is packed as
  a segment of its own. The first chunk keeps the target's row in tile_nodes; continuation chunk number v (in
  segment order; the chunks of one target are consecutive) gets the VIRTUAL row `virt_base + v`: K2 writes each
  chunk's partial sum to its own row (no two tiles write one row -> no atomics), `virt_reduce` then adds the virtual
  rows to the target's row in chunk order (fixed order -> bitwise reproducible). virt_cap = E // 128 rows are always
  enough (a continuation chunk follows 128 edges of the same target), so there is no limit on the degree.
* counts (device int32 [NCOUNTS]): [0] num_tiles, [1] num_segments (chunks), [2] overflow flag (tiles > tile_cap),
  [3] error flag (2: edges not grouped by target, i.e. more target segments than seg_cap; 1 / 3: internal),
  [4] largest target degree, [5] virtual rows in use, [6] targets with more than 128 edges, [7] target segments.
  The caller checks the flags lazily (one sync per neighbour-list rebuild at most) and re-packs at a larger capacity
  if needed.

Kernels (generated CUDA, common.nvcc_build + ctypes):
  seg_scatter    grid over edges: target segment starts (tgt[i] != tgt[i-1]) -> compacted via a torch cumsum
  split_count    grid over target segments (blocks of SPLIT_BLK): chunks per target, prefix sum inside the block
  split_scatter  chunk starts (= the segments everything below works on), virtual rows of the continuation chunks
  greedy_chunk   one warp per chunk of PACK_CHUNK consecutive segments runs the greedy (window candidates = lanes,
         max-length pick = __reduce_max_sync, segment lengths in shared memory)
  tiles_gather   concatenates the chunks' tiles in chunk order (result = a single greedy over the whole list, except
         that the look-ahead window does not cross chunk boundaries)
  fill           grid over tile_cap * 128 packed slots: perm / slot / tile_nodes
  virt_reduce    node_out[target] += node_out[virtual rows of the target] (after K2; a no-op without over-full targets)
"""
import ctypes

import torch

from dynamis_model.nnp.uma_fused.common import nvcc_build

MAX_EDGES = 128
PACK_CHUNK = 1024   # segments per greedy chunk (one warp each; a single warp over all segments took ~2 ms at 16k atoms)
SPLIT_BLK = 1024    # target segments per block of split_count / split_scatter (= threads per block)
NCOUNTS = 8         # length of the device `counts` vector (module docstring)
VR_BLOCKS = 1024    # blocks of virt_reduce (each strides over the virtual rows)

_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#define SPLIT_BLK %(SPLIT_BLK)d

// target segments: seg0[k] for k < n (n = counts[7]); seg0[n] = E
__global__ void seg_scatter(const int64_t* __restrict__ tgt, const int64_t* __restrict__ csum, int* __restrict__ seg0,
                            int* __restrict__ counts, int E) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= E) return;
  bool st = (i == 0) || (tgt[i] != tgt[i - 1]);
  if (st) seg0[csum[i] - 1] = i;
  if (i == E - 1) { int n = (int)csum[i]; seg0[n] = E; counts[7] = n; }
}

// A target with more than 128 edges is cut into chunks of 128 (the last one shorter). One block per SPLIT_BLK target
// segments, one thread per segment: chunks of the segment, exclusive prefix sum inside the block (loc), block total
// (blk_sum); counts[4] = largest degree, counts[6] = targets with more than 128 edges (integer max / sum: order-free).
__global__ void __launch_bounds__(SPLIT_BLK) split_count(const int* __restrict__ seg0, int* __restrict__ loc,
        int* __restrict__ blk_sum, int* __restrict__ counts, int seg0_cap) {
  __shared__ int sa[SPLIT_BLK], sb[SPLIT_BLK];
  const int n0 = counts[7];
  const int t = threadIdx.x, k = blockIdx.x * SPLIT_BLK + t;
  const int len = (n0 <= seg0_cap && k < n0) ? seg0[k + 1] - seg0[k] : 0;
  const int nch = (len + 127) >> 7;
  sa[t] = nch;
  __syncthreads();
  int* in = sa; int* out = sb;
  for (int d = 1; d < SPLIT_BLK; d <<= 1) {       // Hillis-Steele inclusive scan
    out[t] = in[t] + (t >= d ? in[t - d] : 0);
    __syncthreads();
    int* x = in; in = out; out = x;
  }
  loc[k] = in[t] - nch;
  if (t == SPLIT_BLK - 1) blk_sum[blockIdx.x] = in[t];
  const int wmax = __reduce_max_sync(0xffffffffu, len);
  const int wover = __popc(__ballot_sync(0xffffffffu, len > 128));
  if ((t & 31) == 0) {
    if (wmax > 0) atomicMax(&counts[4], wmax);
    if (wover > 0) atomicAdd(&counts[6], wover);
  }
  if (k == 0 && n0 > seg0_cap) counts[3] = 2;
}

// chunk starts seg_start[c] for c < n (n = counts[1] = all chunks, in target-segment order); seg_start[n] = E.
// seg_virt[c] = -1 for the first chunk of a target, else the virtual row v of this continuation chunk
// (v = c - k - 1 for a chunk of target segment k: the continuation chunks before it); vreal[v] = the target's row,
// vcnt[v] = number of continuation chunks of the target for its first one (v .. v + vcnt[v] - 1), 0 for the others.
__global__ void __launch_bounds__(SPLIT_BLK) split_scatter(const int* __restrict__ seg0, const int* __restrict__ loc,
        const int* __restrict__ blk_sum, const int64_t* __restrict__ tgt, int* __restrict__ seg_start,
        int* __restrict__ seg_virt, int* __restrict__ vreal, int* __restrict__ vcnt, int* __restrict__ counts,
        int seg0_cap, int seg_cap, int virt_cap, int E, int nblk) {
  __shared__ int sbase;
  const int n0 = counts[7];
  const bool bad = n0 > seg0_cap;
  if (threadIdx.x == 0) { int off = 0; for (int j = 0; j < (int)blockIdx.x; ++j) off += blk_sum[j]; sbase = off; }
  __syncthreads();
  const int k = blockIdx.x * SPLIT_BLK + threadIdx.x;
  if (!bad && k < n0) {
    const int s0 = seg0[k], nch = (seg0[k + 1] - s0 + 127) >> 7;
    const int c0 = sbase + loc[k];
    for (int j = 0; j < nch; ++j) {
      const int c = c0 + j, v = c - k - 1;
      if (c < seg_cap) { seg_start[c] = s0 + (j << 7); seg_virt[c] = j == 0 ? -1 : v; }
      if (j > 0 && v < virt_cap) { vreal[v] = (int)tgt[s0]; vcnt[v] = j == 1 ? nch - 1 : 0; }
    }
  }
  if ((int)blockIdx.x == nblk - 1 && threadIdx.x == 0) {
    int tot = bad ? 0 : sbase + blk_sum[blockIdx.x];
    int nv = bad ? 0 : tot - n0;
    // more chunks than the capacity: impossible while E // 128 <= virt_cap (the caller's E <= E_cap)
    if (tot > seg_cap || nv > virt_cap) { counts[3] = 3; tot = 0; nv = 0; }
    seg_start[tot] = E; counts[1] = tot; counts[5] = nv;
  }
}

// After K2: K2 wrote the partial sum of every continuation chunk to its virtual row (virt_base + v); add them to the
// target's row in chunk order. Block b walks the virtual rows b, b + nblocks, ...; without over-full targets
// (counts[5] = 0, the normal case) every block returns at once.
__global__ void virt_reduce(float* __restrict__ out, const int* __restrict__ vreal, const int* __restrict__ vcnt,
                            const int* __restrict__ counts, long virt_base, int virt_cap, int row) {
  if (counts[2] | counts[3]) return;      // invalid packing (reported by the caller's capacity check)
  const int nv = min(counts[5], virt_cap);
  for (int v = blockIdx.x; v < nv; v += gridDim.x) {
    const int m = vcnt[v];
    if (m <= 0) continue;
    float* dst = out + (long)vreal[v] * row;
    const float* src = out + (virt_base + v) * row;
    for (int i = threadIdx.x; i < row; i += blockDim.x) {
      float a = dst[i];
      for (int j = 0; j < m; ++j) a += src[(long)j * row + i];
      dst[i] = a;
    }
  }
}

// packed slot p -> perm / slot; slot 0 of each tile also writes tile_nodes
__global__ void fill(const int* __restrict__ seg_start, const int* __restrict__ tile_seg, const int64_t* __restrict__ tgt,
                     const int* __restrict__ counts, int64_t* __restrict__ perm, int* __restrict__ slot,
                     int* __restrict__ tile_nodes, int tile_cap, int max_slots, const int* __restrict__ seg_virt,
                     int virt_base) {
  long p = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= (long)tile_cap * 128) return;
  const int t = (int)(p >> 7);
  int off = (int)(p & 127);
  const int nt = min(counts[0], tile_cap);
  int64_t pr = -1; int sl = 0;
  if (t < nt) {
    for (int s = 0; s < max_slots; ++s) {
      const int sg = tile_seg[(long)t * max_slots + s];
      if (sg < 0) break;
      const int st = seg_start[sg], l = seg_start[sg + 1] - st;
      if (off < l) { pr = st + off; sl = s; break; }
      off -= l;
    }
  }
  perm[p] = pr; slot[p] = sl;
  if ((p & 127) < max_slots) {
    const int s = (int)(p & 127);
    int tn = -1;
    if (t < nt) {
      const int sg = tile_seg[(long)t * max_slots + s];
      if (sg >= 0) { const int v = seg_virt[sg]; tn = v < 0 ? (int)tgt[seg_start[sg]] : virt_base + v; }
    }
    tile_nodes[(long)t * max_slots + s] = tn;
  }
}

// Chunked greedy. The segment list is cut into chunks of `chunk` consecutive segments; one warp
// per chunk runs the same greedy (look-ahead window inside the chunk) into a scratch tile list at tile offset lo
// (a chunk of m segments makes <= m tiles); tiles_gather concatenates the chunks' tiles in chunk order.
// Result = a single greedy over the whole list except at chunk boundaries (the window does not cross them).
// Tile start = the next unassigned segment; up to max_slots - 1 more segments are added, each time the largest one
// that still fits among the next `window` segments (ties -> the earliest).
__global__ void __launch_bounds__(32) greedy_chunk(const int* __restrict__ seg_start, int* __restrict__ tmp_seg,
        int* __restrict__ chunk_nt, int* __restrict__ counts, int window, int max_slots, int seg_cap, int chunk) {
  extern __shared__ uint8_t lens[];
  const int n = counts[1];
  const int c = blockIdx.x, lane = threadIdx.x;
  const int lo = c * chunk;
  if (n > seg_cap || lo >= n) { if (lane == 0) { chunk_nt[c] = 0; if (c == 0 && n > seg_cap) counts[3] = 2; } return; }
  const int m = min(n, lo + chunk) - lo;
  for (int k = lane; k < m; k += 32) {
    int l = seg_start[lo + k + 1] - seg_start[lo + k];
    if (l > 128) { counts[3] = 1; l = 128; }
    lens[k] = (uint8_t)l;
  }
  __syncwarp();
  int head = 0, nt = 0;
  unsigned long long um = 0;
  while (true) {
    while (head < m && (um & 1ull)) { um >>= 1; ++head; }
    if (head >= m) break;
    um |= 1ull;
    int room = 128 - lens[head];
    int myseg[8];
    myseg[0] = head;
    int ns = 1;
    const int k = 1 + lane;
    const int ln = (lane < window && head + k < m) ? (int)lens[head + k] : 0;
    while (ns < max_slots) {
      const bool ok = ln > 0 && ln <= room && !((um >> k) & 1ull);
      const unsigned key = ok ? ((unsigned)ln << 8) | (unsigned)(31 - lane) : 0u;
      const unsigned best = __reduce_max_sync(0xffffffffu, key);
      if (best == 0u) break;
      const int bk = 1 + (31 - (int)(best & 0xffu));
      um |= 1ull << bk;
      room -= (int)(best >> 8);
      myseg[ns++] = head + bk;
    }
    if (lane < max_slots) tmp_seg[(long)(lo + nt) * max_slots + lane] = lane < ns ? lo + myseg[lane] : -1;
    ++nt;
  }
  if (lane == 0) chunk_nt[c] = nt;
}

__global__ void tiles_gather(const int* __restrict__ tmp_seg, const int* __restrict__ chunk_nt, int* __restrict__ tile_seg,
                             int* __restrict__ counts, int tile_cap, int max_slots, int chunk, int nchunks) {
  const int c = blockIdx.x;
  int off = 0;
  for (int j = 0; j < c; ++j) off += chunk_nt[j];
  const int nt = chunk_nt[c];
  const long lo = (long)c * chunk;
  for (int i = threadIdx.x; i < nt * max_slots; i += blockDim.x) {
    const int t = off + i / max_slots;
    if (t < tile_cap) tile_seg[(long)t * max_slots + i % max_slots] = tmp_seg[lo * max_slots + i];
  }
  if (c == nchunks - 1 && threadIdx.x == 0) {
    const int tot = off + nt;
    counts[0] = counts[3] >= 2 ? 0 : tot;
    counts[2] = tot > tile_cap ? 1 : 0;
  }
}

extern "C" void pack_launch_chunked(const int64_t* tgt, const int64_t* csum, int* seg_start, int* tile_seg, int* counts,
                            int64_t* perm, int* slot, int* tile_nodes, int* tmp_seg, int* chunk_nt, int* seg0, int* loc,
                            int* blk_sum, int* seg_virt, int* vreal, int* vcnt, int E, int tile_cap, int window,
                            int max_slots, int seg0_cap, int virt_cap, int virt_base, int chunk, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  if (E > 0) seg_scatter<<<(E + 255) / 256, 256, 0, s>>>(tgt, csum, seg0, counts, E);
  const int seg_cap = seg0_cap + virt_cap;
  const int nblk = (seg0_cap + SPLIT_BLK - 1) / SPLIT_BLK;
  split_count<<<nblk, SPLIT_BLK, 0, s>>>(seg0, loc, blk_sum, counts, seg0_cap);
  split_scatter<<<nblk, SPLIT_BLK, 0, s>>>(seg0, loc, blk_sum, tgt, seg_start, seg_virt, vreal, vcnt, counts,
                                           seg0_cap, seg_cap, virt_cap, E, nblk);
  const int nchunks = (seg_cap + chunk - 1) / chunk;
  greedy_chunk<<<nchunks, 32, chunk, s>>>(seg_start, tmp_seg, chunk_nt, counts, window, max_slots, seg_cap, chunk);
  tiles_gather<<<nchunks, 256, 0, s>>>(tmp_seg, chunk_nt, tile_seg, counts, tile_cap, max_slots, chunk, nchunks);
  long np = (long)tile_cap * 128;
  fill<<<(unsigned)((np + 255) / 256), 256, 0, s>>>(seg_start, tile_seg, tgt, counts, perm, slot, tile_nodes,
                                                      tile_cap, max_slots, seg_virt, virt_base);
}

extern "C" void virt_reduce_launch(float* out, const int* vreal, const int* vcnt, const int* counts, long virt_base,
                                   int virt_cap, int row, int nblocks, void* stream) {
  virt_reduce<<<nblocks, 128, 0, (cudaStream_t)stream>>>(out, vreal, vcnt, counts, virt_base, virt_cap, row);
}
""".replace("%(SPLIT_BLK)d", str(SPLIT_BLK))

_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        lib = nvcc_build(_SRC, "uma_gpu_pack")
        lib.pack_launch_chunked.restype = None
        lib.virt_reduce_launch.restype = None
        _LIB = lib
    return _LIB


def pack_node_tiles_gpu(tgt, tile_cap, window=32, max_slots=7, seg_cap=None, virt_cap=None, with_virt=False,
                        virt_out=None):
    """-> perm [tile_cap*128] int64 (-1 = padding), slot [tile_cap*128] int32, tile_nodes [tile_cap, max_slots]
    int32, counts [NCOUNTS] int32 (device, see the module docstring). No host sync.

    seg_cap: capacity in target segments (>= the number of distinct targets; default E). Targets with more than 128
    edges are split into chunks; continuation chunk v has tile_nodes = seg_cap + v (a virtual row, >= every real row
    when seg_cap >= the number of node rows). virt_cap: capacity in virtual rows (default and always sufficient:
    E // 128). with_virt: also return virt [2, max(virt_cap, 1)] int32 = (vreal, vcnt) for `virt_reduce`; virt_out:
    write it into this tensor (a buffer with a fixed address, GPUTopology)."""
    assert 0 <= window <= 32 and max_slots <= 8
    dev = tgt.device
    tgt = tgt.to(torch.int64).contiguous()
    E = tgt.numel()
    # target segments <= distinct targets (<= N for a target-grouped list); more -> counts[3] = 2 (error flag)
    seg0_cap = max(E if seg_cap is None else seg_cap, 1)
    virt_cap = E // MAX_EDGES if virt_cap is None else virt_cap
    seg_cap = seg0_cap + virt_cap                 # segments the tiles are built from = chunks
    st = torch.ones(E, dtype=torch.int64, device=dev)
    if E > 1:
        st[1:] = tgt[1:] != tgt[:-1]
    csum = torch.cumsum(st, 0)

    def ints(*shape):
        return torch.empty(*shape, dtype=torch.int32, device=dev)
    # scratch of the chunk split in one allocation: seg0 [E + 1] | loc [nblk * SPLIT_BLK] | blk_sum [nblk] | seg_virt
    nblk = -(-seg0_cap // SPLIT_BLK)
    sizes = (E + 1, nblk * SPLIT_BLK, nblk, seg_cap)
    scratch = ints(sum(sizes))     # referenced until the launch: a later allocation must not reuse its block
    seg0, loc, blk_sum, seg_virt = (ctypes.c_void_p(scratch.data_ptr() + 4 * sum(sizes[:i])) for i in range(4))
    seg_start = ints(seg_cap + 1)
    virt = ints(2, max(virt_cap, 1)) if virt_out is None else virt_out
    assert virt.shape == (2, max(virt_cap, 1)) and virt.dtype == torch.int32 and virt.is_contiguous()
    tile_seg = ints(tile_cap, max_slots)
    counts = torch.zeros(NCOUNTS, dtype=torch.int32, device=dev)
    perm = torch.empty(tile_cap * MAX_EDGES, dtype=torch.int64, device=dev)
    slot = ints(tile_cap * MAX_EDGES)
    tnodes = ints(tile_cap, max_slots)
    nch = -(-seg_cap // PACK_CHUNK)
    tmp = ints(nch * PACK_CHUNK, max_slots)
    cnt = ints(nch)
    ts = [tgt, csum, seg_start, tile_seg, counts, perm, slot, tnodes, tmp, cnt]
    _lib().pack_launch_chunked(*[ctypes.c_void_p(t.data_ptr()) for t in ts], seg0, loc, blk_sum, seg_virt,
                               ctypes.c_void_p(virt.data_ptr()), ctypes.c_void_p(virt.data_ptr() + 4 * virt.shape[1]),
                               ctypes.c_int(E), ctypes.c_int(tile_cap),
                               ctypes.c_int(window), ctypes.c_int(max_slots), ctypes.c_int(seg0_cap),
                               ctypes.c_int(virt_cap), ctypes.c_int(seg0_cap), ctypes.c_int(PACK_CHUNK),
                               ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    del scratch
    if with_virt:
        return perm, slot, tnodes, counts, virt
    return perm, slot, tnodes, counts


def virt_reduce(node_out, virt, counts, virt_base):
    """node_out [virt_base + virt_cap, ...] fp32: rows [0, virt_base) = node rows, the rest = the virtual rows of the
    continuation chunks of targets with more than 128 edges (written by K2); virt [2, >= virt_cap] int32 = the
    packer's (vreal, vcnt). Adds every virtual row in use to its target's row, in chunk order (in place, on torch's
    current stream: CUDA-graph capturable, no host sync; shapes and launch do not depend on the data)."""
    virt_cap = node_out.shape[0] - virt_base
    assert node_out.is_contiguous() and node_out.dtype == torch.float32 and 0 < virt_cap <= virt.shape[1]
    row = node_out[0].numel()
    _lib().virt_reduce_launch(ctypes.c_void_p(node_out.data_ptr()), ctypes.c_void_p(virt.data_ptr()),
                              ctypes.c_void_p(virt.data_ptr() + 4 * virt.shape[1]),
                              ctypes.c_void_p(counts.data_ptr()),
                              ctypes.c_long(virt_base), ctypes.c_int(virt_cap), ctypes.c_int(row),
                              ctypes.c_int(min(virt_cap, VR_BLOCKS)),
                              ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    return node_out


def where():
    """'rank r/W (cuda:i)' of this process, for error messages (r = 0, W = 1 without torch.distributed)"""
    import torch.distributed as dist
    r, w = (dist.get_rank(), dist.get_world_size()) if dist.is_available() and dist.is_initialized() else (0, 1)
    return f"rank {r}/{w} (cuda:{torch.cuda.current_device()})"


def check_counts(c, tile_cap, node_cap):
    """raise for the flags of a host copy `c` of the packer's counts (module docstring); the message names the rank,
    the largest target degree and the limit that was hit"""
    c = [int(v) for v in c]
    deg = f"largest target degree {c[4]} ({c[6]} target(s) above the tile size {MAX_EDGES})"
    if c[3] == 2:
        raise ValueError(f"fused edge op, {where()}: {c[7]} target segments but the node capacity is {node_cap}: the "
                         f"edges are not grouped by target (or the node capacity is too small); {deg}")
    if c[3]:
        raise RuntimeError(f"fused edge op, {where()}: internal packing error {c[3]} ({c[1]} segments, {c[5]} "
                           f"virtual rows); {deg}")
    if c[2]:
        raise OverflowError(f"fused edge op, {where()}: tile capacity {tile_cap} exceeded ({c[0]} tiles of "
                            f"{MAX_EDGES} edges needed for {c[1]} segments): results of this neighbour list are "
                            f"invalid; raise DYNAMIS_UMA_CAP_HEADROOM. {deg}")
    return c


def build_csr_nosync(src, tgt, valid, num_nodes):
    """per-node CSR of the packed edges (stable sort by node: S3's fixed per-node reduction order) without host syncs:
    eidx has the capacity length (padding entries sorted to the end, beyond ptr[num_nodes])."""
    out = []
    for nodes in (src, tgt):
        key = torch.where(valid, nodes.long(), num_nodes)
        order = torch.argsort(key, stable=True)
        cnt = torch.zeros(num_nodes + 1, dtype=torch.int64, device=src.device)
        cnt.index_add_(0, key, torch.ones_like(key))
        ptr = torch.zeros(num_nodes + 1, dtype=torch.int64, device=src.device)
        ptr[1:] = torch.cumsum(cnt[:num_nodes], 0)
        out += [ptr.to(torch.int32).contiguous(), order.to(torch.int32).contiguous()]
    return out


class GPUTopology:
    """Packed topology at fixed capacity (tiles, nodes, virtual rows), rebuilt IN PLACE on the GPU without host sync,
    so every buffer keeps its address (CUDA graphs captured on it stay valid across neighbour-list rebuilds).
    Keys: pc, padm, padz, slot, tile_nodes, perm, src, tgt, csr, orig, virt ([2, virt_cap]: vreal, vcnt; written
    in place by the packer), plus counts (device, NCOUNTS ints: tiles, segments, overflow, error, largest degree,
    virtual rows, ...).
    virt_cap: rows [node_cap, node_cap + virt_cap) of K2's output are the virtual rows of the continuation chunks of
    targets with more than 128 edges (module docstring); edge capacity // 128 covers every list that fits."""

    def __init__(self, tile_cap, node_cap, device, window=32, virt_cap=0):
        self.tile_cap, self.node_cap, self.window, self.virt_cap = tile_cap, node_cap, window, virt_cap
        self.device = torch.device(device)
        self.virt = torch.empty(2, max(virt_cap, 1), dtype=torch.int32, device=self.device)
        self.d = None

    def update(self, edge_index):
        perm, slot, tn, counts = pack_node_tiles_gpu(
            edge_index[1], self.tile_cap, window=self.window, seg_cap=self.node_cap, virt_cap=self.virt_cap,
            virt_out=self.virt)
        padm = perm >= 0
        pc = perm.clamp_min(0)
        src = torch.index_select(edge_index[0], 0, pc).masked_fill_(~padm, 0).to(torch.int32)
        tgt = torch.index_select(edge_index[1], 0, pc).masked_fill_(~padm, 0).to(torch.int32)
        csr = build_csr_nosync(src, tgt, padm, self.node_cap)
        new = dict(perm=perm, slot=slot, tile_nodes=tn, counts=counts, padm=padm, padz=~padm, pc=pc,
                   src=src, tgt=tgt, csr=csr, orig=perm.to(torch.int32))
        if self.d is None:
            self.d = dict(new, virt=self.virt)
        else:   # copy into the existing buffers (stable addresses)
            for k, v in new.items():
                if k == "csr":
                    for a, b in zip(self.d["csr"], v):
                        a.copy_(b)
                else:
                    self.d[k].copy_(v)
        return self.d

    def check(self):
        """one host sync: raises if the capacity was exceeded (call once per rebuild, or lazily)"""
        return check_counts(self.d["counts"].tolist(), self.tile_cap, self.node_cap)
