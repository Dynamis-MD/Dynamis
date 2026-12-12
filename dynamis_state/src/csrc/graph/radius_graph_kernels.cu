// radius_graph_kernels.cu — CUDA cell-list radius graph with selective PBC tiling
//
// Stage A: Selective PBC replication (only boundary atoms near cell faces)
// Stage B: Cell-list construction + two-pass neighbor search
//          (B3.5: per-target max_num_neighbors threshold, only when max_num_neighbors > 0)

#include "dynamis_state/radius_graph.hpp"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

static constexpr int BLOCK_SIZE = 256;

// Squared target–source distance. Every kernel that tests a pair (B3 count, B3.5 select,
// B4 write) goes through this one function with explicit round-to-nearest ops, so the
// compiler cannot contract them differently per kernel: a pair kept by the B3.5 threshold
// is counted and written identically by B3/B4 (the edge buffer is sized from those counts).
__device__ __forceinline__ float pair_dist_sq(float tx, float ty, float tz,
                                              float sx, float sy, float sz)
{
    float dx = tx - sx;
    float dy = ty - sy;
    float dz = tz - sz;
    return __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx)));
}

// Cartesian shift cell^T @ n of the PBC image n (cell is row-major). Explicit round-to-nearest
// ops: pbc_shift(-n) == -pbc_shift(n) exactly.
__device__ __forceinline__ void pbc_shift(const float* cell, float nx, float ny, float nz,
                                          float& sx, float& sy, float& sz)
{
    sx = __fadd_rn(__fadd_rn(__fmul_rn(nx, cell[0]), __fmul_rn(ny, cell[3])),
                   __fmul_rn(nz, cell[6]));
    sy = __fadd_rn(__fadd_rn(__fmul_rn(nx, cell[1]), __fmul_rn(ny, cell[4])),
                   __fmul_rn(nz, cell[7]));
    sz = __fadd_rn(__fadd_rn(__fmul_rn(nx, cell[2]), __fmul_rn(ny, cell[5])),
                   __fmul_rn(nz, cell[8]));
}

// |(t - p) - shift(n)|^2 for target t and image n of source atom p. Swapping the roles
// (target p, source t, image -n) negates every intermediate exactly, so both directions of a
// pair get bitwise the same value (pair_dist_sq on the stored image fl(p + shift) does not).
__device__ __forceinline__ float pair_dist_sq_sym(float tx, float ty, float tz,
                                                  float px, float py, float pz,
                                                  float sx, float sy, float sz)
{
    float dx = __fsub_rn(__fsub_rn(tx, px), sx);
    float dy = __fsub_rn(__fsub_rn(ty, py), sy);
    float dz = __fsub_rn(__fsub_rn(tz, pz), sz);
    return __fmaf_rn(dz, dz, __fmaf_rn(dy, dy, __fmul_rn(dx, dx)));
}

// Cutoff test data. pair_dist_sq differs from pair_dist_sq_sym by less than the band
// [band_lo_sq, band_hi_sq] around radius_sq: outside the band it decides alone, inside the
// symmetric value does.
struct CutoffTest {
    float radius_sq;
    float band_lo_sq, band_hi_sq;
    const float*   pos;                // [N, 3] wrapped positions, atom-id order
    const int64_t* source_orig_idx;    // [M]
    const float*   source_cell_shift;  // [M, 3]
    const float*   cell;               // [3, 3] row-major
};

// Pair predicate shared by all kernels (d2 = pair_dist_sq of target and source image s):
// within the cutoff, not the atom itself, and within the per-target max_num_neighbors
// threshold (tau = +inf when no truncation applies). The cutoff decision is bitwise the same
// for (i, j, n) and (j, i, -n); build_halo_maps relies on that.
__device__ __forceinline__ bool is_neighbor(const CutoffTest& cut, float tx, float ty, float tz,
                                            int s, float d2, float tau)
{
    if (!(d2 <= cut.band_hi_sq && d2 > 1e-8f && d2 <= tau)) return false;
    if (d2 <= cut.band_lo_sq) return true;
    int64_t src = cut.source_orig_idx[s];
    float sx, sy, sz;
    pbc_shift(cut.cell, cut.source_cell_shift[s * 3 + 0], cut.source_cell_shift[s * 3 + 1],
              cut.source_cell_shift[s * 3 + 2], sx, sy, sz);
    return pair_dist_sq_sym(tx, ty, tz, cut.pos[src * 3 + 0], cut.pos[src * 3 + 1],
                            cut.pos[src * 3 + 2], sx, sy, sz) <= cut.radius_sq;
}

// ===== Stage 0: cell geometry and source bounds on device (no host round trip) =====

// Position of the PBC image (dx, dy, dz) of a wrapped atom: fl(pos + pbc_shift). Shared by
// the bounds pass (A1) and the image write (A2) so both see bitwise the same coordinates.
__device__ __forceinline__ void pbc_image_pos(const float* __restrict__ cell,
                                              float px, float py, float pz,
                                              int dx, int dy, int dz,
                                              float& ox, float& oy, float& oz)
{
    float shift_x, shift_y, shift_z;
    pbc_shift(cell, (float)dx, (float)dy, (float)dz, shift_x, shift_y, shift_z);
    ox = __fadd_rn(px, shift_x);
    oy = __fadd_rn(py, shift_y);
    oz = __fadd_rn(pz, shift_z);
}

// Order-preserving float <-> uint32 map, so min/max reduce with integer atomics exactly.
__device__ __forceinline__ unsigned int float_to_ordered(float f)
{
    unsigned int u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float ordered_to_float(unsigned int u)
{
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u);
}

// Layout of the int32 scratch shared by the geometry, A1 and finalize kernels. One D2H
// copy of words [0, 8) gives the host everything it needs to size Stage A and B.
//   [0, 2)  uint64 total image count            [2, 5)  float grid_min (after finalize)
//   [5, 8)  float grid_max (after finalize)      [8, 11) uint32 ordered min (A1 atomics)
//   [11,14) uint32 ordered max (A1 atomics)
static constexpr int SCRATCH_WORDS = 14;

// Added to the fractional cutoff that selects which atoms get an image (far above float32
// rounding), so the image exists for both atoms of every pair within the cutoff.
static constexpr float IMAGE_FRAC_PAD = 1e-4f;

// Cell geometry, one thread. Explicit round-to-nearest ops (no FMA contraction) keep the
// results independent of how the compiler contracts. Also initialises the A1 reduction scratch.
__global__ void cell_geometry_kernel(
    const float* __restrict__ cell,   // [3, 3] row-major
    const bool* __restrict__ pbc,     // [3]
    float radius,
    float* __restrict__ geom,         // [12]: cell_inv [9] row-major, cutoff_frac [3]
    int* __restrict__ rep,            // [3]
    unsigned int* __restrict__ scratch)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const float* a0 = cell;
    const float* a1 = cell + 3;
    const float* a2 = cell + 6;
    auto cross = [](const float* u, const float* v, float* w) {
        w[0] = __fsub_rn(__fmul_rn(u[1], v[2]), __fmul_rn(u[2], v[1]));
        w[1] = __fsub_rn(__fmul_rn(u[2], v[0]), __fmul_rn(u[0], v[2]));
        w[2] = __fsub_rn(__fmul_rn(u[0], v[1]), __fmul_rn(u[1], v[0]));
    };
    auto dot = [](const float* u, const float* v) {
        return __fadd_rn(__fadd_rn(__fmul_rn(u[0], v[0]), __fmul_rn(u[1], v[1])),
                         __fmul_rn(u[2], v[2]));
    };
    float c12[3], c20[3], c01[3];
    cross(a1, a2, c12);
    cross(a2, a0, c20);
    cross(a0, a1, c01);
    float vol = dot(a0, c12);
    float abs_vol = fabsf(vol);
    float d_face[3] = {
        __fdiv_rn(abs_vol, __fsqrt_rn(dot(c12, c12))),
        __fdiv_rn(abs_vol, __fsqrt_rn(dot(c20, c20))),
        __fdiv_rn(abs_vol, __fsqrt_rn(dot(c01, c01))),
    };
    for (int d = 0; d < 3; d++) {
        if (pbc[d]) {
            float f = __fdiv_rn(radius, d_face[d]);
            rep[d] = (int)ceilf(f);
            geom[9 + d] = __fadd_rn(f, IMAGE_FRAC_PAD);
        } else {
            rep[d] = 0;
            geom[9 + d] = 0.0f;
        }
    }
    // inv(A) = adj(A) / det(A), as cofactor products times 1/vol
    float inv_vol = __fdiv_rn(1.0f, vol);
    auto cof = [&](float p, float q, float r, float t) {
        return __fmul_rn(__fsub_rn(__fmul_rn(p, q), __fmul_rn(r, t)), inv_vol);
    };
    geom[0] = cof(a1[1], a2[2], a1[2], a2[1]);
    geom[1] = cof(a0[2], a2[1], a0[1], a2[2]);
    geom[2] = cof(a0[1], a1[2], a0[2], a1[1]);
    geom[3] = cof(a1[2], a2[0], a1[0], a2[2]);
    geom[4] = cof(a0[0], a2[2], a0[2], a2[0]);
    geom[5] = cof(a0[2], a1[0], a0[0], a1[2]);
    geom[6] = cof(a1[0], a2[1], a1[1], a2[0]);
    geom[7] = cof(a0[1], a2[0], a0[0], a2[1]);
    geom[8] = cof(a0[0], a1[1], a0[1], a1[0]);

    scratch[0] = 0u;
    scratch[1] = 0u;
    for (int d = 0; d < 3; d++) {
        scratch[8 + d] = 0xffffffffu;  // ordered +max -> min identity
        scratch[11 + d] = 0u;          // ordered -max -> max identity
    }
}

// Grid bounds from the A1 reduction, padded by 0.01 so every image falls inside the grid.
__global__ void finalize_bounds_kernel(unsigned int* __restrict__ scratch)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float* f = reinterpret_cast<float*>(scratch);
    for (int d = 0; d < 3; d++) {
        f[2 + d] = __fsub_rn(ordered_to_float(scratch[8 + d]), 0.01f);
        f[5 + d] = __fadd_rn(ordered_to_float(scratch[11 + d]), 0.01f);
    }
}

// ===== Stage A: Selective PBC Tiling =====

// Kernel A1: Count how many PBC images each atom needs
__global__ void count_pbc_images_kernel(
    const float* __restrict__ pos,      // [N, 3]
    const float* __restrict__ cell_inv,  // [3, 3] row-major
    const float* __restrict__ cutoff_frac, // [3] cutoff in fractional units
    const bool* __restrict__ pbc,        // [3]
    const int* __restrict__ rep,         // [3] replication counts per direction
    const float* __restrict__ cell,      // [3, 3] row-major
    int N,
    int* __restrict__ image_counts,      // [N] output
    unsigned int* __restrict__ scratch   // total count and ordered min/max of all images
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = idx < N;
    unsigned int lo[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu};
    unsigned int hi[3] = {0u, 0u, 0u};
    int count = 0;
    if (active) {

    float px = pos[idx * 3 + 0];
    float py = pos[idx * 3 + 1];
    float pz = pos[idx * 3 + 2];

    // Convert to fractional coordinates: s = pos @ cell_inv^T
    // cell_inv is [3,3] row-major: cell_inv[row][col] = cell_inv[row*3+col]
    float sx = px * cell_inv[0] + py * cell_inv[3] + pz * cell_inv[6];
    float sy = px * cell_inv[1] + py * cell_inv[4] + pz * cell_inv[7];
    float sz = px * cell_inv[2] + py * cell_inv[5] + pz * cell_inv[8];

    float s[3] = {sx, sy, sz};
    float cf[3] = {cutoff_frac[0], cutoff_frac[1], cutoff_frac[2]};
    bool pbc_d[3] = {pbc[0], pbc[1], pbc[2]};
    int rep_d[3] = {rep[0], rep[1], rep[2]};

    for (int dx = -rep_d[0]; dx <= rep_d[0]; dx++) {
        for (int dy = -rep_d[1]; dy <= rep_d[1]; dy++) {
            for (int dz = -rep_d[2]; dz <= rep_d[2]; dz++) {
                int dd[3] = {dx, dy, dz};
                bool needed = true;
                for (int d = 0; d < 3; d++) {
                    if (!pbc_d[d] && dd[d] != 0) { needed = false; break; }
                    if (dd[d] > 0) {
                        // Image shifts source UP → source must be near LOWER face
                        if (s[d] >= cf[d]) { needed = false; break; }
                    } else if (dd[d] < 0) {
                        // Image shifts source DOWN → source must be near UPPER face
                        if (s[d] <= 1.0f - cf[d]) { needed = false; break; }
                    }
                    // dd[d] == 0 → always true for this direction
                }
                if (needed) {
                    count++;
                    float o[3];
                    pbc_image_pos(cell, px, py, pz, dx, dy, dz, o[0], o[1], o[2]);
                    for (int d = 0; d < 3; d++) {
                        unsigned int u = float_to_ordered(o[d]);
                        lo[d] = min(lo[d], u);
                        hi[d] = max(hi[d], u);
                    }
                }
            }
        }
    }
    image_counts[idx] = count;
    }  // active

    // Warp-reduce, then one atomic per warp and value.
    unsigned long long total = (unsigned long long)count;
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, off);
        for (int d = 0; d < 3; d++) {
            lo[d] = min(lo[d], __shfl_xor_sync(0xffffffffu, lo[d], off));
            hi[d] = max(hi[d], __shfl_xor_sync(0xffffffffu, hi[d], off));
        }
    }
    if ((threadIdx.x & 31) == 0 && total > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(scratch), total);
        for (int d = 0; d < 3; d++) {
            atomicMin(scratch + 8 + d, lo[d]);
            atomicMax(scratch + 11 + d, hi[d]);
        }
    }
}

// Kernel A2: Write PBC image positions, original indices, and cell shifts
__global__ void write_pbc_images_kernel(
    const float* __restrict__ pos,           // [N, 3]
    const float* __restrict__ cell,          // [3, 3] row-major (cell vectors as rows)
    const float* __restrict__ cell_inv,      // [3, 3] row-major
    const float* __restrict__ cutoff_frac,   // [3]
    const bool* __restrict__ pbc,            // [3]
    const int* __restrict__ rep,             // [3]
    const int64_t* __restrict__ image_offsets, // [N] exclusive prefix sum
    int N,
    float* __restrict__ source_pos,          // [total_sources, 3]
    int64_t* __restrict__ source_orig_idx,   // [total_sources]
    float* __restrict__ source_cell_shift    // [total_sources, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float px = pos[idx * 3 + 0];
    float py = pos[idx * 3 + 1];
    float pz = pos[idx * 3 + 2];

    float sx = px * cell_inv[0] + py * cell_inv[3] + pz * cell_inv[6];
    float sy = px * cell_inv[1] + py * cell_inv[4] + pz * cell_inv[7];
    float sz = px * cell_inv[2] + py * cell_inv[5] + pz * cell_inv[8];

    float s[3] = {sx, sy, sz};
    float cf[3] = {cutoff_frac[0], cutoff_frac[1], cutoff_frac[2]};
    bool pbc_d[3] = {pbc[0], pbc[1], pbc[2]};
    int rep_d[3] = {rep[0], rep[1], rep[2]};

    int64_t offset = image_offsets[idx];
    int write_idx = 0;

    for (int dx = -rep_d[0]; dx <= rep_d[0]; dx++) {
        for (int dy = -rep_d[1]; dy <= rep_d[1]; dy++) {
            for (int dz = -rep_d[2]; dz <= rep_d[2]; dz++) {
                int dd[3] = {dx, dy, dz};
                bool needed = true;
                for (int d = 0; d < 3; d++) {
                    if (!pbc_d[d] && dd[d] != 0) { needed = false; break; }
                    if (dd[d] > 0) {
                        // Image shifts source UP → source must be near LOWER face
                        if (s[d] >= cf[d]) { needed = false; break; }
                    } else if (dd[d] < 0) {
                        // Image shifts source DOWN → source must be near UPPER face
                        if (s[d] <= 1.0f - cf[d]) { needed = false; break; }
                    }
                }
                if (needed) {
                    int64_t out = offset + write_idx;
                    // new_pos = pos + cell^T @ [dx, dy, dz]
                    // cell is row-major: cell[row][col] = cell[row*3+col]
                    // cell^T @ v = sum_row v[row] * cell[row, :]
                    pbc_image_pos(cell, px, py, pz, dx, dy, dz, source_pos[out * 3 + 0],
                                  source_pos[out * 3 + 1], source_pos[out * 3 + 2]);

                    source_orig_idx[out] = (int64_t)idx;

                    source_cell_shift[out * 3 + 0] = (float)dx;
                    source_cell_shift[out * 3 + 1] = (float)dy;
                    source_cell_shift[out * 3 + 2] = (float)dz;

                    write_idx++;
                }
            }
        }
    }
}

// ===== Stage B: Cell-List Neighbor Search =====

// Kernel B1: Assign each source atom to a grid cell
__global__ void assign_cells_kernel(
    const float* __restrict__ source_pos,  // [M, 3]
    float grid_res_inv,                     // 1.0 / grid_resolution
    float grid_min_x, float grid_min_y, float grid_min_z,
    int grid_nx, int grid_ny, int grid_nz,
    int M,
    int* __restrict__ cell_ids             // [M]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    float x = source_pos[idx * 3 + 0];
    float y = source_pos[idx * 3 + 1];
    float z = source_pos[idx * 3 + 2];

    int cx = (int)floorf((x - grid_min_x) * grid_res_inv);
    int cy = (int)floorf((y - grid_min_y) * grid_res_inv);
    int cz = (int)floorf((z - grid_min_z) * grid_res_inv);

    // Clamp to valid range
    cx = max(0, min(cx, grid_nx - 1));
    cy = max(0, min(cy, grid_ny - 1));
    cz = max(0, min(cz, grid_nz - 1));

    cell_ids[idx] = cx + cy * grid_nx + cz * grid_nx * grid_ny;
}

// Kernel B2: Build cell_start/cell_end ranges from sorted cell_ids
__global__ void build_cell_ranges_kernel(
    const int* __restrict__ sorted_cell_ids, // [M]
    int M,
    int num_cells,
    int* __restrict__ cell_start,            // [num_cells]
    int* __restrict__ cell_end               // [num_cells]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M) return;

    int cid = sorted_cell_ids[idx];

    // Start of a new segment
    if (idx == 0 || sorted_cell_ids[idx - 1] != cid) {
        cell_start[cid] = idx;
    }
    // End of a segment
    if (idx == M - 1 || sorted_cell_ids[idx + 1] != cid) {
        cell_end[cid] = idx + 1;
    }
}

// Kernel B3: Count neighbors for each target atom
__global__ void count_neighbors_kernel(
    const float* __restrict__ target_pos,   // [N, 3]
    const float* __restrict__ source_pos,   // [M, 3] (sorted by cell)
    const int* __restrict__ target_cell_x,  // [N]
    const int* __restrict__ target_cell_y,  // [N]
    const int* __restrict__ target_cell_z,  // [N]
    const int* __restrict__ cell_start,     // [num_cells]
    const int* __restrict__ cell_end,       // [num_cells]
    int grid_nx, int grid_ny, int grid_nz,
    int padding_size,
    CutoffTest cut,
    int N,
    const float* __restrict__ thresholds,   // [N] per-target tau, or nullptr (no truncation)
    int* __restrict__ neighbor_counts       // [N]
) {
    int tidx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tidx >= N) return;

    float tx = target_pos[tidx * 3 + 0];
    float ty = target_pos[tidx * 3 + 1];
    float tz = target_pos[tidx * 3 + 2];

    int tcx = target_cell_x[tidx];
    int tcy = target_cell_y[tidx];
    int tcz = target_cell_z[tidx];

    float tau = thresholds ? thresholds[tidx] : INFINITY;
    int count = 0;

    for (int dz = -padding_size; dz <= padding_size; dz++) {
        int nz = tcz + dz;
        if (nz < 0 || nz >= grid_nz) continue;
        for (int dy = -padding_size; dy <= padding_size; dy++) {
            int ny = tcy + dy;
            if (ny < 0 || ny >= grid_ny) continue;
            for (int dx = -padding_size; dx <= padding_size; dx++) {
                int nx_val = tcx + dx;
                if (nx_val < 0 || nx_val >= grid_nx) continue;

                int cell_id = nx_val + ny * grid_nx + nz * grid_nx * grid_ny;
                int start = cell_start[cell_id];
                int end = cell_end[cell_id];

                for (int s = start; s < end; s++) {
                    float dist_sq = pair_dist_sq(tx, ty, tz, source_pos[s * 3 + 0],
                                                 source_pos[s * 3 + 1], source_pos[s * 3 + 2]);
                    // Within radius (and tau), not self (same original atom at image (0,0,0))
                    if (is_neighbor(cut, tx, ty, tz, s, dist_sq, tau)) {
                        count++;
                    }
                }
            }
        }
    }
    neighbor_counts[tidx] = count;
}

// ===== Stage B4: warp-per-atom neighbor-write kernels =====
//
// One templated kernel write_neighbors_kernel<USE_SHM> (defined below the constants):
// warp-per-atom scan, with nosort (no shm) vs collect (shm + coalesced) write strategies
// chosen by the B4 dispatch in radius_graph_pbc_cuda_impl_ex. Neighbor counting (Stage B3)
// stays one-thread-per-atom (count_neighbors_kernel above) — see its dispatch comment.

// nosort path: 8 warps/block (256 threads), no shared memory → full occupancy.
static constexpr int WARPS_PER_BLOCK_WARP = 8;   // BLOCK_SIZE == 256 == 8*32

// collect path: 4 warps/block (128 threads) + per-warp shm scratch (dist + src).
// shm per block = WARPS_PER_BLOCK_COLLECT * MAX_NEIGHBORS_BUF_COLLECT * (4B + 4B)
//   = 4 * 256 * 8 = 8 KB → 12 blocks/SM → 48/64 warps = 75% occupancy (A100).
// Dispatch guard max_nbrs_pre < MAX_NEIGHBORS_BUF_COLLECT ensures the buffer never overflows.
static constexpr int MAX_NEIGHBORS_BUF_COLLECT = 256;
static constexpr int WARPS_PER_BLOCK_COLLECT   = 4;
static constexpr int BLOCK_SIZE_COLLECT        = 32 * WARPS_PER_BLOCK_COLLECT;  // 128


// Shared edge-write helper: emit one (src → tgt) edge, applying the PBC cell-shift
// correction for the target/source wrap offsets (frac_floor). Both write paths go
// through here so the edge layout lives in exactly one place.
__device__ __forceinline__ void emit_edge(
    int64_t out, int s, int64_t tgt_orig, float d2,
    float tfx, float tfy, float tfz,
    const int64_t* __restrict__ source_orig_idx,
    const float*   __restrict__ source_cell_shift,
    const float*   __restrict__ frac_floor,
    int64_t* __restrict__ edge_src,
    int64_t* __restrict__ edge_tgt,
    float*   __restrict__ edge_cell_shift_out,
    float*   __restrict__ edge_dist_sq)
{
    int64_t src_orig = source_orig_idx[s];
    float sfx = frac_floor[src_orig * 3 + 0];
    float sfy = frac_floor[src_orig * 3 + 1];
    float sfz = frac_floor[src_orig * 3 + 2];
    edge_src[out]     = src_orig;
    edge_tgt[out]     = tgt_orig;
    edge_dist_sq[out] = d2;
    edge_cell_shift_out[out * 3 + 0] = source_cell_shift[s * 3 + 0] + tfx - sfx;
    edge_cell_shift_out[out * 3 + 1] = source_cell_shift[s * 3 + 1] + tfy - sfy;
    edge_cell_shift_out[out * 3 + 2] = source_cell_shift[s * 3 + 2] + tfz - sfz;
}

// Kernel B4: warp-per-atom neighbor write. With a per-target threshold (B3.5 or caller
// supplied) only pairs with d2 <= tau are written; nullptr thresholds = no truncation.
//
// One warp (32 threads) handles one target atom, striding lanes through each of the
// (2*padding+1)^3 neighbor cells (s = cell_start + it*32 + lane), so active lanes load
// contiguous source atoms. The Phase-A scan (cell loop + distance test + ballot) is
// identical for both strategies; the USE_SHM template parameter selects how the found
// neighbors are emitted — the compiler specializes one kernel per value, no runtime cost:
//
//   USE_SHM == false (nosort) : write inline during the scan via ballot+popc scatter.
//     No shared memory → full occupancy. Best for dense systems (>=5 atoms/cell).
//   USE_SHM == true  (collect): stash (dist, src) into a per-warp shm buffer, then in
//     Phase C write stride-32 (all 32 lanes active → fully coalesced). 8KB shm → 75%
//     occupancy. Best for sparse systems (<5 atoms/cell, write-bound).
//
// The collect dispatch guarantees degree < MAX_NEIGHBORS_BUF_COLLECT (buffer never overflows).
template<bool USE_SHM>
__global__ void __launch_bounds__(USE_SHM ? BLOCK_SIZE_COLLECT : BLOCK_SIZE)
write_neighbors_kernel(
    const float*   __restrict__ target_pos,
    const float*   __restrict__ source_pos,
    const int*     __restrict__ target_cell_x,
    const int*     __restrict__ target_cell_y,
    const int*     __restrict__ target_cell_z,
    const int64_t* __restrict__ source_orig_idx,
    const float*   __restrict__ source_cell_shift,
    const int*     __restrict__ cell_start,
    const int*     __restrict__ cell_end,
    int grid_nx, int grid_ny, int grid_nz,
    int padding_size,
    CutoffTest cut,
    int N,
    const float*   __restrict__ thresholds,         // [N] per-target tau, or nullptr (no truncation)
    const int*     __restrict__ neighbor_counts,    // per-target edge count from B3/B3.5 (== produced)
    const int64_t* __restrict__ neighbor_offsets,
    const int64_t* __restrict__ target_sort_perm,   // sorted_idx → original atom id
    const float*   __restrict__ frac_floor,         // [N_orig, 3] PBC wrap correction
    int64_t* __restrict__ edge_src,
    int64_t* __restrict__ edge_tgt,
    float*   __restrict__ edge_cell_shift_out,      // [E, 3]
    float*   __restrict__ edge_dist_sq
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;

    // collect: per-warp shared-memory scratch. nosort launches with 0 dynamic shm and
    // never touches this (all accesses guarded by `if constexpr (USE_SHM)`).
    extern __shared__ float smem_c[];
    float* s_dist = nullptr;
    int*   s_src  = nullptr;
    if constexpr (USE_SHM) {
        int* smem_c_int = (int*)(smem_c + WARPS_PER_BLOCK_COLLECT * MAX_NEIGHBORS_BUF_COLLECT);
        int warp_local = threadIdx.x >> 5;
        s_dist = smem_c     + warp_local * MAX_NEIGHBORS_BUF_COLLECT;
        s_src  = smem_c_int + warp_local * MAX_NEIGHBORS_BUF_COLLECT;
    }

    int64_t tgt_orig = target_sort_perm[warp_id];
    float tx = target_pos[warp_id * 3 + 0];
    float ty = target_pos[warp_id * 3 + 1];
    float tz = target_pos[warp_id * 3 + 2];
    int   tcx = target_cell_x[warp_id];
    int   tcy = target_cell_y[warp_id];
    int   tcz = target_cell_z[warp_id];
    float tfx = frac_floor[tgt_orig * 3 + 0];
    float tfy = frac_floor[tgt_orig * 3 + 1];
    float tfz = frac_floor[tgt_orig * 3 + 2];

    float   tau      = thresholds ? thresholds[warp_id] : INFINITY;
    int64_t base     = neighbor_offsets[warp_id];
    int     out_count = neighbor_counts[warp_id];  // slots reserved for this target
    int     produced = 0;   // running count of neighbors found by this warp so far

    // Phase A: scan the (2*padding+1)^3 neighbor cells.
    for (int dz = -padding_size; dz <= padding_size; dz++) {
        int nz = tcz + dz;
        if (nz < 0 || nz >= grid_nz) continue;
        for (int dy = -padding_size; dy <= padding_size; dy++) {
            int ny = tcy + dy;
            if (ny < 0 || ny >= grid_ny) continue;
            for (int dx = -padding_size; dx <= padding_size; dx++) {
                int nx_val = tcx + dx;
                if (nx_val < 0 || nx_val >= grid_nx) continue;

                int cell_id = nx_val + ny * grid_nx + nz * grid_nx * grid_ny;
                int cs = cell_start[cell_id];
                int ce = cell_end[cell_id];
                int iters = (ce - cs + 31) >> 5;

                for (int it = 0; it < iters; it++) {
                    int s = cs + (it << 5) + lane;
                    float d2 = 0.0f;
                    bool is_nbr = false;
                    if (s < ce) {
                        d2 = pair_dist_sq(tx, ty, tz, source_pos[s * 3 + 0],
                                          source_pos[s * 3 + 1], source_pos[s * 3 + 2]);
                        is_nbr = is_neighbor(cut, tx, ty, tz, s, d2, tau);
                    }
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_nbr);
                    if (is_nbr) {
                        int local = __popc(mask & ((1u << lane) - 1));
                        if constexpr (USE_SHM) {
                            int store_pos = produced + local;
                            // dispatch guarantees produced + local < MAX_NEIGHBORS_BUF_COLLECT
                            if (store_pos < MAX_NEIGHBORS_BUF_COLLECT) {
                                s_dist[store_pos] = d2;
                                s_src[store_pos]  = s;
                            }
                        } else if (produced + local < out_count) {
                            // B3/B3.5 and this scan use the same predicate, so the guard never
                            // fires; it only keeps a disagreement from writing into the next
                            // target's slots.
                            emit_edge(base + produced + local, s, tgt_orig, d2,
                                      tfx, tfy, tfz, source_orig_idx, source_cell_shift,
                                      frac_floor, edge_src, edge_tgt,
                                      edge_cell_shift_out, edge_dist_sq);
                        }
                    }
                    produced += __popc(mask);
                }
            }
        }
    }

    if constexpr (USE_SHM) {
        // Order Phase-A shm stores (each slot written by whichever lane owned it) before
        // Phase C reads them across lanes (lane L reads slot L+32k, written by another
        // lane). Without this __syncwarp(), Volta+ independent thread scheduling lets a
        // lane read a stale slot left by the previous block's warp on this SM →
        // a byte-exact duplicate edge.
        __syncwarp();

        // Phase C: stride-32 write → all 32 lanes active per iteration → fully coalesced.
        // out_count == produced (B3/B3.5 and Phase A use the same predicate); the min only
        // keeps a disagreement from reading unwritten shm slots.
        int n_write = min(min(out_count, produced), MAX_NEIGHBORS_BUF_COLLECT);
        for (int i = lane; i < n_write; i += 32) {
            emit_edge(base + i, s_src[i], tgt_orig, s_dist[i],
                      tfx, tfy, tfz, source_orig_idx, source_cell_shift,
                      frac_floor, edge_src, edge_tgt,
                      edge_cell_shift_out, edge_dist_sq);
        }
    }
}

// ===== Stage B3.5: per-target max_num_neighbors threshold =====
//
// For every target whose full degree (from B3) exceeds k, find the threshold tau on the
// squared distance such that the kept neighbors are exactly {d2 <= tau}:
//
//   strict     (Orb, hard cap): tau = midpoint of the k-th and (k+1)-th smallest d2, so the
//              k nearest are kept. tau sits between two atoms rather than on the k-th one:
//              a rank that receives tau for a ghost compares its own d2 for that pair, which
//              is bit-identical today (per-atom wrap/image), but the margin keeps the k-th
//              edge stable if that ever changes. (No margin when the two are adjacent floats:
//              tau = k-th value.)
//              If the k-th and (k+1)-th are tied, tau = that value and all ties are kept.
//   non-strict (UMA / fairchem get_max_neighbors_mask): tau = (k+1)-th smallest d2 +
//              MAX_NEIGHBORS_DEGENERACY_TOL, keeping near-degenerate neighbors together.
//
// Targets with degree <= k get tau = +inf (keep all). The kernel overwrites
// neighbor_counts[t] with the kept count, which B4 relies on for its exact-size slots.
//
// The (k+1)-th smallest d2 is found per warp by one of two selectors:
//   WARP_TOPK (k <= 31): the warp keeps the k+1 smallest d2 seen so far in registers, sorted
//              ascending, one per lane (lane i = (i+1)-th smallest). A candidate below the
//              current (k+1)-th value is inserted with one shuffle; a single scan suffices.
//   radix     (any k): radix select on the float bits (non-negative floats order like their
//              uint32 bits), 8 bits per pass with a per-warp 256-bin shared histogram.
//              4 scans. Used for UMA's k=300, where truncation rarely triggers at all.
// Both finish with one more scan when the kept count is not already known (ties, or the
// non-strict tolerance window).

static constexpr float MAX_NEIGHBORS_DEGENERACY_TOL = 0.01f;  // Å², fairchem default
static constexpr int   WARP_TOPK_MAX_K            = 31;     // k+1 values in 32 lanes
static constexpr int   WARPS_PER_BLOCK_SELECT     = 4;
static constexpr int   BLOCK_SIZE_SELECT          = 32 * WARPS_PER_BLOCK_SELECT;
static constexpr int   RADIX_BINS                 = 256;

// Warp-cooperative scan over the target's neighbor cells. Calls f(is_nbr, d2) once per
// 32-candidate batch on every lane (so f may use warp collectives); is_nbr is false for
// padding lanes and for pairs outside the cutoff.
template <typename F>
__device__ __forceinline__ void warp_scan_candidates(
    const float* __restrict__ source_pos,
    const int* __restrict__ cell_start, const int* __restrict__ cell_end,
    int tcx, int tcy, int tcz, int grid_nx, int grid_ny, int grid_nz, int padding_size,
    float tx, float ty, float tz, const CutoffTest& cut, int lane, F&& f)
{
    for (int dz = -padding_size; dz <= padding_size; dz++) {
        int nz = tcz + dz;
        if (nz < 0 || nz >= grid_nz) continue;
        for (int dy = -padding_size; dy <= padding_size; dy++) {
            int ny = tcy + dy;
            if (ny < 0 || ny >= grid_ny) continue;
            for (int dx = -padding_size; dx <= padding_size; dx++) {
                int nx_val = tcx + dx;
                if (nx_val < 0 || nx_val >= grid_nx) continue;

                int cell_id = nx_val + ny * grid_nx + nz * grid_nx * grid_ny;
                int cs = cell_start[cell_id];
                int ce = cell_end[cell_id];
                int iters = (ce - cs + 31) >> 5;
                for (int it = 0; it < iters; it++) {
                    int s = cs + (it << 5) + lane;
                    float d2 = INFINITY;
                    bool is_nbr = false;
                    if (s < ce) {
                        d2 = pair_dist_sq(tx, ty, tz, source_pos[s * 3 + 0],
                                          source_pos[s * 3 + 1], source_pos[s * 3 + 2]);
                        is_nbr = is_neighbor(cut, tx, ty, tz, s, d2, INFINITY);
                    }
                    f(is_nbr, d2);
                }
            }
        }
    }
}

template <bool WARP_TOPK>
__global__ void __launch_bounds__(BLOCK_SIZE_SELECT)
select_threshold_kernel(
    const float* __restrict__ target_pos,
    const float* __restrict__ source_pos,
    const int*   __restrict__ target_cell_x,
    const int*   __restrict__ target_cell_y,
    const int*   __restrict__ target_cell_z,
    const int*   __restrict__ cell_start,
    const int*   __restrict__ cell_end,
    int grid_nx, int grid_ny, int grid_nz,
    int padding_size,
    CutoffTest cut,
    int N,
    int k,
    bool strict,
    int*   __restrict__ neighbor_counts,  // in: full degree (B3); out: kept count
    float* __restrict__ thresholds        // out: tau per target
) {
    // 64-bit before the shift: blockIdx.x * blockDim.x overflows int past ~67M targets.
    int warp_id = (int)(((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane    = threadIdx.x & 31;
    if (warp_id >= N) return;

    int deg = neighbor_counts[warp_id];
    if (deg <= k) {
        if (lane == 0) thresholds[warp_id] = INFINITY;
        return;
    }

    float tx = target_pos[warp_id * 3 + 0];
    float ty = target_pos[warp_id * 3 + 1];
    float tz = target_pos[warp_id * 3 + 2];
    int tcx = target_cell_x[warp_id];
    int tcy = target_cell_y[warp_id];
    int tcz = target_cell_z[warp_id];

    auto scan = [&](auto&& f) {
        warp_scan_candidates(source_pos, cell_start, cell_end, tcx, tcy, tcz,
                             grid_nx, grid_ny, grid_nz, padding_size,
                             tx, ty, tz, cut, lane, f);
    };

    float v;              // (k+1)-th smallest d2 (deg > k, so it exists)
    float a = 0.0f;       // k-th smallest d2 (WARP_TOPK only)
    if constexpr (WARP_TOPK) {
        float list = INFINITY;  // lane i: (i+1)-th smallest seen so far
        scan([&](bool is_nbr, float d2) {
            float cand = is_nbr ? d2 : INFINITY;
            float kth1 = __shfl_sync(0xFFFFFFFFu, list, k);
            uint32_t pending = __ballot_sync(0xFFFFFFFFu, cand < kth1);
            while (pending) {
                int src = __ffs(pending) - 1;
                pending &= pending - 1;
                float x = __shfl_sync(0xFFFFFFFFu, cand, src);
                // Insert x into the ascending list: lanes holding values > x shift up by one.
                float prev = __shfl_up_sync(0xFFFFFFFFu, list, 1);
                if (lane == 0) prev = -INFINITY;
                if (list > x) list = fmaxf(prev, x);
                kth1 = __shfl_sync(0xFFFFFFFFu, list, k);
                pending &= __ballot_sync(0xFFFFFFFFu, cand < kth1);
            }
        });
        v = __shfl_sync(0xFFFFFFFFu, list, k);
        a = __shfl_sync(0xFFFFFFFFu, list, k - 1);
        if (strict && a < v) {
            // k values strictly below v → exactly the k nearest are kept; no count scan.
            float tau = a + 0.5f * (v - a);
            if (tau >= v) tau = a;  // a, v adjacent floats
            if (lane == 0) {
                thresholds[warp_id] = tau;
                neighbor_counts[warp_id] = k;
            }
            return;
        }
    } else {
        __shared__ int s_hist[WARPS_PER_BLOCK_SELECT][RADIX_BINS];
        int* hist = s_hist[threadIdx.x >> 5];
        uint32_t prefix = 0;
        int rank = k + 1;  // 1-based rank of the wanted value among the remaining candidates
        for (int shift = 24; shift >= 0; shift -= 8) {
            for (int b = lane; b < RADIX_BINS; b += 32) hist[b] = 0;
            __syncwarp();
            uint32_t hi_mask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
            scan([&](bool is_nbr, float d2) {
                uint32_t bits = __float_as_uint(d2);
                if (is_nbr && ((bits ^ prefix) & hi_mask) == 0)
                    atomicAdd(&hist[(bits >> shift) & 0xFF], 1);
            });
            __syncwarp();
            // Each lane owns 8 consecutive bins; find the bin where the running count reaches rank.
            int lane_sum = 0;
            for (int b = 0; b < 8; b++) lane_sum += hist[lane * 8 + b];
            int incl = lane_sum;
            for (int off = 1; off < 32; off <<= 1) {
                int t = __shfl_up_sync(0xFFFFFFFFu, incl, off);
                if (lane >= off) incl += t;
            }
            int owner = __ffs(__ballot_sync(0xFFFFFFFFu, incl >= rank)) - 1;
            int bin = 0, below = 0;
            if (lane == owner) {
                int running = incl - lane_sum;
                for (int b = 0; b < 8; b++) {
                    int c = hist[lane * 8 + b];
                    if (running + c >= rank) { bin = lane * 8 + b; break; }
                    running += c;
                }
                below = running;
            }
            bin   = __shfl_sync(0xFFFFFFFFu, bin, owner);
            below = __shfl_sync(0xFFFFFFFFu, below, owner);
            prefix |= (uint32_t)bin << shift;
            rank -= below;
            __syncwarp();  // all lanes done reading hist before the next pass clears it
        }
        v = __uint_as_float(prefix);
    }

    // Final scan: count / bound the values around v.
    float tau_ns = v + MAX_NEIGHBORS_DEGENERACY_TOL;
    int n_less = 0, n_eq = 0, n_le_ns = 0;
    float max_below = -INFINITY;
    scan([&](bool is_nbr, float d2) {
        if (!is_nbr) return;
        if (d2 < v) { n_less++; max_below = fmaxf(max_below, d2); }
        if (d2 == v) n_eq++;
        if (d2 <= tau_ns) n_le_ns++;
    });
    for (int off = 16; off > 0; off >>= 1) {
        n_less    += __shfl_xor_sync(0xFFFFFFFFu, n_less, off);
        n_eq      += __shfl_xor_sync(0xFFFFFFFFu, n_eq, off);
        n_le_ns   += __shfl_xor_sync(0xFFFFFFFFu, n_le_ns, off);
        max_below  = fmaxf(max_below, __shfl_xor_sync(0xFFFFFFFFu, max_below, off));
    }

    float tau;
    int kept;
    if (!strict) {
        tau  = tau_ns;
        kept = n_le_ns;
    } else if (n_less == k) {
        // v is (k+1)-th and exactly k values lie below it: keep those k.
        a = max_below;
        tau = a + 0.5f * (v - a);
        if (tau >= v) tau = a;
        kept = k;
    } else {
        // k-th and (k+1)-th tied at v: keep every tie.
        tau  = v;
        kept = n_less + n_eq;
    }
    if (lane == 0) {
        thresholds[warp_id] = tau;
        neighbor_counts[warp_id] = kept;
    }
}

// ===== Per-stage profiling helper (enabled via RADIUS_PBC_PROFILE=1) =====
static bool s_profile = (std::getenv("RADIUS_PBC_PROFILE") != nullptr);
struct StageClock {
    cudaEvent_t start, stop;
    const char* name;
    bool active;
    StageClock(const char* n, cudaStream_t stream) : name(n), active(s_profile) {
        if (!active) return;
        cudaEventCreate(&start); cudaEventCreate(&stop);
        cudaEventRecord(start, stream);
    }
    float lap(cudaStream_t stream) {
        if (!active) return 0;
        cudaEventRecord(stop, stream);
        cudaEventSynchronize(stop);
        float ms = 0; cudaEventElapsedTime(&ms, start, stop);
        printf("  %-28s: %6.2f ms\n", name, ms);
        cudaEventRecord(start, stream);   // reset for next stage
        return ms;
    }
    ~StageClock() { if (active) { cudaEventDestroy(start); cudaEventDestroy(stop); } }
};

// ===== Dispatch Function =====

// Extended internal impl. If `target_indices` is provided (non-null), only atoms
// at those indices are used as targets (sources still come from full `pos` + PBC).
// Output edge endpoints use global atom indices regardless.
//
// Truncation (max_num_neighbors): with `thresholds` (caller-supplied tau per target, in
// target order) only pairs with d2 <= tau are kept; otherwise, if max_num_neighbors > 0,
// B3.5 computes tau from each target's full neighborhood. See select_threshold_kernel.
//
// Returns:
//   edge_index[2, E]            COO, global atom ids
//   cell_shifts[E, 3]           PBC image shifts per edge
//   num_neighbors_image[1]      int64, total edges
//   neighbor_counts[N_target]   int32, per-target kept degree (in target_indices order if
//                               provided, else atom-id order)
//   thresholds[N_target]        float32 tau per target (same order); undefined when nothing
//                               is truncated (max_num_neighbors == 0 and no thresholds given)
// CountsOnly / SelectOnly return empty placeholders for the three edge outputs.
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
radius_graph_pbc_cuda_impl_ex(
    at::Tensor pos,       // [N, 3] float32 CUDA
    at::Tensor cell,      // [3, 3] float32
    at::Tensor pbc,       // [3] bool
    float radius,
    int64_t max_num_neighbors,
    bool enforce_max_strictly,
    c10::optional<at::Tensor> target_indices,  // [N_target] int64, nullopt = all atoms
    c10::optional<at::Tensor> thresholds,      // [N_target] float32, nullopt = compute if k > 0
    RadiusGraphStage stage
) {
    at::cuda::CUDAGuard device_guard(pos.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const int N = pos.size(0);
    const int N_target = target_indices.has_value()
                             ? (int)target_indices->size(0)
                             : N;
    StageClock clk("total", stream.stream());

    // Handle empty input
    if (N == 0 || N_target == 0) {
        auto opts_long = at::TensorOptions().dtype(at::kLong).device(pos.device());
        auto opts_float = at::TensorOptions().dtype(at::kFloat).device(pos.device());
        auto opts_int = at::TensorOptions().dtype(at::kInt).device(pos.device());
        return std::make_tuple(
            at::empty({2, 0}, opts_long),
            at::empty({0, 3}, opts_float),
            at::zeros({1}, opts_long),
            at::zeros({N_target}, opts_int),
            thresholds.has_value() ? thresholds.value()
            : max_num_neighbors > 0 ? at::full({N_target}, INFINITY, opts_float)
                                    : at::Tensor()
        );
    }

    auto opts_float = at::TensorOptions().dtype(at::kFloat).device(pos.device());
    auto opts_int = at::TensorOptions().dtype(at::kInt).device(pos.device());
    auto opts_long = at::TensorOptions().dtype(at::kLong).device(pos.device());

    // ===== Cell geometry on device (no host round trip for the cell) =====
    auto geom = at::empty({12}, opts_float);         // cell_inv [9] | cutoff_frac [3]
    auto rep_gpu = at::empty({3}, opts_int);
    auto scratch = at::empty({SCRATCH_WORDS}, opts_int);
    auto scratch_u = reinterpret_cast<unsigned int*>(scratch.data_ptr<int>());
    auto pbc_gpu = pbc.to(pos.device()).to(at::kBool);
    cell_geometry_kernel<<<1, 1, 0, stream>>>(
        cell.data_ptr<float>(), pbc_gpu.data_ptr<bool>(), radius,
        geom.data_ptr<float>(), rep_gpu.data_ptr<int>(), scratch_u);
    auto cell_inv_gpu = geom.narrow(0, 0, 9);
    auto cutoff_frac_gpu = geom.narrow(0, 9, 3);

    // ===== Wrap positions to [0, L) =====
    // Positions may be centered around 0 (e.g. [-L/2, L/2]) or otherwise outside [0, L).
    // Compute fractional coords, floor, and wrap positions so the selective PBC
    // tiling logic (which assumes s ∈ [0, 1)) works correctly.
    // frac = pos @ cell_inv^T  (ATen matmul on GPU)
    auto cell_inv_mat = cell_inv_gpu.view({3, 3});
    auto frac_coords = at::mm(pos, cell_inv_mat);  // [N, 3]
    auto frac_floor = at::floor(frac_coords);        // [N, 3] — integer cell offsets
    // pos_wrapped = pos - frac_floor @ cell  (move all atoms into [0, L))
    auto pos_wrapped = (pos - at::mm(frac_floor, cell)).contiguous();  // [N, 3]

    // ===== Stage A: Selective PBC Tiling =====
    int grid_size_A = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // A1: Count images per atom, and reduce the total and the bounding box of all images
    // (the cell-list grid bounds) in the same pass, so one D2H copy sizes Stages A and B.
    auto image_counts = at::empty({N}, opts_int);
    count_pbc_images_kernel<<<grid_size_A, BLOCK_SIZE, 0, stream>>>(
        pos_wrapped.data_ptr<float>(),
        cell_inv_gpu.data_ptr<float>(),
        cutoff_frac_gpu.data_ptr<float>(),
        pbc_gpu.data_ptr<bool>(),
        rep_gpu.data_ptr<int>(),
        cell.data_ptr<float>(),
        N,
        image_counts.data_ptr<int>(),
        scratch_u
    );
    finalize_bounds_kernel<<<1, 1, 0, stream>>>(scratch_u);

    // Prefix sum → image_offsets
    auto image_counts_long = image_counts.to(at::kLong);
    auto image_offsets = at::cumsum(image_counts_long, 0) - image_counts_long;

    // The one host sync of Stages A-B: total image count + grid bounds.
    auto scratch_cpu = scratch.narrow(0, 0, 8).to(at::kCPU);
    const int32_t* sw = scratch_cpu.data_ptr<int32_t>();
    int64_t total_sources;
    std::memcpy(&total_sources, sw, sizeof(int64_t));
    float grid_min_h[3], grid_max_h[3];
    std::memcpy(grid_min_h, sw + 2, sizeof(grid_min_h));
    std::memcpy(grid_max_h, sw + 5, sizeof(grid_max_h));
    auto grid_min_t = scratch.narrow(0, 2, 3).view(at::kFloat);  // device copy, same values

    // Handle case where total_sources == 0 (shouldn't happen since (0,0,0) is always included)
    if (total_sources == 0) {
        return std::make_tuple(
            at::empty({2, 0}, opts_long),
            at::empty({0, 3}, opts_float),
            at::zeros({1}, opts_long),
            at::zeros({N_target}, opts_int),
            thresholds.has_value() ? thresholds.value()
            : max_num_neighbors > 0 ? at::full({N_target}, INFINITY, opts_float)
                                    : at::Tensor()
        );
    }

    // A2: Write images
    auto source_pos_t = at::empty({total_sources, 3}, opts_float);
    auto source_orig_idx = at::empty({total_sources}, opts_long);
    auto source_cell_shift = at::empty({total_sources, 3}, opts_float);

    write_pbc_images_kernel<<<grid_size_A, BLOCK_SIZE, 0, stream>>>(
        pos_wrapped.data_ptr<float>(),
        cell.data_ptr<float>(),
        cell_inv_gpu.data_ptr<float>(),
        cutoff_frac_gpu.data_ptr<float>(),
        pbc_gpu.data_ptr<bool>(),
        rep_gpu.data_ptr<int>(),
        image_offsets.data_ptr<int64_t>(),
        N,
        source_pos_t.data_ptr<float>(),
        source_orig_idx.data_ptr<int64_t>(),
        source_cell_shift.data_ptr<float>()
    );

    int M = (int)total_sources; // total source atoms
    if (s_profile) printf("  M (total source atoms)       : %d\n", M);
    clk.lap(stream.stream());  // A: wrap + PBC images

    // ===== Stage B: Cell-List Neighbor Search =====

    float grid_resolution = radius / 1.99f;
    float grid_res_inv = 1.0f / grid_resolution;

    float grid_min_x = grid_min_h[0], grid_min_y = grid_min_h[1], grid_min_z = grid_min_h[2];
    float grid_max_x = grid_max_h[0], grid_max_y = grid_max_h[1], grid_max_z = grid_max_h[2];

    int grid_nx = std::max(1, (int)std::ceil((grid_max_x - grid_min_x) * grid_res_inv));
    int grid_ny = std::max(1, (int)std::ceil((grid_max_y - grid_min_y) * grid_res_inv));
    int grid_nz = std::max(1, (int)std::ceil((grid_max_z - grid_min_z) * grid_res_inv));
    int num_cells = grid_nx * grid_ny * grid_nz;

    // B1: Assign source atoms to cells
    auto source_cell_ids = at::empty({M}, opts_int);
    int grid_size_B1 = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
    assign_cells_kernel<<<grid_size_B1, BLOCK_SIZE, 0, stream>>>(
        source_pos_t.data_ptr<float>(),
        grid_res_inv,
        grid_min_x, grid_min_y, grid_min_z,
        grid_nx, grid_ny, grid_nz,
        M,
        source_cell_ids.data_ptr<int>()
    );

    // Sort source atoms by cell_id
    auto sort_result = at::sort(source_cell_ids.to(at::kLong));
    auto sorted_cell_ids = std::get<0>(sort_result).to(at::kInt);
    auto sort_indices = std::get<1>(sort_result);

    // Gather source arrays by sort order
    auto sorted_source_pos = source_pos_t.index_select(0, sort_indices);
    auto sorted_source_orig_idx = source_orig_idx.index_select(0, sort_indices);
    auto sorted_source_cell_shift = source_cell_shift.index_select(0, sort_indices);

    // B2: Build cell ranges
    auto cell_start_t = at::full({num_cells}, 0, opts_int);
    auto cell_end_t = at::full({num_cells}, 0, opts_int);

    int grid_size_B2 = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;
    build_cell_ranges_kernel<<<grid_size_B2, BLOCK_SIZE, 0, stream>>>(
        sorted_cell_ids.data_ptr<int>(),
        M,
        num_cells,
        cell_start_t.data_ptr<int>(),
        cell_end_t.data_ptr<int>()
    );

    clk.lap(stream.stream());  // B1-B2: source cell list

    // Assign target atoms to cells (compute their grid coords).
    // If target_indices provided, restrict targets to that subset (sources stay full).
    at::Tensor target_pos_subset;
    if (target_indices.has_value()) {
        target_pos_subset = pos_wrapped.index_select(0, target_indices.value()).contiguous();
    } else {
        target_pos_subset = pos_wrapped;
    }

    // Compute target cell coords on GPU via ATen (using wrapped positions)
    auto target_grid_coords = at::floor((target_pos_subset - grid_min_t.unsqueeze(0)) * grid_res_inv).to(at::kInt);
    // Clamp
    auto grid_dims_t = at::tensor({grid_nx, grid_ny, grid_nz}, opts_int);
    target_grid_coords = at::clamp(target_grid_coords, at::tensor({0}, opts_int), grid_dims_t.unsqueeze(0) - 1);

    at::Tensor target_cell_x = target_grid_coords.select(1, 0).contiguous();
    at::Tensor target_cell_y = target_grid_coords.select(1, 1).contiguous();
    at::Tensor target_cell_z = target_grid_coords.select(1, 2).contiguous();

    // Sort target atoms by cell ID so adjacent warp lanes access spatially adjacent atoms.
    // Gives B3 and B4 the same cache-locality benefit that sorting source atoms gives B1-B2:
    // each warp's 32 threads access the same ~125 neighboring cells → cell_start/end arrays
    // stay in L1/L2 rather than being evicted between threads.
    // edge_tgt values written by B4 are in sorted-target-space; remapped to original
    // atom indices just before the cell-shift correction (after Stage C).
    auto tgt_flat_ids   = target_cell_x.to(at::kLong)
                          + target_cell_y.to(at::kLong) * grid_nx
                          + target_cell_z.to(at::kLong) * (int64_t)grid_nx * grid_ny;
    auto tgt_sort_res   = at::sort(tgt_flat_ids);
    auto sort_perm_in_subset = std::get<1>(tgt_sort_res);  // [N_target]: sorted_idx → subset_idx
    // target_sort_perm maps sorted_idx → GLOBAL atom id (used by kernels to look up frac_floor / write edge_tgt)
    at::Tensor target_sort_perm = target_indices.has_value()
        ? target_indices.value().index_select(0, sort_perm_in_subset)
        : sort_perm_in_subset;
    // Rebind pos_wrapped to the sorted target subset (subsequent code uses it as target array)
    auto pos_wrapped_all = pos_wrapped;  // all atoms, atom-id order (cutoff test)
    pos_wrapped   = target_pos_subset.index_select(0, sort_perm_in_subset).contiguous();
    target_cell_x = target_cell_x.index_select(0, sort_perm_in_subset);
    target_cell_y = target_cell_y.index_select(0, sort_perm_in_subset);
    target_cell_z = target_cell_z.index_select(0, sort_perm_in_subset);

    // B3: Count neighbors (one thread per target atom — more efficient than warp-per-atom
    // for sparse systems where most cells have < 1 atom on average, as warp-per-atom
    // would require 32× more GPU waves for the same compute).
    // With caller-supplied thresholds the count is already the kept count (d2 <= tau);
    // otherwise it is the full degree, which B3.5 then reduces when max_num_neighbors > 0.
    int padding_size = (int)std::floor(radius / grid_resolution) + 1;
    float radius_sq = radius * radius;

    // Cutoff band (see is_neighbor). With |coordinate| <= A (grid bounds), pair_dist_sq and
    // pair_dist_sq_sym differ by four roundings per component, < 2^-20 * A in distance; the
    // relative 1e-6 covers the rounding of the squares.
    double max_abs = 0.0;
    for (int d = 0; d < 3; d++) {
        max_abs = std::max({max_abs, std::fabs((double)grid_min_h[d]),
                            std::fabs((double)grid_max_h[d])});
    }
    double band = max_abs * 0x1p-20;
    double r_lo = ((double)radius - band) * (1.0 - 1e-6);
    double r_hi = ((double)radius + band) * (1.0 + 1e-6);
    CutoffTest cut;
    cut.radius_sq = radius_sq;
    cut.band_lo_sq = r_lo > 0.0 ? (float)(r_lo * r_lo) : -1.0f;
    cut.band_hi_sq = (float)(r_hi * r_hi);
    cut.pos = pos_wrapped_all.data_ptr<float>();
    cut.source_orig_idx = sorted_source_orig_idx.data_ptr<int64_t>();
    cut.source_cell_shift = sorted_source_cell_shift.data_ptr<float>();
    cut.cell = cell.data_ptr<float>();

    // Per-target tau in sorted-target order (undefined = no truncation).
    at::Tensor thresholds_sorted;
    if (thresholds.has_value()) {
        thresholds_sorted = thresholds.value().index_select(0, sort_perm_in_subset).contiguous();
    }

    auto neighbor_counts = at::empty({N_target}, opts_int);
    {
        int gs = (N_target + BLOCK_SIZE - 1) / BLOCK_SIZE;
        count_neighbors_kernel<<<gs, BLOCK_SIZE, 0, stream>>>(
            pos_wrapped.contiguous().data_ptr<float>(),
            sorted_source_pos.data_ptr<float>(),
            target_cell_x.data_ptr<int>(),
            target_cell_y.data_ptr<int>(),
            target_cell_z.data_ptr<int>(),
            cell_start_t.data_ptr<int>(),
            cell_end_t.data_ptr<int>(),
            grid_nx, grid_ny, grid_nz,
            padding_size, cut, N_target,
            thresholds_sorted.defined() ? thresholds_sorted.data_ptr<float>() : nullptr,
            neighbor_counts.data_ptr<int>()
        );
    }
    clk.lap(stream.stream());  // B3: count_neighbors (single-thread)

    // B3.5: per-target threshold for max_num_neighbors (warp per target; targets with
    // degree <= k exit at once). Overwrites neighbor_counts with the kept count.
    if (!thresholds.has_value() && max_num_neighbors > 0) {
        thresholds_sorted = at::empty({N_target}, opts_float);
        int k = (int)std::min<int64_t>(max_num_neighbors, INT32_MAX);
        int gs = (N_target + WARPS_PER_BLOCK_SELECT - 1) / WARPS_PER_BLOCK_SELECT;
        auto launch = [&](auto kernel) {
            kernel<<<gs, BLOCK_SIZE_SELECT, 0, stream>>>(
                pos_wrapped.contiguous().data_ptr<float>(),
                sorted_source_pos.data_ptr<float>(),
                target_cell_x.data_ptr<int>(),
                target_cell_y.data_ptr<int>(),
                target_cell_z.data_ptr<int>(),
                cell_start_t.data_ptr<int>(),
                cell_end_t.data_ptr<int>(),
                grid_nx, grid_ny, grid_nz,
                padding_size, cut, N_target,
                k, enforce_max_strictly,
                neighbor_counts.data_ptr<int>(),
                thresholds_sorted.data_ptr<float>()
            );
        };
        if (k <= WARP_TOPK_MAX_K) launch(select_threshold_kernel<true>);
        else                      launch(select_threshold_kernel<false>);
        clk.lap(stream.stream());  // B3.5: select_threshold
    }

    // Un-sort per-target outputs: kernels write in sorted-target order; the caller expects
    // value i to belong to target_indices[i] (or atom i in legacy mode).
    auto inverse_perm = sort_perm_in_subset.argsort();
    auto to_user_order = [&](const at::Tensor& t) {
        return t.defined() ? t.index_select(0, inverse_perm) : t;
    };

    // ===== Counts-only / select-only fast path =====
    // Skip prefix-sum / CPU sync / edge buffer / B4 write kernel entirely.
    // CountsOnly: Mode A refresh / partition weights need only the per-target degree.
    // SelectOnly: the first pass of a distributed build, whose tau is exchanged for ghosts.
    // (The cell-list stages above still sync for sizes; only the edge-count sync is skipped.)
    if (stage != RadiusGraphStage::Full) {
        return std::make_tuple(
            at::empty({2, 0}, opts_long),
            at::empty({0, 3}, opts_float),
            at::zeros({1}, opts_long),
            to_user_order(neighbor_counts),
            to_user_order(thresholds_sorted)
        );
    }

    // Prefix sum → neighbor_offsets
    auto neighbor_counts_long = neighbor_counts.to(at::kLong);
    auto neighbor_offsets = at::cumsum(neighbor_counts_long, 0) - neighbor_counts_long;

    // CPU sync: fetch total_edges and max_nbrs_pre (single sync, two values)
    auto totals_cpu = at::cat({
        neighbor_counts_long.sum().unsqueeze(0),
        neighbor_counts_long.max().unsqueeze(0)
    }).to(at::kCPU);
    int64_t total_edges  = totals_cpu[0].item<int64_t>();
    int64_t max_nbrs_pre = totals_cpu[1].item<int64_t>();
    if (s_profile) printf("  total_edges = %lld  max_nbrs = %lld\n",
                          (long long)total_edges, (long long)max_nbrs_pre);
    clk.lap(stream.stream());  // prefix-sum + CPU sync

    if (total_edges == 0) {
        // neighbor_counts is all zeros here, but keep the ordering convention consistent
        // with the non-empty path.
        return std::make_tuple(
            at::empty({2, 0}, opts_long),
            at::empty({0, 3}, opts_float),
            at::zeros({1}, opts_long),
            to_user_order(neighbor_counts),
            to_user_order(thresholds_sorted)
        );
    }

    // Allocate exact-size output arrays (no padding, no pre-fill needed)
    auto edge_src            = at::empty({total_edges}, opts_long);
    auto edge_tgt            = at::empty({total_edges}, opts_long);
    auto edge_cell_shift_out = at::empty({total_edges, 3}, opts_float);
    auto edge_dist_sq        = at::empty({total_edges}, opts_float);
    clk.lap(stream.stream());  // alloc

    // B4: Write neighbors — one templated kernel write_neighbors_kernel<USE_SHM>,
    // dispatched by system density. Both instantiations share the same Phase-A scan;
    // they differ only in how found neighbors are emitted (see the kernel comment).
    //
    //   collect (USE_SHM=true): scan→shm, then Phase C stride-32 coalesced writes.
    //     8KB shm → 75% occupancy. Wins for sparse/solvated systems (<5 atoms/cell).
    //     Example: 2rik density (2.87/cell), 9GMO solvated (2.5/cell).
    //
    //   nosort (USE_SHM=false): ballot+popc direct write, 0 shm → full occupancy.
    //     Wins for dense systems (>=5 atoms/cell, compute-bound). Example: 9GMO density (~22/cell).
    //
    // Crossover ~5 atoms/cell (calibrated on A100-SXM4-40GB). collect additionally
    // requires max_nbrs_pre < MAX_NEIGHBORS_BUF_COLLECT so its shm buffer can't overflow.
    float avg_atoms_per_cell = (num_cells > 0) ? (float)M / (float)num_cells : 0.0f;

    bool use_collect = (max_nbrs_pre < (int64_t)MAX_NEIGHBORS_BUF_COLLECT)
                    && (avg_atoms_per_cell < 5.0f);

    if (s_profile) printf("  avg_atoms_per_cell=%.2f avg_deg=%lld use_collect=%d\n",
                           avg_atoms_per_cell,
                           (long long)(N_target > 0 ? total_edges / N_target : 0),
                           (int)use_collect);

    if (use_collect) {
        int gs = (N_target + WARPS_PER_BLOCK_COLLECT - 1) / WARPS_PER_BLOCK_COLLECT;
        int smem_bytes = WARPS_PER_BLOCK_COLLECT * MAX_NEIGHBORS_BUF_COLLECT
                         * (int)(sizeof(float) + sizeof(int));
        write_neighbors_kernel<true><<<gs, BLOCK_SIZE_COLLECT, smem_bytes, stream>>>(
            pos_wrapped.contiguous().data_ptr<float>(),
            sorted_source_pos.data_ptr<float>(),
            target_cell_x.data_ptr<int>(),
            target_cell_y.data_ptr<int>(),
            target_cell_z.data_ptr<int>(),
            sorted_source_orig_idx.data_ptr<int64_t>(),
            sorted_source_cell_shift.data_ptr<float>(),
            cell_start_t.data_ptr<int>(),
            cell_end_t.data_ptr<int>(),
            grid_nx, grid_ny, grid_nz,
            padding_size, cut, N_target,
            thresholds_sorted.defined() ? thresholds_sorted.data_ptr<float>() : nullptr,
            neighbor_counts.data_ptr<int>(),
            neighbor_offsets.data_ptr<int64_t>(),
            target_sort_perm.data_ptr<int64_t>(),
            frac_floor.data_ptr<float>(),
            edge_src.data_ptr<int64_t>(),
            edge_tgt.data_ptr<int64_t>(),
            edge_cell_shift_out.data_ptr<float>(),
            edge_dist_sq.data_ptr<float>()
        );
    } else {
        int gs = (N_target + WARPS_PER_BLOCK_WARP - 1) / WARPS_PER_BLOCK_WARP;
        write_neighbors_kernel<false><<<gs, BLOCK_SIZE, 0, stream>>>(
            pos_wrapped.contiguous().data_ptr<float>(),
            sorted_source_pos.data_ptr<float>(),
            target_cell_x.data_ptr<int>(),
            target_cell_y.data_ptr<int>(),
            target_cell_z.data_ptr<int>(),
            sorted_source_orig_idx.data_ptr<int64_t>(),
            sorted_source_cell_shift.data_ptr<float>(),
            cell_start_t.data_ptr<int>(),
            cell_end_t.data_ptr<int>(),
            grid_nx, grid_ny, grid_nz,
            padding_size, cut, N_target,
            thresholds_sorted.defined() ? thresholds_sorted.data_ptr<float>() : nullptr,
            neighbor_counts.data_ptr<int>(),
            neighbor_offsets.data_ptr<int64_t>(),
            target_sort_perm.data_ptr<int64_t>(),
            frac_floor.data_ptr<float>(),
            edge_src.data_ptr<int64_t>(),
            edge_tgt.data_ptr<int64_t>(),
            edge_cell_shift_out.data_ptr<float>(),
            edge_dist_sq.data_ptr<float>()
        );
    }
    clk.lap(stream.stream());  // B4-kernel (includes target remap + frac_floor correction)

    // Stage C: target remap and frac_floor correction are done inline in B4 kernels.

    auto edge_index = at::stack({edge_src, edge_tgt}, 0);
    auto num_neighbors_image = at::tensor({total_edges}, opts_long);

    return std::make_tuple(edge_index, edge_cell_shift_out, num_neighbors_image,
                           to_user_order(neighbor_counts), to_user_order(thresholds_sorted));
}

// Legacy 3-tuple wrapper: forwards to _ex without target_indices, discards neighbor_counts.
std::tuple<at::Tensor, at::Tensor, at::Tensor>
radius_graph_pbc_cuda_impl(
    at::Tensor pos,
    at::Tensor cell,
    at::Tensor pbc,
    float radius,
    int64_t max_num_neighbors,
    bool enforce_max_strictly
) {
    auto result = radius_graph_pbc_cuda_impl_ex(
        pos, cell, pbc, radius, max_num_neighbors, enforce_max_strictly,
        c10::nullopt, c10::nullopt, RadiusGraphStage::Full);
    return std::make_tuple(std::get<0>(result), std::get<1>(result), std::get<2>(result));
}
