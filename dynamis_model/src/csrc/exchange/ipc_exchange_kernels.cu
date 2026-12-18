// ipc_exchange_kernels.cu — CUDA kernels for one-sided push feature exchange.
//
// Single-kernel design: one kernel launch pushes to ALL peers simultaneously.
// Each thread handles one (atom, feature_element) pair. A binary search over
// send_offsets determines the target peer rank.

#include "ipc_dev_meta.hpp"
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace dynamis_model
{

// Binary search: find the CSR segment that contains `idx`.
// Returns r such that offsets[r] <= idx < offsets[r+1].
__device__ __forceinline__ int64_t
binary_search_segment(const int64_t *offsets, int64_t num_segments, int64_t idx)
{
    int64_t lo = 0, hi = num_segments - 1;
    while (lo < hi)
    {
        int64_t mid = (lo + hi + 1) >> 1;
        if (offsets[mid] <= idx)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

// Forward push kernel: gather from local x_buffer, write to peers' ghost regions.
//
// Grid: 1D over total_send * feature_dim.
// Each thread computes:
//   1. Which atom in the send list (atom_idx = linear / feature_dim)
//   2. Which feature element (feat_idx = linear % feature_dim)
//   3. Binary search send_offsets to find target peer rank
//   4. Read from x[send_local_indices[atom_idx], feat_idx]
//   5. Write to target's remote_ptr[(remote_offset + local_atom_in_segment) * feature_dim + feat_idx]
__global__ void gather_and_push_kernel(
    const float *__restrict__ x,               // [N_local + N_ghost, F]
    const int64_t *__restrict__ send_offsets,   // [W+1] CSR
    const int64_t *__restrict__ send_indices,   // [total_send]
    const PushTarget *__restrict__ targets,     // [W]
    int64_t total_send,
    int64_t feature_dim,
    int64_t world_size,
    int64_t slot)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_elements = total_send * feature_dim;

    for (int64_t i = tid; i < total_elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t atom_idx = i / feature_dim;
        int64_t feat_idx = i % feature_dim;

        // Find which peer this atom belongs to via binary search on send_offsets
        int64_t peer = binary_search_segment(send_offsets, world_size, atom_idx);

        const PushTarget &tgt = targets[peer];

        // Local atom in this peer's segment
        int64_t local_in_segment = atom_idx - tgt.send_start;

        // Gather from local x
        int64_t src_atom = send_indices[atom_idx];
        float val = x[src_atom * feature_dim + feat_idx];

        // Write to remote ghost region (in active double-buffer slot)
        int64_t dst_offset = (tgt.remote_offset + local_in_segment) * feature_dim + feat_idx;
        float *dst_base = tgt.remote_ptr + slot * tgt.slot_stride;
        dst_base[dst_offset] = val;
    }

    // Make NVLink writes visible to other GPU contexts (required before IPC event record)
    __threadfence_system();
}

// Backward push kernel: gather gradients from ghost region, write to peers' grad_recv_buffer.
//
// In backward, each rank gathers gradients at its own ghost positions (contiguous)
// and pushes them to the owning rank's grad_recv_buffer.
//
// The recv_offsets CSR on this rank tells us where each peer's ghost atoms are:
//   ghost atoms from peer r: x[num_local + recv_offsets[r] : num_local + recv_offsets[r+1]]
//
// We push these to peer r's grad_recv_buffer at the offset where peer r
// expects to receive gradients from us.
__global__ void gather_ghost_grad_and_push_kernel(
    const float *__restrict__ grad,            // [N_local + N_ghost, F] full gradient
    const int64_t *__restrict__ recv_offsets,   // [W+1] CSR (this rank's)
    const PushTarget *__restrict__ targets,     // [W] backward push targets
    int64_t num_local,
    int64_t total_recv,
    int64_t feature_dim,
    int64_t world_size,
    int64_t slot)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_elements = total_recv * feature_dim;

    for (int64_t i = tid; i < total_elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t ghost_idx = i / feature_dim;  // index within ghost region [0, total_recv)
        int64_t feat_idx = i % feature_dim;

        // Find which peer owns this ghost atom
        int64_t peer = binary_search_segment(recv_offsets, world_size, ghost_idx);

        const PushTarget &tgt = targets[peer];

        // Position within this peer's segment
        int64_t local_in_segment = ghost_idx - recv_offsets[peer];

        // Read gradient from ghost region (contiguous)
        float val = grad[(num_local + ghost_idx) * feature_dim + feat_idx];

        // Write to peer's grad_recv_buffer (in active double-buffer slot)
        int64_t dst_offset = (tgt.remote_offset + local_in_segment) * feature_dim + feat_idx;
        float *dst_base = tgt.remote_ptr + slot * tgt.slot_stride;
        dst_base[dst_offset] = val;
    }

    __threadfence_system();
}

// ---------------------------------------------------------------------------
// Row kernels (feature_dim >= 32): one warp per row (atom). The peer lookup and the row addresses
// are computed once per row and the row is copied with 16 B loads / stores (scalar fallback for a
// misaligned row or F % 4 != 0). The element kernels above remain for narrow rows.
// ---------------------------------------------------------------------------
template<bool kCG = false>
__device__ __forceinline__ float4 ld4(const float4 *p)
{
    return kCG ? __ldcg(p) : __ldg(p);
}
template<bool kCG = false>
__device__ __forceinline__ float ld1(const float *p)
{
    return kCG ? __ldcg(p) : __ldg(p);
}

template<bool kCG = false>
__device__ __forceinline__ void copy_row_warp(const float *__restrict__ src,
                                              float *__restrict__ dst, int64_t F, int lane)
{
    if ((F & 3) == 0 &&
        ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
        const float4 *__restrict__ s4 = reinterpret_cast<const float4 *>(src);
        float4 *__restrict__ d4 = reinterpret_cast<float4 *>(dst);
        const int64_t n4 = F >> 2;
        int64_t j = lane;
        // 4 loads in flight per lane before the (remote) stores
        for (; j + 96 < n4; j += 128) {
            float4 a = ld4<kCG>(s4 + j), b = ld4<kCG>(s4 + j + 32), c = ld4<kCG>(s4 + j + 64),
                   d = ld4<kCG>(s4 + j + 96);
            d4[j] = a;
            d4[j + 32] = b;
            d4[j + 64] = c;
            d4[j + 96] = d;
        }
        for (; j < n4; j += 32)
            d4[j] = ld4<kCG>(s4 + j);
    } else {
        for (int64_t j = lane; j < F; j += 32)
            dst[j] = ld1<kCG>(src + j);
    }
}

__global__ void gather_and_push_rows_kernel(const float *__restrict__ x,
                                            const int64_t *__restrict__ send_offsets,
                                            const int64_t *__restrict__ send_indices,
                                            const PushTarget *__restrict__ targets,
                                            int64_t total_send, int64_t feature_dim,
                                            int64_t world_size, int64_t slot)
{
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (int64_t row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row < total_send; row += nwarps) {
        const int64_t peer = binary_search_segment(send_offsets, world_size, row); // warp-uniform
        const PushTarget &tgt = targets[peer];
        const float *src = x + send_indices[row] * feature_dim;
        float *dst = tgt.remote_ptr + slot * tgt.slot_stride +
                (tgt.remote_offset + (row - tgt.send_start)) * feature_dim;
        copy_row_warp(src, dst, feature_dim, lane);
    }
    __threadfence_system();
}

__global__ void gather_ghost_grad_and_push_rows_kernel(const float *__restrict__ grad,
                                                       const int64_t *__restrict__ recv_offsets,
                                                       const PushTarget *__restrict__ targets,
                                                       int64_t num_local, int64_t total_recv,
                                                       int64_t feature_dim, int64_t world_size,
                                                       int64_t slot)
{
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         g < total_recv; g += nwarps) {
        const int64_t peer = binary_search_segment(recv_offsets, world_size, g); // warp-uniform
        const PushTarget &tgt = targets[peer];
        const float *src = grad + (num_local + g) * feature_dim;
        float *dst = tgt.remote_ptr + slot * tgt.slot_stride +
                (tgt.remote_offset + (g - recv_offsets[peer])) * feature_dim;
        copy_row_warp(src, dst, feature_dim, lane);
    }
    __threadfence_system();
}

static bool use_row_kernels(int64_t feature_dim)
{
    return feature_dim >= 32;
}

static int row_kernel_blocks(int64_t rows)
{
    // 8 warps (rows) per block, at most ~16 blocks per SM worth of rows in flight (grid-stride
    // beyond that)
    static const int max_blocks = [] {
        int dev = 0, sms = 132;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        return sms * 16;
    }();
    return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((rows + 7) / 8, max_blocks)));
}

// ---------------------------------------------------------------------------
// Device-sync push path (IPCExchanger::exchange_forward/backward, DevPushMeta).
// Per push: push kernel (slot = (g + 1) & 1 with g = own counter word) -> sync kernel (g += 1,
// publish with a system-scope release store, then spin on neighbors [sync_watchdog=false] or all
// ranks + watchdog OR [sync_watchdog=true]) -> gather (forward: ghost rows of slot g & 1 into the
// output) / deterministic CSR reduce (backward).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t *p)
{
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_sys(uint32_t *p, uint32_t v)
{
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_vol(const uint32_t *p)
{
    return *reinterpret_cast<const volatile uint32_t *>(p);
}

__global__ void dev_push_fwd_kernel(const float *__restrict__ x, const DevPushMeta *__restrict__ m,
                                    int64_t F)
{
    const int64_t total = m->total_send;
    if (total == 0)
        return;
    const int64_t slot = (ld_vol(m->my_counter) + 1u) & 1u;
    const int64_t W = m->world_size;
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (int64_t row = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         row < total; row += nwarps) {
        const int64_t peer = binary_search_segment(m->send_off, W, row);
        const PushTarget &tgt = m->fwd[peer];
        float *dst = tgt.remote_ptr + slot * tgt.slot_stride +
                (tgt.remote_offset + (row - tgt.send_start)) * F;
        copy_row_warp(x + m->send_idx[row] * F, dst, F, lane);
    }
    __threadfence_system();
}

__global__ void dev_push_bwd_kernel(const float *__restrict__ grad,
                                    const DevPushMeta *__restrict__ m, int64_t F)
{
    const int64_t total = m->total_recv;
    if (total == 0)
        return;
    const int64_t slot = (ld_vol(m->my_counter) + 1u) & 1u;
    const int64_t W = m->world_size, nl = m->num_local;
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5; g < total;
         g += nwarps) {
        const int64_t peer = binary_search_segment(m->recv_off, W, g);
        const PushTarget &tgt = m->bwd[peer];
        float *dst = tgt.remote_ptr + slot * tgt.slot_stride +
                (tgt.remote_offset + (g - m->recv_off[peer])) * F;
        copy_row_warp(grad + (nl + g) * F, dst, F, lane);
    }
    __threadfence_system();
}

// One block. Thread 0 publishes generation g = own + 1 (and independent watchdog sequence w = c[3] + 1
// plus ping-pong wd_local into c[1 + (w & 1)] when sync_watchdog=true), then threads wait on
// neighbor_words (sync_watchdog=false) or all W peer_words + OR into wd_global (sync_watchdog=true).
__global__ void dev_sync_kernel(const DevPushMeta *__restrict__ m, bool sync_watchdog)
{
    __shared__ uint32_t g_s, w_s, acc_s;
    uint32_t *c = m->my_counter;
    if (threadIdx.x == 0) {
        const uint32_t g = ld_vol(c) + 1u;
        if (sync_watchdog) {
            const uint32_t w = ld_vol(c + 3) + 1u;
            if (m->wd_local)
                c[1 + (w & 1u)] = static_cast<uint32_t>(
                        *reinterpret_cast<const volatile int32_t *>(m->wd_local));
            c[3] = w;
            __threadfence_system();
            st_release_sys(c, g);
            g_s = g;
            w_s = w;
            acc_s = 0;
        } else {
            st_release_sys(c, g);
            g_s = g;
        }
    }
    __syncthreads();
    const uint32_t g = g_s;
    if (!sync_watchdog) {
        const int64_t N = m->num_neighbors;
        for (int64_t i = threadIdx.x; i < N; i += blockDim.x) {
            const uint32_t *w = reinterpret_cast<const uint32_t *>(m->neighbor_words[i]);
            while (static_cast<int32_t>(ld_acquire_sys(w) - g) < 0)
                __nanosleep(32);
        }
        return;
    }
    const int64_t W = m->world_size, me = m->rank;
    for (int64_t r = threadIdx.x; r < W; r += blockDim.x) {
        if (r == me)
            continue;
        const int64_t base = m->peer_words[r];
        if (base == 0)
            continue;
        const uint32_t *w = reinterpret_cast<const uint32_t *>(base);
        while (static_cast<int32_t>(ld_acquire_sys(w) - g) < 0)
            __nanosleep(32);
    }
    __syncthreads();
    if (m->wd_global) {
        const uint32_t w_slot = 1u + (w_s & 1u);
        uint32_t acc = 0;
        for (int64_t r = threadIdx.x; r < W; r += blockDim.x) {
            const int64_t base = m->peer_words[r];
            if (base != 0)
                acc |= ld_vol(reinterpret_cast<const uint32_t *>(base) + w_slot);
        }
        if (acc)
            atomicOr(&acc_s, acc);
        __syncthreads();
        if (threadIdx.x == 0)
            *m->wd_global = static_cast<int32_t>(acc_s);
    }
}

// out rows [num_local, n_out): real ghost j < total_recv from slot g & 1, else a copy of row0
// (padding)
__global__ void dev_gather_ghosts_kernel(float *__restrict__ out, const float *__restrict__ row0,
                                         const DevPushMeta *__restrict__ m, int64_t n_out,
                                         int64_t F)
{
    const int64_t nl = m->num_local, nr = m->total_recv;
    const float *base =
            m->x_buf + static_cast<int64_t>(ld_vol(m->my_counter) & 1u) * m->x_slot_stride;
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (int64_t j = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         nl + j < n_out; j += nwarps) {
        if (j < nr)
            copy_row_warp<true>(base + (nl + j) * F, out + (nl + j) * F, F, lane);
        else
            copy_row_warp<true>(row0, out + (nl + j) * F, F, lane);
    }
}

// Deterministic owner-side CSR backward reduction: one warp per unique boundary atom u,
// accumulating sorted source rows bwd_src_rows[beg..end) into gin[atom] with zero atomics.
__global__ void dev_bwd_reduce_kernel(float *__restrict__ gin, const DevPushMeta *__restrict__ m,
                                      int64_t F)
{
    const int64_t num_unique = m->num_bwd_unique;
    if (num_unique == 0)
        return;
    const float *base =
            m->g_buf + static_cast<int64_t>(ld_vol(m->my_counter) & 1u) * m->g_slot_stride;
    const int lane = threadIdx.x & 31;
    const int64_t nwarps = (static_cast<int64_t>(gridDim.x) * blockDim.x) >> 5;
    for (int64_t u = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
         u < num_unique; u += nwarps) {
        const int64_t atom = m->bwd_unique_atoms[u];
        const int64_t beg = m->bwd_atom_offsets[u];
        const int64_t end = m->bwd_atom_offsets[u + 1];
        float *dst = gin + atom * F;
        if ((F & 3) == 0 &&
            ((reinterpret_cast<uintptr_t>(base) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0) {
            float4 *d4 = reinterpret_cast<float4 *>(dst);
            const int64_t n4 = F >> 2;
            for (int64_t j = lane; j < n4; j += 32) {
                float4 acc = d4[j];
                for (int64_t k = beg; k < end; ++k) {
                    const float4 v = __ldcg(
                            reinterpret_cast<const float4 *>(base + m->bwd_src_rows[k] * F) + j);
                    acc.x += v.x;
                    acc.y += v.y;
                    acc.z += v.z;
                    acc.w += v.w;
                }
                d4[j] = acc;
            }
        } else {
            for (int64_t j = lane; j < F; j += 32) {
                float acc = dst[j];
                for (int64_t k = beg; k < end; ++k) {
                    acc += __ldcg(base + m->bwd_src_rows[k] * F + j);
                }
                dst[j] = acc;
            }
        }
    }
}

void launch_dev_push(bool forward, const float *src, const DevPushMeta *m, int64_t F,
                     int64_t rows_cap, cudaStream_t stream)
{
    const int blocks = row_kernel_blocks(std::max<int64_t>(rows_cap, 1));
    if (forward)
        dev_push_fwd_kernel<<<blocks, 256, 0, stream>>>(src, m, F);
    else
        dev_push_bwd_kernel<<<blocks, 256, 0, stream>>>(src, m, F);
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "dev_push kernel launch failed: ", cudaGetErrorString(err));
}

void launch_dev_sync(const DevPushMeta *m, int64_t world_size, bool sync_watchdog,
                     cudaStream_t stream)
{
    const int threads = static_cast<int>(
            std::min<int64_t>(1024, std::max<int64_t>(32, (world_size + 31) / 32 * 32)));
    dev_sync_kernel<<<1, threads, 0, stream>>>(m, sync_watchdog);
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "dev_sync_kernel launch failed: ", cudaGetErrorString(err));
}

void launch_dev_gather_ghosts(float *out, const float *row0, const DevPushMeta *m,
                              int64_t num_local, int64_t n_out, int64_t F, cudaStream_t stream)
{
    if (n_out <= num_local)
        return;
    dev_gather_ghosts_kernel<<<row_kernel_blocks(n_out - num_local), 256, 0, stream>>>(out, row0, m,
                                                                                       n_out, F);
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess,
                "dev_gather_ghosts_kernel launch failed: ", cudaGetErrorString(err));
}

void launch_dev_bwd_reduce(float *gin, const DevPushMeta *m, int64_t F, int64_t rows_cap,
                           cudaStream_t stream)
{
    dev_bwd_reduce_kernel<<<row_kernel_blocks(std::max<int64_t>(rows_cap, 1)), 256, 0, stream>>>(
            gin, m, F);
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess,
                "dev_bwd_reduce_kernel launch failed: ", cudaGetErrorString(err));
}

// Gather-to-staging kernel: gather from scattered send_local_indices into
// a contiguous local buffer. Writes are coalesced (sequential output).
// Used as stage 1 of the CE path.
__global__ void gather_to_staging_kernel(
    const float *__restrict__ x,               // [N_local + N_ghost, F]
    const int64_t *__restrict__ send_indices,   // [total_send]
    float *__restrict__ staging,                // [total_send, F] contiguous output
    int64_t total_send,
    int64_t feature_dim)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_elements = total_send * feature_dim;

    for (int64_t i = tid; i < total_elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t atom = i / feature_dim;
        int64_t feat = i % feature_dim;
        int64_t src_atom = send_indices[atom];
        staging[atom * feature_dim + feat] = x[src_atom * feature_dim + feat];
    }
}

// Launch helpers

void launch_gather_and_push(
    torch::Tensor x_buffer,
    torch::Tensor send_offsets,
    torch::Tensor send_local_indices,
    torch::Tensor fwd_targets,
    int64_t total_send,
    int64_t feature_dim,
    int64_t world_size,
    int64_t slot,
    cudaStream_t stream)
{
    if (total_send == 0)
        return;

    if (use_row_kernels(feature_dim)) {
        gather_and_push_rows_kernel<<<row_kernel_blocks(total_send), 256, 0, stream>>>(
                x_buffer.data_ptr<float>(), send_offsets.data_ptr<int64_t>(),
                send_local_indices.data_ptr<int64_t>(),
                reinterpret_cast<const PushTarget *>(fwd_targets.data_ptr()), total_send,
                feature_dim, world_size, slot);
        return;
    }

    int64_t total_elements = total_send * feature_dim;
    int threads = 256;
    int blocks = std::min(static_cast<int64_t>((total_elements + threads - 1) / threads),
                          static_cast<int64_t>(65535));

    gather_and_push_kernel<<<blocks, threads, 0, stream>>>(
        x_buffer.data_ptr<float>(),
        send_offsets.data_ptr<int64_t>(),
        send_local_indices.data_ptr<int64_t>(),
        reinterpret_cast<const PushTarget *>(fwd_targets.data_ptr()),
        total_send,
        feature_dim,
        world_size,
        slot);
}

void launch_gather_ghost_grad_and_push(
    torch::Tensor grad,
    torch::Tensor recv_offsets,
    torch::Tensor bwd_targets,
    int64_t num_local,
    int64_t total_recv,
    int64_t feature_dim,
    int64_t world_size,
    int64_t slot,
    cudaStream_t stream)
{
    if (total_recv == 0)
        return;

    if (use_row_kernels(feature_dim)) {
        gather_ghost_grad_and_push_rows_kernel<<<row_kernel_blocks(total_recv), 256, 0, stream>>>(
                grad.data_ptr<float>(), recv_offsets.data_ptr<int64_t>(),
                reinterpret_cast<const PushTarget *>(bwd_targets.data_ptr()), num_local, total_recv,
                feature_dim, world_size, slot);
        return;
    }

    int64_t total_elements = total_recv * feature_dim;
    int threads = 256;
    int blocks = std::min(static_cast<int64_t>((total_elements + threads - 1) / threads),
                          static_cast<int64_t>(65535));

    gather_ghost_grad_and_push_kernel<<<blocks, threads, 0, stream>>>(
        grad.data_ptr<float>(),
        recv_offsets.data_ptr<int64_t>(),
        reinterpret_cast<const PushTarget *>(bwd_targets.data_ptr()),
        num_local,
        total_recv,
        feature_dim,
        world_size,
        slot);
}

void launch_gather_to_staging(
    torch::Tensor x_buffer,
    torch::Tensor send_local_indices,
    torch::Tensor staging,
    int64_t total_send,
    int64_t feature_dim,
    cudaStream_t stream)
{
    if (total_send == 0)
        return;

    int64_t total_elements = total_send * feature_dim;
    int threads = 256;
    int blocks = std::min(static_cast<int64_t>((total_elements + threads - 1) / threads),
                          static_cast<int64_t>(65535));

    gather_to_staging_kernel<<<blocks, threads, 0, stream>>>(
        x_buffer.data_ptr<float>(),
        send_local_indices.data_ptr<int64_t>(),
        staging.data_ptr<float>(),
        total_send,
        feature_dim);
}

// Drift-watchdog piggyback: bitwise OR of flag[slot] over every rank's sync word
// (the flag is a small bit field, e.g. bit 0 = rebuild, bit 1 = breach).
// Launched right after wait_for_pushes(), so every rank has already written the
// current generation; the words live in peers' memory, hence the volatile loads.
// One warp, one remote load per lane (W <= 32; up to 3 per lane on NVL72), so the
// cost does not grow with W the way a serial loop over peers would.
__global__ void watchdog_or_kernel(
    const int64_t *__restrict__ sync_word_ptrs,
    int64_t world_size,
    uint32_t slot,
    uint32_t *__restrict__ global_flag)
{
    uint32_t acc = 0;
    for (int64_t r = threadIdx.x; r < world_size; r += blockDim.x)
    {
        const int64_t base = sync_word_ptrs[r];
        if (base == 0)
            continue;
        const volatile uint32_t *word = reinterpret_cast<const volatile uint32_t *>(base);
        acc |= word[1 + slot];
    }
    for (int offset = 16; offset > 0; offset >>= 1)
        acc |= __shfl_xor_sync(0xffffffffu, acc, offset);
    if (threadIdx.x == 0)
        *global_flag = acc;
}

void launch_watchdog_or(
    torch::Tensor sync_word_ptrs,
    int64_t world_size,
    uint32_t slot,
    torch::Tensor global_flag,
    cudaStream_t stream)
{
    watchdog_or_kernel<<<1, 32, 0, stream>>>(
        sync_word_ptrs.data_ptr<int64_t>(),
        world_size,
        slot,
        reinterpret_cast<uint32_t *>(global_flag.data_ptr<int32_t>()));
    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "watchdog_or_kernel launch failed: ",
                cudaGetErrorString(err));
}

} // namespace dynamis_model
