// ipc_exchange_kernels.cu — CUDA kernels for one-sided push feature exchange.
//
// Single-kernel design: one kernel launch pushes to ALL peers simultaneously.
// Each thread handles one (atom, word) pair where the word type T is selected
// dynamically based on row byte size and pointer/stride alignment (up to uint4 / 16B).
// A binary search over send_offsets determines the target peer rank.

#include "dynamis_model/exchanger.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace dynamis_model
{

static inline int64_t select_copy_width(int64_t row_bytes, uintptr_t align_bits)
{
    if ((row_bytes & 15) == 0 && (align_bits & 15) == 0) return 16;
    if ((row_bytes & 7) == 0 && (align_bits & 7) == 0) return 8;
    if ((row_bytes & 3) == 0 && (align_bits & 3) == 0) return 4;
    if ((row_bytes & 1) == 0 && (align_bits & 1) == 0) return 2;
    return 1;
}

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
// Grid: 1D over total_send * width (where width = row_bytes / sizeof(T)).
// Each thread computes:
//   1. Which atom in the send list (atom_idx = linear / width)
//   2. Which word within the row (elem_idx = linear % width)
//   3. Binary search send_offsets to find target peer rank
//   4. Read from x[send_indices[atom_idx], elem_idx]
//   5. Write to target's remote_ptr[(remote_offset + local_atom_in_segment) * width + elem_idx]
template <typename T>
__global__ void gather_and_push_kernel(
    const T *__restrict__ x,                    // [N_local + N_ghost, width]
    const int64_t *__restrict__ send_offsets,   // [W+1] CSR
    const int64_t *__restrict__ send_indices,   // [total_send]
    const PushTarget *__restrict__ targets,     // [W]
    int64_t total_send,
    int64_t width,
    int64_t world_size,
    int64_t slot)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_elements = total_send * width;

    for (int64_t i = tid; i < total_elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t atom_idx = i / width;
        int64_t elem_idx = i % width;

        // Find which peer this atom belongs to via binary search on send_offsets
        int64_t peer = binary_search_segment(send_offsets, world_size, atom_idx);

        const PushTarget &tgt = targets[peer];

        // Local atom in this peer's segment
        int64_t local_in_segment = atom_idx - tgt.send_start;

        // Gather from local x
        int64_t src_atom = send_indices[atom_idx];
        T val = x[src_atom * width + elem_idx];

        // Write to remote ghost region (in active double-buffer slot)
        int64_t dst_offset = (tgt.remote_offset + local_in_segment) * width + elem_idx;
        T *dst_base = reinterpret_cast<T *>(
            static_cast<uint8_t *>(tgt.remote_ptr) + slot * tgt.slot_stride_bytes);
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
template <typename T>
__global__ void gather_ghost_grad_and_push_kernel(
    const T *__restrict__ grad,                 // [N_local + N_ghost, width] full gradient
    const int64_t *__restrict__ recv_offsets,   // [W+1] CSR (this rank's)
    const PushTarget *__restrict__ targets,     // [W] backward push targets
    int64_t num_local,
    int64_t total_recv,
    int64_t width,
    int64_t world_size,
    int64_t slot)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_elements = total_recv * width;

    for (int64_t i = tid; i < total_elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t ghost_idx = i / width;  // index within ghost region [0, total_recv)
        int64_t elem_idx = i % width;

        // Find which peer owns this ghost atom
        int64_t peer = binary_search_segment(recv_offsets, world_size, ghost_idx);

        const PushTarget &tgt = targets[peer];

        // Position within this peer's segment
        int64_t local_in_segment = ghost_idx - recv_offsets[peer];

        // Read gradient from ghost region (contiguous)
        T val = grad[(num_local + ghost_idx) * width + elem_idx];

        // Write to peer's grad_recv_buffer (in active double-buffer slot)
        int64_t dst_offset = (tgt.remote_offset + local_in_segment) * width + elem_idx;
        T *dst_base = reinterpret_cast<T *>(
            static_cast<uint8_t *>(tgt.remote_ptr) + slot * tgt.slot_stride_bytes);
        dst_base[dst_offset] = val;
    }

    __threadfence_system();
}

// Gather-to-staging kernel: gather from scattered send_local_indices into
// a contiguous local buffer. Writes are coalesced (sequential output).
// Used as stage 1 of the CE path.
template <typename T>
__global__ void gather_to_staging_kernel(
    const T *__restrict__ x,                    // [N_local + N_ghost, width]
    const int64_t *__restrict__ send_indices,   // [total_send]
    T *__restrict__ staging,                    // [total_send, width] contiguous output
    int64_t total_send,
    int64_t width)
{
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_elements = total_send * width;

    for (int64_t i = tid; i < total_elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x)
    {
        int64_t atom = i / width;
        int64_t elem = i % width;
        int64_t src_atom = send_indices[atom];
        staging[atom * width + elem] = x[src_atom * width + elem];
    }
}

// Launch helpers

void launch_gather_and_push(
    torch::Tensor x_buffer,
    torch::Tensor send_offsets,
    torch::Tensor send_local_indices,
    torch::Tensor fwd_targets,
    int64_t total_send,
    int64_t row_bytes,
    int64_t world_size,
    int64_t slot,
    uintptr_t target_align_bits,
    cudaStream_t stream)
{
    if (total_send == 0 || row_bytes == 0)
        return;

    uintptr_t align_bits = reinterpret_cast<uintptr_t>(x_buffer.data_ptr()) | target_align_bits;
    int64_t copy_width = select_copy_width(row_bytes, align_bits);
    int64_t width = row_bytes / copy_width;

    int64_t total_elements = total_send * width;
    int threads = 256;
    int blocks = std::min(static_cast<int64_t>((total_elements + threads - 1) / threads),
                          static_cast<int64_t>(65535));

    const void *x_ptr = x_buffer.data_ptr();
    const int64_t *so_ptr = send_offsets.data_ptr<int64_t>();
    const int64_t *si_ptr = send_local_indices.data_ptr<int64_t>();
    const PushTarget *tgt_ptr = reinterpret_cast<const PushTarget *>(fwd_targets.data_ptr());

    switch (copy_width) {
        case 16:
            gather_and_push_kernel<uint4><<<blocks, threads, 0, stream>>>(
                static_cast<const uint4 *>(x_ptr), so_ptr, si_ptr, tgt_ptr,
                total_send, width, world_size, slot);
            break;
        case 8:
            gather_and_push_kernel<uint64_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint64_t *>(x_ptr), so_ptr, si_ptr, tgt_ptr,
                total_send, width, world_size, slot);
            break;
        case 4:
            gather_and_push_kernel<uint32_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint32_t *>(x_ptr), so_ptr, si_ptr, tgt_ptr,
                total_send, width, world_size, slot);
            break;
        case 2:
            gather_and_push_kernel<uint16_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint16_t *>(x_ptr), so_ptr, si_ptr, tgt_ptr,
                total_send, width, world_size, slot);
            break;
        default:
            gather_and_push_kernel<uint8_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t *>(x_ptr), so_ptr, si_ptr, tgt_ptr,
                total_send, width, world_size, slot);
            break;
    }

    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gather_and_push_kernel launch failed: ",
                cudaGetErrorString(err));
}

void launch_gather_ghost_grad_and_push(
    torch::Tensor grad,
    torch::Tensor recv_offsets,
    torch::Tensor bwd_targets,
    int64_t num_local,
    int64_t total_recv,
    int64_t row_bytes,
    int64_t world_size,
    int64_t slot,
    uintptr_t target_align_bits,
    cudaStream_t stream)
{
    if (total_recv == 0 || row_bytes == 0)
        return;

    uintptr_t align_bits = reinterpret_cast<uintptr_t>(grad.data_ptr()) | target_align_bits;
    int64_t copy_width = select_copy_width(row_bytes, align_bits);
    int64_t width = row_bytes / copy_width;

    int64_t total_elements = total_recv * width;
    int threads = 256;
    int blocks = std::min(static_cast<int64_t>((total_elements + threads - 1) / threads),
                          static_cast<int64_t>(65535));

    const void *grad_ptr = grad.data_ptr();
    const int64_t *ro_ptr = recv_offsets.data_ptr<int64_t>();
    const PushTarget *tgt_ptr = reinterpret_cast<const PushTarget *>(bwd_targets.data_ptr());

    switch (copy_width) {
        case 16:
            gather_ghost_grad_and_push_kernel<uint4><<<blocks, threads, 0, stream>>>(
                static_cast<const uint4 *>(grad_ptr), ro_ptr, tgt_ptr,
                num_local, total_recv, width, world_size, slot);
            break;
        case 8:
            gather_ghost_grad_and_push_kernel<uint64_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint64_t *>(grad_ptr), ro_ptr, tgt_ptr,
                num_local, total_recv, width, world_size, slot);
            break;
        case 4:
            gather_ghost_grad_and_push_kernel<uint32_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint32_t *>(grad_ptr), ro_ptr, tgt_ptr,
                num_local, total_recv, width, world_size, slot);
            break;
        case 2:
            gather_ghost_grad_and_push_kernel<uint16_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint16_t *>(grad_ptr), ro_ptr, tgt_ptr,
                num_local, total_recv, width, world_size, slot);
            break;
        default:
            gather_ghost_grad_and_push_kernel<uint8_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t *>(grad_ptr), ro_ptr, tgt_ptr,
                num_local, total_recv, width, world_size, slot);
            break;
    }

    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gather_ghost_grad_and_push_kernel launch failed: ",
                cudaGetErrorString(err));
}

void launch_gather_to_staging(
    torch::Tensor x_buffer,
    torch::Tensor send_local_indices,
    torch::Tensor staging,
    int64_t total_send,
    int64_t row_bytes,
    cudaStream_t stream)
{
    if (total_send == 0 || row_bytes == 0)
        return;

    uintptr_t align_bits = reinterpret_cast<uintptr_t>(x_buffer.data_ptr()) |
                           reinterpret_cast<uintptr_t>(staging.data_ptr());
    int64_t copy_width = select_copy_width(row_bytes, align_bits);
    int64_t width = row_bytes / copy_width;

    int64_t total_elements = total_send * width;
    int threads = 256;
    int blocks = std::min(static_cast<int64_t>((total_elements + threads - 1) / threads),
                          static_cast<int64_t>(65535));

    const void *x_ptr = x_buffer.data_ptr();
    const int64_t *si_ptr = send_local_indices.data_ptr<int64_t>();
    void *staging_ptr = staging.data_ptr();

    switch (copy_width) {
        case 16:
            gather_to_staging_kernel<uint4><<<blocks, threads, 0, stream>>>(
                static_cast<const uint4 *>(x_ptr), si_ptr, static_cast<uint4 *>(staging_ptr),
                total_send, width);
            break;
        case 8:
            gather_to_staging_kernel<uint64_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint64_t *>(x_ptr), si_ptr,
                static_cast<uint64_t *>(staging_ptr), total_send, width);
            break;
        case 4:
            gather_to_staging_kernel<uint32_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint32_t *>(x_ptr), si_ptr,
                static_cast<uint32_t *>(staging_ptr), total_send, width);
            break;
        case 2:
            gather_to_staging_kernel<uint16_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint16_t *>(x_ptr), si_ptr,
                static_cast<uint16_t *>(staging_ptr), total_send, width);
            break;
        default:
            gather_to_staging_kernel<uint8_t><<<blocks, threads, 0, stream>>>(
                static_cast<const uint8_t *>(x_ptr), si_ptr,
                static_cast<uint8_t *>(staging_ptr), total_send, width);
            break;
    }

    auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "gather_to_staging_kernel launch failed: ",
                cudaGetErrorString(err));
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
