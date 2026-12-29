#pragma once
#include "dynamis_model/exchanger.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace dynamis_model {

// Device-resident push state for replay-safe ("device sync") exchanges inside IPCExchanger.
// Everything a push depends on that can change between calls lives here (or behind a pointer
// stored here): the generation counter (my_counter[0], bumped by dev_sync_kernel), the halo
// maps / push targets / sizes (refreshed by IPCExchanger::refresh_dev_meta), and buffer bases.
// Only the address of this struct is baked into captured CUDA graphs (allocated once per
// IPCExchanger and freed in ~IPCExchanger).
struct DevPushMeta {
    float *x_buf;                    // own x_buffer, slot 0 base
    int64_t x_slot_stride;           // floats between slots (0: single slot)
    float *g_buf;                    // own grad_recv_buffer, slot 0 base
    int64_t g_slot_stride;
    const int64_t *send_idx;         // [total_send] local row of every sent atom
    const int64_t *send_off;         // [W+1]
    const int64_t *recv_off;         // [W+1]
    const int64_t *bwd_unique_atoms; // [num_bwd_unique] sorted unique owned atoms
    const int64_t *bwd_atom_offsets; // [num_bwd_unique + 1] CSR offsets into bwd_src_rows
    const int64_t *bwd_src_rows;     // [total_send] sorted source rows in g_buf slot
    const PushTarget *fwd;           // [W]
    const PushTarget *bwd;           // [W]
    uint32_t *my_counter;            // own sync words: [0] gen, [1..2] watchdog ping-pong, [3] watchdog seq w
    const int64_t *peer_words;       // [W] base of every rank's sync words (own included), 0 = none
    const int64_t *neighbor_words;   // [num_neighbors] remote_counters_[r] for r != rank with send||recv > 0
    const int32_t *wd_local;         // drift-watchdog local flag [1], nullptr = off
    int32_t *wd_global;              // drift-watchdog global flag [1], nullptr = off
    int64_t num_local;
    int64_t total_send;
    int64_t total_recv;
    int64_t num_bwd_unique;
    int64_t world_size;
    int64_t rank;
    int64_t num_neighbors;
};

void launch_dev_push(bool forward, const float *src, const DevPushMeta *m, int64_t F,
                     int64_t rows_cap, cudaStream_t stream);
void launch_dev_sync(const DevPushMeta *m, int64_t world_size, bool sync_watchdog,
                     cudaStream_t stream);
void launch_dev_gather_ghosts(float *out, const float *row0, const DevPushMeta *m,
                              int64_t num_local, int64_t n_out, int64_t F, cudaStream_t stream);
void launch_dev_bwd_reduce(float *gin, const DevPushMeta *m, int64_t F, int64_t rows_cap,
                           cudaStream_t stream);

} // namespace dynamis_model
