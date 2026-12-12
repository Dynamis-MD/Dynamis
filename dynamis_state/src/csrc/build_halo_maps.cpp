// build_halo_maps.cpp — Shared halo map builder (CUDA).
//
// Per-rank: only edges whose target is one of this rank's atoms are built (radius graph at
// cutoff + ghost buffer, targets = local atoms, sources = all atoms). Those edges give both
// directions: a remote source is a ghost we receive, and the local target of that edge is an
// atom we send to the source's owner. Both CSR lists are grouped by peer rank and sorted by
// global id within a peer, so sender and receiver agree without exchanging plans.
//
// This needs the per-rank graphs to be exactly symmetric (edge j -> i on i's owner iff edge
// i -> j on j's owner). is_neighbor in radius_graph_kernels.cu guarantees it for an untruncated
// graph when every rank passes bitwise the same positions, cell and cutoff.

#include "dynamis_state/dist_graph_ops.hpp"
#include "dynamis_state/partitioner.hpp"
#include "dynamis_state/radius_graph.hpp"
#include "dynamis_state/timing.hpp"

namespace dynamis_state {

void AbstractPartitioner::build_halo_maps(PartitionMessagePassingInfo &info,
                                          const MolecularInfo &global_state,
                                          const DistEnvironment &env,
                                          const SimulationConfig &config)
{
    auto pos = global_state.atom_positions;
    auto device = pos.device();
    TORCH_CHECK(pos.is_cuda(), "build_halo_maps requires CUDA positions");
    Timer t;
    t.start("build_halo_maps", TimerClass::Compute, Where::Device);

    long N = static_cast<long>(global_state.num_atoms);
    long W = static_cast<long>(env.world_size);
    long R = static_cast<long>(env.global_rank);

    float ghost_cutoff = static_cast<float>(config.cutoff + config.ghost_cutoff_buffer);
    auto cell = config.cell.to(device).to(torch::kFloat);
    auto pbc = config.pbc.to(device);
    auto partition_id = info.partition_id.to(device).to(torch::kLong);

    auto my_indices = torch::nonzero(partition_id.eq(R)).squeeze(-1); // [num_local], ascending
    long num_local = my_indices.size(0);

    // Never truncated by config.max_num_neighbors: the truncated graph is asymmetric and its
    // nearest-k sets change within the skin window, so ghosts must cover every r+skin pair.
    auto graph = radius_graph_pbc_ex(pos.to(torch::kFloat), cell, pbc, ghost_cutoff,
                                     /*max_num_neighbors=*/0, /*enforce_max_strictly=*/false,
                                     my_indices);
    auto edge_index = std::get<0>(graph); // [2, E_local], global ids, dst local

    auto halo = extract_halo_info(edge_index, partition_id, my_indices, R, W, N);
    info.send_offsets = std::get<0>(halo);
    info.send_local_indices = std::get<1>(halo);
    info.recv_offsets = std::get<2>(halo);
    info.recv_ghost_indices = std::get<3>(halo);
    info.interior_mask = std::get<4>(halo);

    // Row R of the send/recv matrix: halo send counts, local atom count on the diagonal.
    const auto &send_offsets = info.send_offsets;
    auto send_counts_per_rank = send_offsets.slice(0, 1, W + 1) - send_offsets.slice(0, 0, W);
    info.global_send_recv_matrix.select(0, R).copy_(send_counts_per_rank);
    info.global_send_recv_matrix.index_put_({ R, R }, num_local);

    t.stop();
}

} // namespace dynamis_state
