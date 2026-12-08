#pragma once
#include "dynamis_state/dynamis_state.hpp"

#include <cmath>
#include <vector>

namespace dynamis_state {

class AbstractPartitioner
{
public:
    virtual ~AbstractPartitioner() = default;

    // Subclass implements: fills partition_id, partition_indices,
    // global_send_recv_matrix.
    virtual PartitionMessagePassingInfo partition(const MolecularInfo &state,
                                                  const DistEnvironment &env) = 0;

    // Speed-aware load balancing: relative work share of every rank (size W, all > 0). Rank r then
    // gets cap[r] / sum(cap) of the total (edge) weight instead of 1 / W. Empty (default) or all
    // equal = the usual equal split, bit-identical to no capacities. SFCPartitioner honours it;
    // KDTreePartitioner / SimpleSpatialPartitioner reject non-uniform capacities.
    void set_rank_capacity(const std::vector<double> &cap)
    {
        for (double c : cap)
            TORCH_CHECK(std::isfinite(c) && c > 0.0,
                        "rank capacity must be finite and > 0, got ", c);
        cap_ = cap;
    }
    std::vector<double> rank_capacity() const { return cap_; }

    // int64 prefix sum of the capacities in fixed point (mean 2^16), [W + 1] with C_0 = 0; empty
    // when no capacities are set or all are equal (then callers keep their equal-split code path).
    // Integers keep the cut positions exact and identical on every rank.
    std::vector<int64_t> capacity_prefix(int64_t W) const
    {
        if (cap_.empty())
            return { };
        TORCH_CHECK(static_cast<int64_t>(cap_.size()) == W, "rank capacity has ", cap_.size(),
                    " entries, world size is ", W);
        double mean = 0.0;
        for (double c : cap_)
            mean += c / static_cast<double>(W);
        std::vector<int64_t> q(W);
        bool uniform = true;
        for (int64_t r = 0; r < W; ++r) {
            q[r] = std::max<int64_t>(1, std::llround(cap_[r] / mean * 65536.0));
            uniform = uniform && q[r] == q[0];
        }
        if (uniform)
            return { };
        std::vector<int64_t> pre(W + 1, 0);
        for (int64_t r = 0; r < W; ++r)
            pre[r + 1] = pre[r] + q[r];
        return pre;
    }

    // Shared: builds CSR halo maps using info.partition_id + CUDA radius_graph_pbc.
    // Fills send_offsets, send_local_indices, recv_offsets, recv_ghost_indices,
    // interior_mask, and updates global_send_recv_matrix with halo counts.
    void build_halo_maps(PartitionMessagePassingInfo &info, const MolecularInfo &global_state,
                         const DistEnvironment &env, const SimulationConfig &config);

protected:
    std::vector<double> cap_;
};

class SimpleSpatialPartitioner : public AbstractPartitioner
{
    // Identity partitioner: contiguous split of global atoms across ranks.
    // Rank r gets atoms [r*N/W, (r+1)*N/W).
public:
    PartitionMessagePassingInfo partition(const MolecularInfo &state,
                                          const DistEnvironment &env) override;
};

class KDTreePartitioner : public AbstractPartitioner
{
    // Uses a KD-tree to spatially partition the atoms. More efficient
    // for large systems with non-uniform atom distributions.
    //
    // Three partition modes:
    //   1. Unweighted: edge_counts undefined, no SimulationConfig
    //   2. User-weighted: edge_counts set on MolecularInfo
    //   3. Auto-weighted: edge_counts undefined + SimulationConfig provided
    //      → builds graph at cutoff, computes edge_counts, stores edge_index
public:
    // Modes 1 & 2: unweighted or user-provided weights
    PartitionMessagePassingInfo partition(const MolecularInfo &state,
                                          const DistEnvironment &env) override;

    // Mode 3: auto-compute edge weights via radius_graph_pbc (CUDA only).
    // Builds graph at config.cutoff, counts edges per atom, partitions by cost.
    // Stores the graph in info.edge_index for downstream use.
    PartitionMessagePassingInfo partition(const MolecularInfo &state, const DistEnvironment &env,
                                          const SimulationConfig &config);
};

enum class SFCCurveType : int { Morton = 0, Hilbert = 1 };

class SFCPartitioner : public AbstractPartitioner
{
    // Uses a space-filling curve (Morton Z-curve or Hilbert curve) to partition
    // the atoms. Good locality and load balancing for certain systems.
    //
    // Three partition modes (same as KDTreePartitioner):
    //   1. Unweighted: edge_counts undefined, no SimulationConfig
    //   2. User-weighted: edge_counts set on MolecularInfo
    //   3. Auto-weighted: edge_counts undefined + SimulationConfig provided
    //      → builds graph at cutoff, computes edge_counts, stores edge_index
    SFCCurveType curve_type_;

public:
    explicit SFCPartitioner(SFCCurveType ct = SFCCurveType::Morton) : curve_type_(ct) { }

    // Modes 1 & 2: unweighted or user-provided weights
    PartitionMessagePassingInfo partition(const MolecularInfo &state,
                                          const DistEnvironment &env) override;

    // Mode 3: auto-compute edge weights via radius_graph_pbc (CUDA only).
    PartitionMessagePassingInfo partition(const MolecularInfo &state, const DistEnvironment &env,
                                          const SimulationConfig &config);
};

} // namespace dynamis_state
