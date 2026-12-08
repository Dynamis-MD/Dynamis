# Claude_README: SFCPartitioner per-rank capacities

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
