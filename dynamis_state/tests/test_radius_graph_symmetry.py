"""The radius graph built per "rank" (targets = that rank's atoms, sources = all atoms) must
be exactly symmetric: edge (j -> i, shift n) exists iff edge (i -> j, shift -n) does.

build_halo_maps derives a rank's send list and its receive list from its own edges, so a pair
that is an edge on one rank only makes sender and receiver disagree on the halo size. Pairs
across a periodic boundary at the cutoff to the last float32 bit are the hard case: the two
ranks see the pair through different images.
"""

import pytest
import torch

import dynamis_state.dynamis_state_impl as _impl

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

CUTOFF = 6.5
CUBIC = [[152.0, 0.0, 0.0], [0.0, 152.0, 0.0], [0.0, 0.0, 152.0]]
TRICLINIC = [[97.3, 0.0, 0.0], [11.7, 88.1, 0.0], [-6.4, 9.9, 101.9]]
SMALL = [[9.1, 0.0, 0.0], [0.0, 10.3, 0.0], [0.0, 0.0, 8.7]]  # < 2 * CUTOFF: several images


def _positions(cell: torch.Tensor, n_pairs: int, n_random: int, seed: int) -> torch.Tensor:
    """Pairs (a, b) with b = a + u * d - (cell vector), d within a few float32 ulp of the
    cutoff, so each pair interacts through a nonzero image; plus random atoms."""
    g = torch.Generator().manual_seed(seed)
    c = cell.double()
    a = torch.rand(n_pairs, 3, generator=g, dtype=torch.float64) @ c
    u = torch.randn(n_pairs, 3, generator=g, dtype=torch.float64)
    u = u / u.norm(dim=1, keepdim=True)
    ulp = torch.randint(-4, 5, (n_pairs, 1), generator=g).double() * 2.0**-21  # ulp(6.5) = 2^-21
    image = c[torch.randint(0, 3, (n_pairs,), generator=g)]
    sign = torch.randint(0, 2, (n_pairs, 1), generator=g).double() * 2 - 1
    b = a + u * (CUTOFF + ulp) - sign * image
    rand = (torch.rand(n_random, 3, generator=g, dtype=torch.float64) * 1.2 - 0.1) @ c
    # Interleave so the two atoms of a pair usually land on different "ranks".
    pos = torch.cat([torch.stack([a, b], dim=1).reshape(-1, 3), rand])
    return pos[torch.randperm(pos.shape[0], generator=g)].float()


def _union_graph(pos, cell, pbc, world_size):
    """Edges of all ranks, each built with targets = that rank's atoms."""
    n = pos.shape[0]
    owner = torch.arange(n, device=pos.device) % world_size
    edges, shifts = [], []
    for rank in range(world_size):
        mine = torch.nonzero(owner == rank).squeeze(-1)
        out = _impl.radius_graph_pbc_ex(pos, cell, pbc, CUTOFF, 0, False, mine)
        assert out[3].shape[0] == mine.shape[0]
        assert int(out[3].sum()) == out[0].shape[1]
        assert bool((owner[out[0][1]] == rank).all())
        edges.append(out[0])
        shifts.append(out[1])
    return torch.cat(edges, dim=1), torch.cat(shifts, dim=0)


def _keys(src, dst, shift, n):
    s = shift.round().long() + 8  # image shifts are small integers
    assert bool(((s >= 0) & (s < 16)).all())
    return ((src * n + dst) * 16 + s[:, 0]) * 256 + s[:, 1] * 16 + s[:, 2]


@requires_cuda
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(
    "cell_rows,n_pairs,n_random",
    [(CUBIC, 20000, 20000), (TRICLINIC, 20000, 20000), (SMALL, 300, 100)],
    ids=["cubic", "triclinic", "small"],
)
def test_per_rank_graph_is_symmetric(cell_rows, n_pairs, n_random, world_size):
    device = torch.device("cuda")
    cell = torch.tensor(cell_rows, device=device)
    pbc = torch.tensor([True, True, True], device=device)
    n_near = 0
    for seed in range(5):
        pos = _positions(cell.cpu(), n_pairs, n_random, seed).to(device)
        n = pos.shape[0]
        edge_index, shift = _union_graph(pos, cell, pbc, world_size)
        src, dst = edge_index[0], edge_index[1]

        forward = _keys(src, dst, shift, n)
        backward = _keys(dst, src, -shift, n)
        assert forward.unique().shape[0] == forward.shape[0], "duplicate edges"
        missing = ~torch.isin(backward, forward)
        assert not bool(missing.any()), (
            f"seed {seed}: {int(missing.sum())} edges without their reverse, e.g. "
            f"{src[missing][:5].tolist()} -> {dst[missing][:5].tolist()}"
        )

        # The union equals the graph built in one call with all atoms as targets.
        full = _impl.radius_graph_pbc_ex(pos, cell, pbc, CUTOFF, 0, False, None)
        assert torch.equal(forward.sort().values, _keys(full[0][0], full[0][1], full[1], n).sort().values)

        d = (pos[src].double() + shift.double() @ cell.double() - pos[dst].double()).norm(dim=1)
        assert float((d - CUTOFF).max()) < 1e-3
        n_near += int(((d - CUTOFF).abs() < 2e-5).sum())
    # The test is only meaningful if it has many pairs at the cutoff.
    assert n_near > n_pairs
