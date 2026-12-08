"""Rank capacities (speed-aware partitioning): SFCPartitioner splits the total weight in proportion to
set_rank_capacity(); equal capacities give the usual partition bit for bit."""

import pytest
import torch

from dynamis_state import (
    DistEnvironment,
    KDTreePartitioner,
    MolecularInfo,
    SFCCurveType,
    SFCPartitioner,
    SimpleSpatialPartitioner,
)


def _state(n, device, seed=0, weights=False):
    g = torch.Generator().manual_seed(seed)
    s = MolecularInfo()
    s.num_atoms = n
    s.atom_vertex_numbers = torch.arange(n, dtype=torch.long, device=device)
    s.atom_positions = (torch.rand(n, 3, generator=g) * 20.0).to(device)
    s.atom_velocities = torch.zeros(n, 3, device=device)
    if weights:
        s.edge_counts = torch.randint(20, 120, (n,), generator=g).to(device)
    return s


def _env(world_size, rank=0):
    e = DistEnvironment()
    e.global_rank = rank
    e.world_size = world_size
    e.gpus_per_node = world_size
    e.num_nodes = 1
    e.local_rank = rank
    return e


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return torch.device(request.param)


@pytest.mark.parametrize("weights", [False, True])
@pytest.mark.parametrize("curve", [SFCCurveType.Morton, SFCCurveType.Hilbert])
def test_equal_capacity_is_identical(device, weights, curve):
    st, env = _state(20000, device, weights=weights), _env(6)
    ref = SFCPartitioner(curve).partition(st, env).partition_id
    p = SFCPartitioner(curve)
    p.set_rank_capacity([2.5] * 6)
    assert p.rank_capacity() == [2.5] * 6
    assert torch.equal(p.partition(st, env).partition_id, ref)


@pytest.mark.parametrize("weights", [False, True])
def test_shares_follow_capacity(device, weights):
    W, cap = 4, [1.0, 2.0, 0.5, 1.5]
    st = _state(40000, device, weights=weights)
    p = SFCPartitioner(SFCCurveType.Hilbert)
    p.set_rank_capacity(cap)
    labels = p.partition(st, _env(W)).partition_id.cpu()
    w = st.edge_counts.cpu() if weights else torch.ones(st.num_atoms, dtype=torch.long)
    per_rank = torch.zeros(W, dtype=torch.long).index_add_(0, labels, w).double()
    target = torch.tensor(cap, dtype=torch.float64) / sum(cap) * float(w.sum())
    # every cut is placed within one atom of its exact position
    assert (per_rank - target).abs().max() <= 2 * float(w.max())


def test_cpu_matches_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    cap = [1.0, 0.9, 1.1, 1.3, 0.7]
    out = []
    for dev in ("cpu", "cuda"):
        st = _state(5000, torch.device(dev), seed=3, weights=True)
        p = SFCPartitioner(SFCCurveType.Morton)
        p.set_rank_capacity(cap)
        out.append(p.partition(st, _env(5)).partition_id.cpu())
    assert torch.equal(out[0], out[1])


def test_local_atoms_consistent_across_ranks(device):
    """Every rank computes the whole partition: with capacities each atom still has exactly one owner."""
    W, cap = 4, [1.3, 0.8, 1.0, 0.9]
    st = _state(12000, device, weights=True)
    owned = []
    for r in range(W):
        p = SFCPartitioner(SFCCurveType.Morton)
        p.set_rank_capacity(cap)
        owned.append(p.partition(st, _env(W, r)).partition_indices.cpu())
    allv = torch.cat(owned).sort().values
    assert torch.equal(allv, torch.arange(st.num_atoms))


def test_invalid_and_unsupported(device):
    p = SFCPartitioner()
    with pytest.raises(Exception):
        p.set_rank_capacity([1.0, 0.0])
    p.set_rank_capacity([1.0, 2.0, 3.0])
    with pytest.raises(Exception):  # wrong length for W = 4
        p.partition(_state(100, device), _env(4))
    for cls in (KDTreePartitioner, SimpleSpatialPartitioner):
        q = cls()
        q.set_rank_capacity([1.0, 2.0])
        with pytest.raises(Exception):
            q.partition(_state(100, device), _env(2))
        q.set_rank_capacity([1.0, 1.0])  # uniform: accepted
        q.partition(_state(100, device), _env(2))
