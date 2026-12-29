"""Tests that SimulatorConfig.edge_weighted_partition is wired into SimState."""

import pytest
import torch

from dynamis.simulatorState import SimState
from dynamis_state.dist_graph_builder import rank_edge_weights
from dynamis_state.dynamis_state_impl import radius_graph_pbc_ex
from dynamis_state import (
    DistEnvironment,
    KDTreePartitioner,
    MolecularInfo,
    PartitionMessagePassingInfo,
    SFCCurveType,
    SFCPartitioner,
    SimpleSpatialPartitioner,
    SimulationConfig,
)


@pytest.fixture(scope="session", autouse=True)
def dist_init():
    """Override distributed conftest autouse fixture so unit tests run standalone."""
    yield


def _make_env(world_size: int = 1, rank: int = 0) -> DistEnvironment:
    env = DistEnvironment()
    env.local_rank = rank
    env.global_rank = rank
    env.world_size = world_size
    env.num_nodes = 1
    env.gpus_per_node = world_size
    return env


def _make_config(cutoff: float = 5.0, side: float = 40.0) -> SimulationConfig:
    cfg = SimulationConfig()
    cfg.cutoff = cutoff
    cfg.ghost_cutoff_buffer = 0.5
    cfg.cell = torch.eye(3, dtype=torch.float32) * side
    cfg.pbc = torch.tensor([True, True, True], dtype=torch.bool)
    cfg.max_num_neighbors = 0
    cfg.enforce_max_strictly = False
    return cfg


def _make_heterogeneous_mol(device: torch.device) -> MolecularInfo:
    """Two-region box: dense cluster in x < 10, sparse gas in x in [20, 38]."""
    g = torch.Generator().manual_seed(0)
    dense = torch.rand((64, 3), generator=g) * 6.0 + 1.0
    sparse = torch.rand((64, 3), generator=g) * torch.tensor([16.0, 36.0, 36.0]) + torch.tensor(
        [20.0, 2.0, 2.0]
    )
    pos = torch.cat([dense, sparse], dim=0).to(device=device, dtype=torch.float32)
    mol = MolecularInfo()
    mol.num_atoms = pos.shape[0]
    mol.atom_vertex_numbers = torch.arange(pos.shape[0], dtype=torch.long, device=device)
    mol.atom_positions = pos
    mol.atom_velocities = torch.zeros_like(pos)
    mol.atom_types = torch.ones(pos.shape[0], dtype=torch.int32, device=device)
    return mol


class _SpyPartitioner:
    """Records the overload SimState calls and whether it passed edge weights."""

    def __init__(self, inner=None):
        self._inner = inner if inner is not None else SFCPartitioner(SFCCurveType.Morton)
        self.calls: list[int] = []
        self.weighted: list[bool] = []

    def partition(self, molecular_system, dist_env, *args):
        self.calls.append(2 + len(args))
        self.weighted.append(molecular_system.edge_counts is not None)
        info = PartitionMessagePassingInfo()
        n = int(molecular_system.num_atoms)
        dev = molecular_system.atom_positions.device
        info.partition_id = torch.zeros(n, dtype=torch.long, device=dev)
        info.partition_indices = torch.arange(n, dtype=torch.long, device=dev)
        info.atom_counts = torch.tensor([n], dtype=torch.long, device=dev)
        info.send_offsets = torch.zeros(2, dtype=torch.long, device=dev)
        info.recv_offsets = torch.zeros(2, dtype=torch.long, device=dev)
        info.send_local_indices = torch.empty(0, dtype=torch.long, device=dev)
        info.recv_ghost_indices = torch.empty(0, dtype=torch.long, device=dev)
        return info

    def build_halo_maps(self, info, molecular_system, dist_env, sim_config):
        pass


def test_cpu_falls_back_to_two_arg_partition():
    mol = _make_heterogeneous_mol(torch.device("cpu"))
    spy = _SpyPartitioner()
    state = SimState(
        molecular_system=mol,
        partitioner=spy,
        simulation_config=_make_config(),
        distributed_environment=_make_env(),
        device=torch.device("cpu"),
        edge_weighted_partition=True,
    )
    assert spy.calls == [2]
    state.sync_and_repartition()
    assert spy.calls == [2, 2]


def test_simple_partitioner_uses_two_arg_even_when_enabled():
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    mol = _make_heterogeneous_mol(dev)
    spy = _SpyPartitioner(inner=SimpleSpatialPartitioner())
    state = SimState(
        molecular_system=mol,
        partitioner=spy,
        simulation_config=_make_config(),
        distributed_environment=_make_env(),
        device=dev,
        edge_weighted_partition=True,
    )
    assert spy.calls == [2]
    state.sync_and_repartition()
    assert spy.calls == [2, 2]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for edge weights")
def test_cuda_passes_edge_weights_only_when_enabled():
    dev = torch.device("cuda:0")
    mol = _make_heterogeneous_mol(dev)

    spy_on = _SpyPartitioner()
    state_on = SimState(
        molecular_system=mol,
        partitioner=spy_on,
        simulation_config=_make_config(),
        distributed_environment=_make_env(),
        device=dev,
        edge_weighted_partition=True,
    )
    state_on.sync_and_repartition()
    assert spy_on.calls == [2, 2]
    assert spy_on.weighted == [True, True]
    assert mol.edge_counts is None  # the shared system is not modified

    spy_off = _SpyPartitioner()
    state_off = SimState(
        molecular_system=mol,
        partitioner=spy_off,
        simulation_config=_make_config(),
        distributed_environment=_make_env(),
        device=dev,
        edge_weighted_partition=False,
    )
    state_off.sync_and_repartition()
    assert spy_off.calls == [2, 2]
    assert spy_off.weighted == [False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for edge weights")
@pytest.mark.parametrize("k, strict", [(0, False), (8, False), (8, True)])
@pytest.mark.parametrize("world_size", [1, 3])
def test_sliced_edge_weights_match_auto_weighted_partition(k, strict, world_size):
    """The rank slices sum to the weights of the partitioner's auto-weighted overload,
    so the partition is identical to the one it builds from the global graph."""
    dev = torch.device("cuda:0")
    mol = _make_heterogeneous_mol(dev)
    cfg = _make_config(cutoff=5.0, side=40.0)
    cfg.max_num_neighbors = k
    cfg.enforce_max_strictly = strict
    cfg.cell, cfg.pbc = cfg.cell.to(dev), cfg.pbc.to(dev)

    weights = sum(
        rank_edge_weights(mol.atom_positions, cfg.cell, cfg.pbc, 5.0, r, world_size, k, strict, k > 0)
        for r in range(world_size)
    ).long()
    # The overload's formula on the global graph.
    edge_index = radius_graph_pbc_ex(mol.atom_positions, cfg.cell, cfg.pbc, 5.0, k, strict, None, None)[0]
    expect_weights = torch.bincount(edge_index[1], minlength=mol.num_atoms)
    if k > 0:
        expect_weights += torch.bincount(edge_index[0], minlength=mol.num_atoms)
    assert torch.equal(weights, expect_weights)

    weighted = MolecularInfo()
    weighted.num_atoms = mol.num_atoms
    weighted.atom_vertex_numbers = mol.atom_vertex_numbers
    weighted.atom_positions = mol.atom_positions
    weighted.edge_counts = weights
    for partitioner in (SFCPartitioner(SFCCurveType.Morton), KDTreePartitioner()):
        env = _make_env(world_size=2, rank=0)
        expect = partitioner.partition(mol, env, cfg)
        got = partitioner.partition(weighted, env)
        assert torch.equal(got.partition_id, expect.partition_id)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Mode 3 edge weights")
@pytest.mark.parametrize(
    "partitioner_fn",
    [
        lambda: SFCPartitioner(SFCCurveType.Morton),
        lambda: KDTreePartitioner(),
    ],
)
def test_cuda_edge_weighted_partition_balances_heterogeneous_density(partitioner_fn, monkeypatch):
    # A stand-in 2-rank environment on one process: count the weights locally even
    # when this test runs inside a real process group (under torchrun).
    monkeypatch.setattr("dynamis.simulatorState.dist.is_initialized", lambda: False)
    dev = torch.device("cuda:0")
    mol = _make_heterogeneous_mol(dev)
    env = _make_env(world_size=2, rank=0)
    cfg = _make_config(cutoff=5.0, side=40.0)

    state_unweighted = SimState(
        molecular_system=mol,
        partitioner=partitioner_fn(),
        simulation_config=cfg,
        distributed_environment=env,
        device=dev,
        edge_weighted_partition=False,
    )
    counts_unweighted = state_unweighted.partition_info.atom_counts.cpu().tolist()
    assert counts_unweighted == [64, 64]

    state_weighted = SimState(
        molecular_system=mol,
        partitioner=partitioner_fn(),
        simulation_config=cfg,
        distributed_environment=env,
        device=dev,
        edge_weighted_partition=True,
    )
    counts_weighted = state_weighted.partition_info.atom_counts.cpu().tolist()
    # Dense cluster has far more edges per atom, so edge-weighted partitioning
    # assigns noticeably unequal atom counts to equalize edges across ranks.
    assert counts_weighted != [64, 64]
    assert sum(counts_weighted) == 128
