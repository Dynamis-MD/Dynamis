"""build_halo_maps (per-rank graph) against the global algorithm it replaced.

The reference builds the full r+skin graph over all atoms and an [N, W] needed-by matrix,
as AbstractPartitioner::build_halo_maps used to. Every rank's CSR lists and interior mask
must match it exactly.
"""

import pytest
import torch

import dynamis_state.dynamis_state_impl as _impl
from dynamis_state import (
    DistEnvironment,
    KDTreePartitioner,
    MolecularInfo,
    SFCCurveType,
    SFCPartitioner,
    SimulationConfig,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

BOX = 45.0
CUTOFF, SKIN = 6.0, 0.5


TRICLINIC = [[BOX, 0.0, 0.0], [7.3, BOX - 1.9, 0.0], [-4.2, 5.9, BOX - 3.3]]


def _state(n: int, device, cell=None) -> MolecularInfo:
    g = torch.Generator().manual_seed(7)
    s = MolecularInfo()
    s.num_atoms = n
    s.atom_vertex_numbers = torch.arange(n, device=device)
    # Some atoms outside [0, BOX): positions are never wrapped during a run.
    cell = torch.eye(3) * BOX if cell is None else torch.tensor(cell)
    s.atom_positions = ((torch.rand(n, 3, generator=g) * 1.2 - 0.1) @ cell).to(device)
    s.atom_velocities = torch.zeros(n, 3, device=device)
    s.atom_types = torch.ones(n, dtype=torch.long, device=device)
    return s


def _env(rank: int, world_size: int) -> DistEnvironment:
    env = DistEnvironment()
    env.global_rank, env.local_rank, env.world_size = rank, rank, world_size
    env.num_nodes, env.gpus_per_node = 1, world_size
    return env


def _config(device, cell=None) -> SimulationConfig:
    c = SimulationConfig()
    c.cutoff, c.ghost_cutoff_buffer = CUTOFF, SKIN
    c.cell = (torch.eye(3) * BOX if cell is None else torch.tensor(cell)).to(device)
    c.pbc = torch.tensor([True, True, True], device=device)
    return c


def _reference(pid, pos, cfg, R, W):
    N = pos.shape[0]
    edges = _impl.radius_graph_pbc_ex(
        pos.float(), cfg.cell.float(), cfg.pbc, CUTOFF + SKIN, 0, False, None, None
    )[0]
    src, dst = edges[0], edges[1]
    needed = torch.zeros(N, W, dtype=torch.bool, device=pos.device)
    needed[torch.arange(N, device=pos.device), pid] = True
    needed[src, pid[dst]] = True
    mine = torch.nonzero(pid == R).squeeze(-1)

    rows = needed[mine].clone()
    rows[:, R] = False
    pairs = torch.nonzero(rows)
    order = torch.argsort(pairs[:, 1], stable=True)
    send_idx = pairs[order, 0]
    send_off = torch.zeros(W + 1, dtype=torch.long, device=pos.device)
    send_off[1:] = torch.bincount(pairs[:, 1], minlength=W).cumsum(0)

    need = needed[:, R] & (pid != R)
    recv = torch.nonzero(need).squeeze(-1)
    recv_off = torch.zeros(W + 1, dtype=torch.long, device=pos.device)
    recv_off[1:] = torch.bincount(pid[recv], minlength=W).cumsum(0)

    has_ghost = torch.zeros(N, dtype=torch.bool, device=pos.device)
    b = (pid[dst] == R) & (pid[src] != R)
    has_ghost[dst[b]] = True
    return send_off, send_idx, recv_off, ~has_ghost[mine]


@requires_cuda
@pytest.mark.parametrize("cell", [None, TRICLINIC], ids=["cubic", "triclinic"])
@pytest.mark.parametrize("W", [2, 4, 7, 16])
@pytest.mark.parametrize(
    "make", [lambda: SFCPartitioner(SFCCurveType.Morton), KDTreePartitioner], ids=["sfc", "kdtree"]
)
def test_matches_global_algorithm(W, make, cell):
    device = torch.device("cuda")
    state, cfg = _state(6000, device, cell), _config(device, cell)
    for R in range(W):
        env = _env(R, W)
        p = make()
        info = p.partition(state, env)
        p.build_halo_maps(info, state, env, cfg)
        pid = info.partition_id.to(device).long()
        send_off, send_idx, recv_off, interior = _reference(pid, state.atom_positions, cfg, R, W)

        assert torch.equal(info.send_offsets, send_off), R
        assert torch.equal(info.send_local_indices, send_idx), R
        assert torch.equal(info.recv_offsets, recv_off), R
        n_local = int((pid == R).sum())
        n_recv = int(recv_off[-1])
        assert torch.equal(
            info.recv_ghost_indices, torch.arange(n_local, n_local + n_recv, device=device)
        ), R
        assert torch.equal(info.interior_mask, interior), R
        row = (send_off[1:] - send_off[:-1]).cpu()
        row[R] = n_local
        assert torch.equal(info.global_send_recv_matrix[R].cpu().long(), row), R
