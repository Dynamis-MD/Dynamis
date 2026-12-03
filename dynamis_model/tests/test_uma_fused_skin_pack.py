"""Per-call overhead pieces of the fused UMA path, on a synthetic periodic box:

* SkinNeighborList (UMAModel(skin=...)): the real edges of the padded skin list == radius_graph_pbc_cuda at the exact
  cutoff after random moves + wraps, edges grouped by target, padding = self loops at PAD_CELLS.
* chunked greedy tile packer (gpu_pack.PACK_CHUNK): every edge packed exactly once, into a slot of its
  own target node, for every chunk size.
Needs an sm_100 GPU (gpu_pack builds its CUDA helper with nvcc on first use).
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an sm_100 GPU",
)

RC = 6.0


def _box(n=3000, L=30.0, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = (torch.rand(n, 3, generator=g) * L).cuda()
    cell = (torch.eye(3) * L)[None].cuda()
    pbc = torch.tensor([[True, True, True]], device="cuda")
    return pos, cell, pbc


def _exact(pos, cell, pbc):
    from dynamis_state import radius_graph_pbc_cuda

    data = type("D", (object,), {"pos": pos, "cell": cell, "natoms": [pos.shape[0]], "pbc": pbc})()
    ei, off, _ = radius_graph_pbc_cuda(data=data, radius=RC, max_num_neighbors_threshold=0,
                                       enforce_max_neighbors_strictly=False)
    return ei, off


def _as_set(ei, off):
    return {(a, b, tuple(o)) for a, b, o in zip(ei[0].tolist(), ei[1].tolist(), off.round().long().tolist())}


def test_skin_neighbor_list_matches_exact_graph():
    from dynamis_model.nnp.uma_fused.dynamis_fused import SkinNeighborList
    from dynamis_model.nnp.uma_fused.graphed_predict import PAD_CELLS

    pos, cell, pbc = _box()
    L = cell[0].diagonal()
    nl = SkinNeighborList(RC, 0.5, 1.01)
    g = torch.Generator(device="cpu").manual_seed(1)
    for _ in range(8):
        ei_p, off_p, E_cap, E = nl(pos, cell, pbc)
        assert ei_p.shape[1] == E_cap
        t = ei_p[1]
        assert int((t[1:] != t[:-1]).sum()) + 1 == int(t.unique().numel())     # grouped by target
        real = off_p[:, 0] != PAD_CELLS
        pad_loop = (~real) & (ei_p[0] == ei_p[1]) & (off_p == PAD_CELLS).all(1)
        assert bool((real | pad_loop).all()) and int(real.sum()) == E
        diff = _as_set(ei_p[:, real], off_p[real]) ^ _as_set(*_exact(pos, cell, pbc))
        assert len(diff) <= 2, diff          # only fp32 ties exactly at the cutoff may differ
        pos = torch.remainder(pos + (torch.rand(pos.shape, generator=g).cuda() - 0.5) * 0.24, L)
    assert nl.stats["builds"] >= 2          # moves of up to 0.12 A per step exceed skin / 2 within 8 steps


@pytest.mark.parametrize("chunk", [128, 1024])
def test_chunked_tile_packer_is_valid(chunk):
    import dynamis_model.nnp.uma_fused.gpu_pack as GP

    pos, cell, pbc = _box(L=40.0)          # ~40 neighbours per atom (CH4-like density)
    ei, _ = _exact(pos, cell, pbc)
    tgt, N, E = ei[1], pos.shape[0], ei.shape[1]
    old = GP.PACK_CHUNK
    try:
        GP.PACK_CHUNK = chunk
        perm, slot, tn, counts = GP.pack_node_tiles_gpu(tgt, 2 * N + 1, seg_cap=N)
    finally:
        GP.PACK_CHUNK = old
    T = int(counts[0])
    assert int(counts[2]) == 0 and int(counts[3]) == 0      # no tile overflow / bad degree
    p = perm[: T * 128]
    real = p[p >= 0]
    assert torch.equal(torch.sort(real)[0], torch.arange(E, device=p.device))   # each edge exactly once
    pt = p.view(T, 128)
    node = torch.gather(tn[:T].long(), 1, slot[: T * 128].view(T, 128).long())
    m = pt >= 0
    assert bool((tgt[pt[m]] == node[m]).all())                                 # slot node == edge target
