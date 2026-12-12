"""Small kernels of the fused UMA-s path: exact l=2 Wigner (wigner_l2), fused edge-degree embedding (ede_fused),
GPU tile packer (gpu_pack). Synthetic inputs, fp64 references; no model, no captured data."""
import pytest
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
sm100 = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
                           reason="needs an sm_100 GPU (kernels built for sm_100a)")


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


# ------------------------------------------------------------------------------------------------ l=2 Wigner
@cuda
def test_wigner_l2_matches_fairchem_einsum_fp64():
    from fairchem.core.models.uma.common.quaternion.wigner_d_custom_kernels import (
        CustomKernelModule, quaternion_to_wigner_d_l2_einsum)
    from dynamis_model.nnp.uma_fused.wigner_l2 import quaternion_to_wigner_d_l2_triton
    C_l2 = CustomKernelModule().C_l2.cuda()
    g = torch.Generator().manual_seed(0)
    q = torch.randn(5000, 4, generator=g, dtype=torch.float64)
    q = (q / q.norm(dim=1, keepdim=True)).cuda()
    dd = torch.randn(5000, 5, 5, generator=g, dtype=torch.float64).cuda()

    q64 = q.clone().requires_grad_(True)
    D64 = quaternion_to_wigner_d_l2_einsum(q64, C_l2.double())
    dq64, = torch.autograd.grad(D64, q64, dd)

    def run():
        q32 = q.float().clone().requires_grad_(True)
        D = quaternion_to_wigner_d_l2_triton(q32, C_l2)
        return D.detach(), torch.autograd.grad(D, q32, dd.float())[0]
    D, dq = run()
    assert D.dtype == torch.float32 and D.shape == (5000, 5, 5)
    assert (D.double() - D64).abs().max().item() < 2e-6        # exact fp32 (no TF32 GEMM): ~1e-7
    assert _rel(dq, dq64) < 1e-5
    # orthogonality of the l=2 block (real Wigner matrices)
    eye = torch.eye(5, device="cuda", dtype=torch.float64)
    assert (D.double() @ D.double().transpose(1, 2) - eye).abs().max().item() < 1e-5
    D2, dq2 = run()
    assert torch.equal(D, D2) and torch.equal(dq, dq2)


# ------------------------------------------------------------------------------------------------ EDE
def _fairchem_ede(x, radial, winv, tgt, rescale):
    r = radial.reshape(-1, 3, x.shape[2])
    e = torch.bmm(winv[:, :, [0, 2, 6]], r).to(x.dtype)
    return x.index_add(0, tgt, e / rescale)


@cuda
def test_edge_degree_embedding_matches_fairchem_fp64():
    from dynamis_model.nnp.uma_fused.ede_fused import edge_degree_scatter_fused
    g = torch.Generator().manual_seed(0)
    N, C = 500, 128
    tgt = torch.repeat_interleave(torch.arange(N), torch.randint(0, 40, (N,), generator=g)).cuda()
    E = tgt.numel()
    x = torch.randn(N, 9, C, generator=g).cuda()
    radial = torch.randn(E, 3 * C, generator=g).cuda()
    winv = torch.randn(E, 9, 9, generator=g).cuda()
    gy = torch.randn(N, 9, C, generator=g).cuda()
    rescale = 5.0

    def run():
        leaves = [t.clone().requires_grad_(True) for t in (x, radial, winv)]
        y = edge_degree_scatter_fused(leaves[0], leaves[1], leaves[2], tgt, 3, C, rescale)
        return [y.detach()] + list(torch.autograd.grad(y, leaves, gy))
    res = run()
    rl = [t.double().clone().requires_grad_(True) for t in (x, radial, winv)]
    yr = _fairchem_ede(rl[0], rl[1], rl[2], tgt, rescale)
    ref = [yr.detach()] + list(torch.autograd.grad(yr, rl, gy.double()))
    for name, a, b in zip(("y", "dx", "dradial", "dwinv"), res, ref):
        assert _rel(a, b) < 1e-5, name            # fp32 FMAs, no TF32: ~1e-7
    res2 = run()
    assert all(torch.equal(a, b) for a, b in zip(res, res2))


# ------------------------------------------------------------------------------------------------ GPU packer
def _check_packing(tgt, perm, slot, tnodes, counts, tile_cap, max_slots=7, virt=None, virt_base=None):
    """validity of a packing: every edge exactly once, <= 128 edges and <= max_slots segments per tile, slot /
    tile_nodes consistent, padding (-1) beyond the used tiles. A target with <= 128 edges is one whole segment in one
    tile; a target with more is cut into consecutive chunks of 128 edges (the last one shorter): its first chunk has
    the target's row in tile_nodes, continuation chunk v the virtual row virt_base + v (virt = [2, .]: vreal, vcnt)."""
    tgt, perm, slot, tnodes = tgt.cpu(), perm.cpu(), slot.cpu(), tnodes.cpu()
    T, nseg, over, bad, dmax, nvirt, nover, ntgt = counts.cpu().tolist()
    E = tgt.numel()
    assert over == 0 and bad == 0 and 0 < T <= tile_cap
    first = torch.ones(E, dtype=torch.bool)
    first[1:] = tgt[1:] != tgt[:-1]
    start = torch.nonzero(first).flatten()
    deg = torch.diff(torch.cat((start, torch.tensor([E]))))
    assert ntgt == start.numel() and dmax == int(deg.max()) and nover == int((deg > 128).sum())
    assert nvirt == int(((deg - 1) // 128).sum()) and nseg == ntgt + nvirt
    pos = torch.arange(E) - torch.repeat_interleave(start, deg)        # position of an edge in its target's run
    virt_base = E if virt_base is None else virt_base                  # pack_node_tiles_gpu: seg_cap (default E)
    real = perm[perm >= 0]
    assert real.numel() == E and torch.equal(real.sort().values, torch.arange(E))
    assert bool((perm[T * 128:] == -1).all()) and bool((tnodes[T:] == -1).all())
    p = perm[: T * 128].view(T, 128)
    s = slot[: T * 128].view(T, 128)
    rows_seen = set()
    for t in range(T):
        m = p[t] >= 0
        n = int(m.sum())
        assert bool(m[:n].all()) and not bool(m[n:].any()), "real edges first in a tile"
        e = p[t][:n]
        used = tnodes[t][tnodes[t] >= 0]
        assert used.numel() <= max_slots and bool((tnodes[t][used.numel():] == -1).all())
        for si, row in enumerate(used.tolist()):
            assert row not in rows_seen, "an output row is written by one tile slot only"
            rows_seen.add(row)
            es = e[s[t][:n] == si]                                      # the edges of this slot: one chunk
            node = int(tgt[es[0]])
            j = int(pos[es[0]]) // 128                                  # chunk number inside the target
            d = int(deg[torch.searchsorted(start, es[0], right=True) - 1])
            assert bool((tgt[es] == node).all()) and es.numel() == min(128, d - 128 * j)
            assert torch.equal(es.sort().values, int(es.min()) + torch.arange(es.numel())), "consecutive edges"
            assert int(pos[es.min()]) == 128 * j
            if j == 0:
                assert row == node
            else:
                v = row - virt_base
                assert 0 <= v < nvirt
                if virt is not None:
                    vreal, vcnt = virt[0].cpu(), virt[1].cpu()
                    assert int(vreal[v]) == node
                    # the continuation chunks of a target are consecutive virtual rows; the first one has the count
                    assert int(vcnt[v - (j - 1)]) == (d - 1) // 128 and (j == 1 or int(vcnt[v]) == 0)
    assert len(rows_seen) == nseg
    fill = E / (T * 128)
    return T, fill


@sm100
@pytest.mark.parametrize("seed,N,deg", [(0, 2000, (1, 60)), (1, 300, (60, 128)), (2, 5000, (0, 20)),
                                        (3, 400, (100, 300)), (4, 60, (129, 900)), (5, 3000, (1, 140))])
def test_gpu_pack_valid(seed, N, deg):
    from dynamis_model.nnp.uma_fused.gpu_pack import pack_node_tiles_gpu
    g = torch.Generator().manual_seed(seed)
    tgt = torch.repeat_interleave(torch.randperm(N, generator=g),
                                  torch.randint(deg[0], deg[1] + 1, (N,), generator=g)).cuda()
    tile_cap = tgt.numel() // 64 + 8
    out = pack_node_tiles_gpu(tgt, tile_cap, seg_cap=N, with_virt=True)
    T, fill = _check_packing(tgt, *out[:4], tile_cap, virt=out[4], virt_base=N)
    nseg = int(out[3][1])
    assert -(-tgt.numel() // 128) <= T <= nseg and T >= -(-nseg // 7)
    out2 = pack_node_tiles_gpu(tgt, tile_cap, seg_cap=N, with_virt=True)
    nv = int(out[3][5])
    assert all(torch.equal(a, b) for a, b in zip(out[:4], out2[:4]))
    assert torch.equal(out[4][:, :nv], out2[4][:, :nv])
    if deg[1] <= 128:     # no over-full target: the default call (seg_cap = E) gives the same tiles
        assert all(torch.equal(a, b) for a, b in zip(out[:4], pack_node_tiles_gpu(tgt, tile_cap)))


@sm100
def test_gpu_pack_flags_overflow_and_ungrouped_edges():
    from dynamis_model.nnp.uma_fused.gpu_pack import check_counts, pack_node_tiles_gpu
    tgt = torch.repeat_interleave(torch.arange(100), 50).cuda()
    *_, counts = pack_node_tiles_gpu(tgt, 10)       # needs 50 tiles (2 targets of 50 per tile)
    assert int(counts[2]) == 1
    with pytest.raises(OverflowError, match="tile capacity 10 exceeded"):
        check_counts(counts.tolist(), 10, 100)
    # a degree above the tile size is no error: 129 edges = one full tile chunk + one edge on a virtual row
    tgt = torch.repeat_interleave(torch.arange(10), torch.tensor([5] * 9 + [129])).cuda()
    *_, counts = pack_node_tiles_gpu(tgt, 100)
    assert counts.tolist() == [3, 11, 0, 0, 129, 1, 1, 10]     # tiles: 7 x 5 | 5 + 5 + 1 | 128
    check_counts(counts.tolist(), 100, 10)
    # edges not grouped by target: more target segments than nodes
    tgt = torch.arange(10).repeat(20).cuda()
    *_, counts = pack_node_tiles_gpu(tgt, 100, seg_cap=10)
    assert int(counts[3]) == 2 and int(counts[0]) == 0
    with pytest.raises(ValueError, match="200 target segments but the node capacity is 10"):
        check_counts(counts.tolist(), 100, 10)


@sm100
def test_virt_reduce_sums_the_chunks_of_a_target():
    """emulate K2's per-slot output rows (exact integer-valued floats) and reduce the virtual rows"""
    from dynamis_model.nnp.uma_fused.gpu_pack import pack_node_tiles_gpu, virt_reduce
    g = torch.Generator().manual_seed(0)
    N = 50
    deg = torch.randint(1, 120, (N,), generator=g)
    deg[[3, 17, 30, 44]] = torch.tensor([129, 256, 300, 1000])
    tgt = torch.repeat_interleave(torch.arange(N), deg).cuda()
    E = tgt.numel()
    val = torch.randint(-8, 9, (E, 9, 4), generator=g).float().cuda()
    tile_cap = E // 64 + 8
    perm, slot, tnodes, counts, virt = pack_node_tiles_gpu(tgt, tile_cap, seg_cap=N, with_virt=True)
    virt_cap = E // 128
    out = torch.full((N + virt_cap, 9, 4), float("nan"), device="cuda")    # virtual rows: uninitialised in the op
    out[:N] = 0
    T = int(counts[0])
    rows = torch.gather(tnodes[:T].long(), 1, slot[: T * 128].view(T, 128).long()).flatten()
    m = perm[: T * 128] >= 0
    partial = torch.zeros(N + virt_cap, 9, 4, device="cuda").index_add_(0, rows[m], val[perm[: T * 128][m]])
    used = torch.zeros(N + virt_cap, dtype=torch.bool, device="cuda")
    used[rows[m]] = True
    out[used] = partial[used]
    virt_reduce(out, virt, counts, N)
    ref = torch.zeros(N, 9, 4, device="cuda").index_add_(0, tgt, val)
    assert torch.equal(out[:N], ref)
    assert int(counts[5]) == 1 + 1 + 2 + 7
