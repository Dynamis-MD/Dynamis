"""Fused UMA-s edge block (``edge_block.FusedEdgeBlock.op``: radial fold, cap mode) vs the fp64 reference.

Synthetic weights and graphs (no captured data, no model download). Covers forward + backward against autograd of
``reference.edge_block_reference`` in fp64, bitwise reproducibility, a neighbour-list change within capacity (with and
without a topology epoch), capacity growth, rows that are no edge's target, and targets with more than 128 edges
(several tiles per target: static, appearing at a neighbour-list change, and under an outer CUDA graph).
Needs an sm_100 GPU.
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="fused UMA-s kernels need an sm_100 GPU")

C = H = 128


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def _weights(seed):
    from dynamis_model.nnp.uma_fused.reference import EdgeBlockWeights
    g = torch.Generator().manual_seed(seed)

    def mat(o, i, s=1.0):
        return (torch.randn(o, i, generator=g, dtype=torch.float64) * s / i ** 0.5)
    def so2(o, i):
        # SO(2) m-block weight [[Wa, -Wb], [Wb, Wa]] (real / imaginary parts), as fairchem's _w_block
        a, b = mat(o // 2, i // 2, 0.5 ** 0.5), mat(o // 2, i // 2, 0.5 ** 0.5)
        return torch.cat((torch.cat((a, -b), 1), torch.cat((b, a), 1)), 0)
    w = EdgeBlockWeights(W0=mat(5 * H, 6 * C), b0=0.1 * torch.randn(5 * H, generator=g, dtype=torch.float64),
                         W1=so2(4 * H, 8 * C), W2=so2(2 * H, 4 * C),
                         V0=mat(3 * C, 3 * H), c0=0.1 * torch.randn(3 * C, generator=g, dtype=torch.float64),
                         V1=so2(4 * C, 4 * H), V2=so2(2 * C, 2 * H), H=H, C=C)
    W_last = mat(1536, 128)
    b_last = 0.1 * torch.randn(1536, generator=g, dtype=torch.float64)
    return w, W_last, b_last


def _blockdiag_rot(E, g):
    """random block-diagonal orthogonal [E, 9, 9] (l = 0, 1, 2 blocks), like a real Wigner D"""
    D = torch.zeros(E, 9, 9, dtype=torch.float64)
    D[:, 0, 0] = 1.0
    for lo, n in ((1, 3), (4, 5)):
        q, _ = torch.linalg.qr(torch.randn(E, n, n, generator=g, dtype=torch.float64))
        D[:, lo:lo + n, lo:lo + n] = q
    return D


def _graph(seed, N, n_tgt, deg=(8, 60), dev="cuda"):
    """edges grouped by target (sorted), targets = a random subset of n_tgt of the N rows (the others: zero rows)"""
    g = torch.Generator().manual_seed(seed)
    tg = torch.randperm(N, generator=g)[:n_tgt].sort().values
    d = torch.randint(deg[0], deg[1] + 1, (n_tgt,), generator=g)
    tgt = torch.repeat_interleave(tg, d)
    E = tgt.numel()
    src = torch.randint(0, N, (E,), generator=g)
    D = _blockdiag_rot(E, g)
    env = torch.rand(E, 1, 1, generator=g, dtype=torch.float64)
    Dinv = env * D.transpose(1, 2)
    x = torch.randn(N, 9, C, generator=g, dtype=torch.float64)
    h = torch.randn(E, 128, generator=g, dtype=torch.float64)
    dout = torch.randn(N, 9, C, generator=g, dtype=torch.float64)
    ei = torch.stack((src, tgt)).to(dev)
    f32 = lambda t: t.float().to(dev)  # noqa: E731
    return dict(ei=ei, x=f32(x), D=f32(D), Dinv=f32(Dinv), h=f32(h), dout=f32(dout), N=N, E=E, tgt=tgt.to(dev))


def _run_op(blk, gr):
    leaves = [gr[k].clone().requires_grad_(True) for k in ("x", "D", "Dinv", "h")]
    out = blk.op(leaves[0], gr["ei"], leaves[1], leaves[2], leaves[3])
    grads = torch.autograd.grad(out, leaves, gr["dout"])
    return [out.detach().clone()] + [t.clone() for t in grads]


def _reference(w64, W_last, b_last, gr):
    from dynamis_model.nnp.uma_fused.reference import edge_block_reference
    dev = gr["x"].device
    w = w64.to(device=dev)
    leaves = [gr[k].double().clone().requires_grad_(True) for k in ("x", "D", "Dinv", "h")]
    radial = leaves[3] @ W_last.to(dev).T + b_last.to(dev)
    out = edge_block_reference(leaves[0], gr["ei"], leaves[1], leaves[2], radial, w)
    grads = torch.autograd.grad(out, leaves, gr["dout"].double())
    return [out.detach()] + list(grads)


@pytest.fixture(scope="module")
def block():
    from dynamis_model.nnp.uma_fused.edge_block import FusedEdgeBlock, set_topology_epoch
    w, W_last, b_last = _weights(0)
    blk = FusedEdgeBlock(w.to(dtype=torch.float32), W_last.float(), b_last.float(), "cuda")
    set_topology_epoch(None)
    yield blk, w, W_last, b_last
    set_topology_epoch(None)


NAMES = ("out", "dx", "dD", "dDinv", "dh")
# measured (synthetic weights, FP16 operands / fp32 accumulation): out ~3e-4, dx ~5e-4, dD ~4e-4, dDinv ~3e-4,
# dh ~6e-4 relative to fp64
TOL = dict(out=2e-3, dx=3e-3, dD=3e-3, dDinv=3e-3, dh=3e-3)


def _check_vs_reference(blk, w, W_last, b_last, gr, res=None):
    res = _run_op(blk, gr) if res is None else res
    ref = _reference(w, W_last, b_last, gr)
    # dD / dDinv: only the block-diagonal (l = 0, 1, 2) entries exist in a Wigner matrix; the op writes zeros
    # elsewhere, the dense fp64 reference has nonzero off-block gradients
    bd = torch.zeros(9, 9, dtype=torch.bool, device=res[0].device)
    for lo, hi in ((0, 1), (1, 4), (4, 9)):
        bd[lo:hi, lo:hi] = True
    for i in (2, 3):
        assert torch.count_nonzero(res[i].view(-1, 9, 9)[:, ~bd]) == 0
        ref[i] = ref[i].view(-1, 9, 9) * bd
    errs = {n: _rel(a, b) for n, a, b in zip(NAMES, res, ref)}
    for n in NAMES:
        assert errs[n] < TOL[n], errs
    # rows of x that are no edge's target get zero messages
    is_tgt = torch.zeros(gr["N"], dtype=torch.bool, device=res[0].device)
    is_tgt[gr["tgt"]] = True
    assert torch.count_nonzero(res[0][~is_tgt]) == 0
    return res, errs


def test_op_matches_fp64_reference_and_is_bitwise_repeatable(block):
    blk, w, W_last, b_last = block
    gr = _graph(1, N=700, n_tgt=600)
    res, errs = _check_vs_reference(blk, w, W_last, b_last, gr)
    print("rel errors vs fp64:", {k: f"{v:.2e}" for k, v in errs.items()})
    res2 = _run_op(blk, gr)
    for n, a, b in zip(NAMES, res, res2):
        assert torch.equal(a, b), f"{n} not bitwise reproducible"


def test_neighbour_list_change_within_capacity(block):
    """a new neighbour list (fewer edges, other targets) is re-packed in place: no new capacity / generation"""
    from dynamis_model.nnp.uma_fused import edge_block as eb
    from dynamis_model.nnp.uma_fused.edge_block import set_topology_epoch
    blk, w, W_last, b_last = block
    dev = torch.device("cuda")
    _check_vs_reference(blk, w, W_last, b_last, _graph(1, N=700, n_tgt=600))
    gen = eb._CAP[dev]["gen"]
    epoch = iter(range(1, 100))

    def new_topology():
        set_topology_epoch(next(epoch))

    try:
        # epoch-declared topology (the MD driver's path: no identity / content check)
        new_topology()
        gr2 = _graph(2, N=650, n_tgt=500, deg=(5, 50))
        _check_vs_reference(blk, w, W_last, b_last, gr2)
        new_topology()
        gr3 = _graph(3, N=700, n_tgt=550, deg=(5, 55))
        _check_vs_reference(blk, w, W_last, b_last, gr3)
        assert eb._CAP[dev]["gen"] == gen, "capacity re-allocated for a list that fits"
    finally:
        set_topology_epoch(None)
    # back to identity-based detection: a fresh edge_index tensor is re-packed
    _check_vs_reference(blk, w, W_last, b_last, _graph(4, N=700, n_tgt=600, deg=(8, 50)))
    assert eb._CAP[dev]["gen"] == gen


def test_capacity_growth(block):
    """more edges / nodes than the capacity -> re-allocation (new generation), results still exact"""
    from dynamis_model.nnp.uma_fused import edge_block as eb
    blk, w, W_last, b_last = block
    dev = torch.device("cuda")
    _check_vs_reference(blk, w, W_last, b_last, _graph(1, N=700, n_tgt=600))
    cs = eb._CAP[dev]
    gen, E_cap, N_cap = cs["gen"], cs["E_cap"], cs["N_cap"]
    gr = _graph(5, N=N_cap + 200, n_tgt=N_cap + 100, deg=(30, 90))
    assert gr["E"] > E_cap
    _check_vs_reference(blk, w, W_last, b_last, gr)
    cs = eb._CAP[dev]
    assert cs["gen"] == gen + 1 and cs["E_cap"] > E_cap and cs["N_cap"] > N_cap
    # and back down to a small list: stays at the grown capacity
    _check_vs_reference(blk, w, W_last, b_last, _graph(1, N=700, n_tgt=600))
    assert eb._CAP[dev]["gen"] == gen + 1


def _graph_degrees(seed, N, degs, dev="cuda"):
    """like _graph, with the degree of every target given (targets = the first len(degs) rows)"""
    g = torch.Generator().manual_seed(seed)
    d = torch.as_tensor(degs)
    tgt = torch.repeat_interleave(torch.arange(d.numel()), d)
    E = tgt.numel()
    src = torch.randint(0, N, (E,), generator=g)
    D = _blockdiag_rot(E, g)
    Dinv = torch.rand(E, 1, 1, generator=g, dtype=torch.float64) * D.transpose(1, 2)
    x = torch.randn(N, 9, C, generator=g, dtype=torch.float64)
    h = torch.randn(E, 128, generator=g, dtype=torch.float64)
    dout = torch.randn(N, 9, C, generator=g, dtype=torch.float64)
    f32 = lambda t: t.float().to(dev)  # noqa: E731
    return dict(ei=torch.stack((src, tgt)).to(dev), x=f32(x), D=f32(D), Dinv=f32(Dinv), h=f32(h), dout=f32(dout),
                N=N, E=E, tgt=tgt.to(dev))


def test_degree_above_tile_size(block):
    """targets with more than 128 edges span several tiles (issue #187): same accuracy as below the tile size,
    bitwise repeatable, no error from the capacity check"""
    from dynamis_model.nnp.uma_fused import edge_block as eb
    blk, w, W_last, b_last = block
    dev = torch.device("cuda")
    # every target above the tile size, up to 3 tiles per target
    gr = _graph(6, N=300, n_tgt=200, deg=(129, 300))
    res, errs = _check_vs_reference(blk, w, W_last, b_last, gr)
    print("all targets 129..300, rel errors vs fp64:", {k: f"{v:.2e}" for k, v in errs.items()})
    eb._cap_check(eb._CAP[dev])            # the lazy check of this list: no error
    c = eb._CAP[dev]["topo"].d["counts"].tolist()
    deg = torch.bincount(gr["tgt"])
    deg = deg[deg > 0]
    assert c[2] == 0 and c[3] == 0 and c[4] == int(deg.max()) and c[6] == 200
    assert c[5] == int(((deg - 1) // 128).sum()) and c[1] == 200 + c[5]
    for n, a, b in zip(NAMES, res, _run_op(blk, gr)):
        assert torch.equal(a, b), f"{n} not bitwise reproducible"
    # a few crowded targets among normal ones: exact multiples of the tile size, one edge more, many tiles
    g = torch.Generator().manual_seed(7)
    degs = torch.randint(20, 100, (500,), generator=g)
    degs[torch.randperm(500, generator=g)[:8]] = torch.tensor([128, 129, 130, 255, 256, 257, 300, 700])
    gr = _graph_degrees(7, 600, degs)
    res, errs = _check_vs_reference(blk, w, W_last, b_last, gr)
    print("8 crowded targets (up to 700), rel errors vs fp64:", {k: f"{v:.2e}" for k, v in errs.items()})
    eb._cap_check(eb._CAP[dev])
    c = eb._CAP[dev]["topo"].d["counts"].tolist()
    assert c[4] == 700 and c[6] == 7 and c[5] == 1 + 1 + 1 + 1 + 2 + 2 + 5
    for n, a, b in zip(NAMES, res, _run_op(blk, gr)):
        assert torch.equal(a, b), f"{n} not bitwise reproducible"


def test_degree_grows_past_tile_size_within_capacity(block):
    """MD case of issue #187: a neighbour-list change takes targets from <= 128 to > 128 edges. The list is re-packed
    in place (same capacity generation, same captured graphs), the results match the reference, and the first list
    is reproduced bitwise afterwards"""
    from dynamis_model.nnp.uma_fused import edge_block as eb
    from dynamis_model.nnp.uma_fused.edge_block import set_topology_epoch
    blk, w, W_last, b_last = block
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(8)
    degs = torch.randint(90, 129, (400,), generator=g)      # near the tile size, none above
    degs[:4] = 128
    try:
        set_topology_epoch(1001)
        gr_a = _graph_degrees(8, 500, degs)
        res_a, _ = _check_vs_reference(blk, w, W_last, b_last, gr_a)
        cs = eb._CAP[dev]
        gen = cs["gen"]
        assert cs["topo"].d["counts"].tolist()[4:7] == [128, 0, 0]
        # a few more neighbours for 40 atoms, two of them far above (within the edge capacity: +2 %)
        degs_b = degs.clone()
        degs_b[:40] += torch.randint(1, 12, (40,), generator=g)
        degs_b[40] = 190
        degs_b[41] = 262
        gr_b = _graph_degrees(9, 500, degs_b)
        assert gr_b["E"] <= cs["E_cap"] and int(degs_b.max()) > 128
        set_topology_epoch(1002)
        _, errs = _check_vs_reference(blk, w, W_last, b_last, gr_b)
        print("after the change, rel errors vs fp64:", {k: f"{v:.2e}" for k, v in errs.items()})
        eb._cap_check(cs)                                   # no error for this list
        c = cs["topo"].d["counts"].tolist()
        assert eb._CAP[dev] is cs and cs["gen"] == gen, "capacity re-allocated for a list that fits"
        assert c[4] == int(degs_b.max()) and c[6] == int((degs_b > 128).sum()) and c[5] > 0
        set_topology_epoch(1003)
        for n, a, b in zip(NAMES, res_a, _run_op(blk, gr_a)):
            assert torch.equal(a, b), f"{n}: first list not reproduced bitwise after the change"
        assert cs["gen"] == gen
    finally:
        set_topology_epoch(None)


def test_degree_change_inside_outer_graph(block):
    """cap mode inside an outer CUDA graph (as graphed_predict captures the op): the graph is captured on a list with
    all degrees <= 128 and replayed after an in-place re-pack of a list with degrees > 128 (no re-capture)"""
    from dynamis_model.nnp.uma_fused import edge_block as eb
    from dynamis_model.nnp.uma_fused.edge_block import set_topology_epoch
    blk, w, W_last, b_last = block
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(10)
    degs = torch.randint(90, 129, (400,), generator=g)
    degs_b = degs.clone()
    degs_b[:30] += torch.randint(1, 150, (30,), generator=g)
    gr_a = _graph_degrees(10, 500, degs)
    gr_b = _graph_degrees(11, 500, degs_b)
    E_cap = int(max(gr_a["E"], gr_b["E"]))

    def padded(gr):     # fixed shapes for the outer graph: zero-contribution edges (Dinv = 0) on the rows 400..499
        P = E_cap + 16 - gr["E"]
        out = dict(gr)
        pad_t = 400 + torch.arange(P, device=dev) * 100 // P
        assert int(torch.bincount(pad_t).max()) <= 128
        out["ei"] = torch.cat((gr["ei"], torch.stack((pad_t, pad_t)).to(gr["ei"].dtype)), 1)
        for k in ("D", "Dinv", "h"):
            out[k] = torch.cat((gr[k], torch.zeros(P, *gr[k].shape[1:], device=dev)), 0)
        out["E"], out["tgt"] = E_cap + 16, out["ei"][1]
        return out
    gr_a, gr_b = padded(gr_a), padded(gr_b)
    static = {k: gr_a[k].clone() for k in ("x", "ei", "D", "Dinv", "h", "dout")}
    graph = None
    try:
        set_topology_epoch(2001)
        ref_a = _run_op(blk, gr_a)                       # eager: allocates the capacity, warms the kernels up
        assert eb._CAP[dev]["topo"].d["counts"].tolist()[4] <= 128

        def body():
            leaves = [static[k].clone().requires_grad_(True) for k in ("x", "D", "Dinv", "h")]
            out = blk.op(leaves[0], static["ei"], leaves[1], leaves[2], leaves[3])
            return [out.detach()] + list(torch.autograd.grad(out, leaves, static["dout"]))
        body()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outs = body()
        graph.replay()
        for n, a, b in zip(NAMES, ref_a, outs):
            assert torch.equal(a, b), f"{n}: graph replay differs from the eager op"
        cs = eb._CAP[dev]
        gen = cs["gen"]
        # new neighbour list with degrees > 128: load the static inputs, re-pack in place (what
        # graphed_predict._update_topology does), replay the SAME graph
        for k in static:
            static[k].copy_(gr_b[k])
        set_topology_epoch(2002)
        cs["ep"], cs["ei"] = object(), None
        eb._cap_check(eb._cap_topology(dev, static["ei"], 500))
        assert eb._CAP[dev] is cs and cs["gen"] == gen and cs["topo"].d["counts"].tolist()[4] > 128
        graph.replay()
        res_b = [t.clone() for t in outs]
        _check_vs_reference(blk, w, W_last, b_last, gr_b, res=res_b)
        graph.replay()
        for n, a, b in zip(NAMES, res_b, outs):
            assert torch.equal(a, b), f"{n}: replay not bitwise reproducible"
    finally:
        set_topology_epoch(None)
        del graph


def test_capacity_errors_name_rank_degree_and_limit(block):
    """the remaining packing errors (edges not grouped by target, tile capacity) name the rank, the largest target
    degree and the limit that was hit"""
    from dynamis_model.nnp.uma_fused import edge_block as eb
    from dynamis_model.nnp.uma_fused.gpu_pack import GPUTopology
    blk, w, W_last, b_last = block
    dev = torch.device("cuda")
    _check_vs_reference(blk, w, W_last, b_last, _graph(1, N=700, n_tgt=600))
    cs = eb._CAP[dev]
    gr = _graph(12, N=700, n_tgt=600)
    perm = torch.randperm(gr["E"], device=dev)             # same edges, not grouped by target
    gr["ei"] = gr["ei"][:, perm].contiguous()
    _run_op(blk, gr)
    with pytest.raises(ValueError, match=r"rank 0/1 \(cuda:\d+\).*not grouped by target.*largest target degree \d+"):
        eb._cap_check(cs)
    _check_vs_reference(blk, w, W_last, b_last, _graph(1, N=700, n_tgt=600))     # and the op still works
    topo = GPUTopology(10, 100, dev, virt_cap=100)
    tgt = torch.repeat_interleave(torch.arange(100, device=dev), 150)             # needs > 100 tiles
    topo.update(torch.stack((tgt, tgt)))
    with pytest.raises(OverflowError, match=r"rank 0/1 \(cuda:\d+\): tile capacity 10 exceeded \(\d+ tiles.*"
                                            r"largest target degree 150 \(100 target\(s\) above the tile size 128\)"):
        topo.check()
