"""det_ops: each replacement equals the fairchem / plain-torch expression (forward bitwise where it is a pure copy,
else up to fp32 summation order) and is bitwise reproducible call to call (eager and torch.compile)."""
import pytest
import torch

from dynamis_model.nnp.det_ops import index_add_det, patch_execution_backend, patch_gate_activations, pos_diff

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _data(N=2000, E=60000, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.randn(N, 3, generator=g).to(DEV).requires_grad_(True)
    src = torch.randint(0, N, (E,), generator=g).to(DEV)
    tgt = torch.sort(torch.randint(0, N, (E,), generator=g))[0].to(DEV)
    w = (torch.randn(E, 3, generator=g) * 100.0).to(DEV)   # large, cancelling per-edge gradients (as in UMA)
    return pos, src, tgt, w


@pytest.mark.parametrize("compiled", [False, True])
def test_pos_diff_matches_and_is_reproducible(compiled):
    pos, src, tgt, w = _data()
    f = lambda p: (pos_diff(p, src, tgt) * w).sum()   # noqa: E731
    if compiled:
        f = torch.compile(f, fullgraph=True)
    assert torch.equal(pos_diff(pos, src, tgt), pos[src] - pos[tgt])
    g_ref = torch.autograd.grad(((pos[src] - pos[tgt]) * w).sum(), pos)[0]
    grads = [torch.autograd.grad(f(pos), pos)[0] for _ in range(3)]
    torch.testing.assert_close(grads[0], g_ref, rtol=1e-5, atol=1e-3)
    assert all(torch.equal(grads[0], g) for g in grads[1:])


@pytest.mark.parametrize("compiled", [False, True])
def test_index_add_det_matches_and_is_reproducible(compiled):
    g = torch.Generator(device="cpu").manual_seed(1)
    N, E = 500, 20000
    idx = torch.randint(0, N, (E,), generator=g).to(DEV)
    base = torch.randn(N, 9, 16, generator=g).to(DEV).requires_grad_(True)
    src = (torch.randn(E, 9, 16, generator=g) * 100.0).to(DEV).requires_grad_(True)
    w = torch.randn(N, 9, 16, generator=g).to(DEV)
    f = lambda b, s_: (index_add_det(b, idx, s_) * w).sum()   # noqa: E731
    if compiled:
        f = torch.compile(f, fullgraph=True)
    ref = base.index_add(0, idx, src)
    outs = [index_add_det(base, idx, src) for _ in range(3)]
    torch.testing.assert_close(outs[0], ref, rtol=1e-5, atol=1e-3)
    assert all(torch.equal(outs[0], o) for o in outs[1:])
    gb, gs = torch.autograd.grad(f(base, src), (base, src))
    assert torch.equal(gb, w) and torch.equal(gs, w[idx])   # backward = pass-through + gather: exact


@pytest.mark.parametrize("m_prime", [False, True])
def test_gate_patch_both_layouts(m_prime):
    act = pytest.importorskip("fairchem.core.models.uma.nn.activation")
    torch.manual_seed(0)
    gate = act.GateActivation(lmax=2, mmax=2, num_channels=16, m_prime=m_prime)
    gs = torch.randn(300, 2 * 16, requires_grad=True)
    x = torch.randn(300, 9, 16, requires_grad=True)
    y_ref = gate(gs, x)
    g_ref = torch.autograd.grad(y_ref.square().sum(), (gs, x))
    assert patch_gate_activations(gate) == 1
    y = gate(gs, x)
    assert torch.equal(y, y_ref)
    g = torch.autograd.grad(y.square().sum(), (gs, x))
    for a, b in zip(g, g_ref):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="umas_fast_gpu backend needs CUDA (Triton kernels)")
def test_det_fast_gpu_backend_matches_fairchem():
    eb = pytest.importorskip("fairchem.core.models.uma.nn.execution_backends")
    fc = eb.UMASFastGPUBackend()

    class _M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backend = fc
            self.child = torch.nn.Module()
            self.child.backend = fc

    m = _M()
    assert patch_execution_backend(m) == 2 and m.backend is m.child.backend and type(m.backend) is not type(fc)
    det = m.backend
    assert patch_execution_backend(m) == 0   # idempotent
    g = torch.Generator(device="cpu").manual_seed(2)
    N, E, C = 400, 12000, 128
    r = lambda *s: torch.randn(*s, generator=g).cuda()   # noqa: E731
    tgt = torch.sort(torch.randint(0, N, (E,), generator=g))[0].cuda()
    ei = torch.stack((torch.randint(0, N, (E,), generator=g).cuda(), tgt))
    x_full, wig, wig_inv, radial = r(N, 9, C).requires_grad_(True), r(E, 9, 9), r(E, 9, 9), r(E, 12 * C)
    g0, g1, g2 = r(E, 3 * C), r(E, 4 * C), r(E, 2 * C)
    x_msg, rad3 = r(E, 9, C), r(E, 3 * C)

    def run(b):
        out = {
            "conv2": b.fused_conv2_inv_edge_to_node(g0, g1, g2, wig_inv, tgt, N, C),
            "perm": b.permute_wigner_inv_edge_to_node(x_msg, wig_inv, tgt, N),
            "ede": b.edge_degree_scatter(x_full.detach(), rad3, wig_inv, tgt, 3, C, 10.0),
        }
        m0, m1, m2 = b.fused_node_to_edge_conv1_pack(x_full, ei, wig, radial, C)
        out["conv1_dx"] = torch.autograd.grad((m0.square().sum() + m1.sum() + m2.square().sum()), x_full)[0]
        out["conv1_m1"] = m1.detach()
        return out

    ref, a, b = run(fc), run(det), run(det)
    for k in ref:
        torch.testing.assert_close(a[k], ref[k], rtol=1e-4, atol=1e-3, msg=k)
        assert torch.equal(a[k], b[k]), k
