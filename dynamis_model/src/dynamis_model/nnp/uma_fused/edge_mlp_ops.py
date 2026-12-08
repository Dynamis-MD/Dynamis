"""Fused per-edge radial MLPs of UMA-s for the lean path (no torch.compile): the 4 layer radial MLPs (up to their last
hidden h, fc3 is folded into the fused edge op) and the edge-degree-embedding radial MLP, forward and backward.

    x16  = fp16([gauss(dist) | src_emb[z[src]] | tgt_emb[z[tgt]]])                     [E, F]   (_xedge_fwd)
    h1   = x16 @ W1all^T + b1all        (one FP16 GEMM for the 5 MLPs)                 [E, 5H]
    per MLP i:  a1 = fp16(silu(LN1_i(h1_i)));  h2 = a1 @ W2_i^T + b2_i (FP16 GEMM);  h_i = silu(LN2_i(h2))  fp32 [E, H]
    EDE (i = 4): radial = h_4 @ W3^T + b3  (fp32 / TF32 GEMM)                          [E, 3C]

Numerics = fp16_patches (_rad_forward / _rad_hidden / _radialmlp16_forward): FP16 GEMM operands and outputs, LayerNorm
and SiLU in fp32. The backward mirrors autograd through those casts (FP16 gradients into the FP16 GEMMs).
E is a runtime argument of every kernel (no per-shape compilation). Weights are frozen.
"""
import torch
import triton
import triton.language as tl

BM = 16
NW = 4


@triton.jit
def _xedge_fwd(dist_ptr, src_ptr, tgt_ptr, z_ptr, off_ptr, semb_ptr, temb_ptr, out_ptr, E, coeff,
               G: tl.constexpr, S: tl.constexpr, BG: tl.constexpr, BS: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    r = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    rm = r < E
    F = G + 2 * S
    g = tl.arange(0, BG)
    d = tl.load(dist_ptr + r, mask=rm, other=0.0)
    off = tl.load(off_ptr + g, mask=g < G, other=0.0)
    t = d[:, None] - off[None, :]
    val = tl.exp(coeff * t * t)
    tl.store(out_ptr + r[:, None] * F + g[None, :], val.to(tl.float16), mask=rm[:, None] & (g[None, :] < G))
    s = tl.arange(0, BS)
    sm = rm[:, None] & (s[None, :] < S)
    zs = tl.load(z_ptr + tl.load(src_ptr + r, mask=rm, other=0), mask=rm, other=0)
    es = tl.load(semb_ptr + zs[:, None] * S + s[None, :], mask=sm, other=0.0)
    tl.store(out_ptr + r[:, None] * F + G + s[None, :], es.to(tl.float16), mask=sm)
    zt = tl.load(z_ptr + tl.load(tgt_ptr + r, mask=rm, other=0), mask=rm, other=0)
    et = tl.load(temb_ptr + zt[:, None] * S + s[None, :], mask=sm, other=0.0)
    tl.store(out_ptr + r[:, None] * F + G + S + s[None, :], et.to(tl.float16), mask=sm)


@triton.jit
def _xedge_bwd(gx_ptr, dist_ptr, off_ptr, gd_ptr, E, coeff, F,
               G: tl.constexpr, BG: tl.constexpr, BM: tl.constexpr):
    """gd[e] = sum_g gx[e, g] * d/dd exp(coeff (d - off_g)^2)"""
    pid = tl.program_id(0)
    r = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    rm = r < E
    g = tl.arange(0, BG)
    gm = rm[:, None] & (g[None, :] < G)
    d = tl.load(dist_ptr + r, mask=rm, other=0.0)
    off = tl.load(off_ptr + g, mask=g < G, other=0.0)
    t = d[:, None] - off[None, :]
    val = tl.exp(coeff * t * t)
    gx = tl.load(gx_ptr + r[:, None] * F + g[None, :], mask=gm, other=0.0).to(tl.float32)
    gd = tl.sum(gx * val * (2.0 * coeff) * t, axis=1)
    tl.store(gd_ptr + r, gd, mask=rm)


@triton.jit
def _ln_silu_fwd(in_ptr, w_ptr, b_ptr, out_ptr, E, in_stride, in_off, eps,
                 H: tl.constexpr, BM: tl.constexpr, OUT_F16: tl.constexpr):
    """out[e, :] = silu(layer_norm(float(in[e, in_off : in_off + H])) * w + b); in fp16, out [E, H] fp16 / fp32"""
    pid = tl.program_id(0)
    r = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    rm = (r < E)[:, None]
    c = tl.arange(0, H)
    x = tl.load(in_ptr + r[:, None] * in_stride + in_off + c[None, :], mask=rm, other=0.0).to(tl.float32)
    mu = tl.sum(x, axis=1) / H
    xc = x - mu[:, None]
    var = tl.sum(xc * xc, axis=1) / H
    rs = 1.0 / tl.sqrt(var + eps)
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    y = xc * rs[:, None] * w[None, :] + b[None, :]
    out = y * tl.sigmoid(y)
    if OUT_F16:
        tl.store(out_ptr + r[:, None] * H + c[None, :], out.to(tl.float16), mask=rm)
    else:
        tl.store(out_ptr + r[:, None] * H + c[None, :], out, mask=rm)


@triton.jit
def _ln_silu_bwd(g_ptr, in_ptr, w_ptr, b_ptr, out_ptr, E, in_stride, in_off, out_stride, out_off, eps,
                 H: tl.constexpr, BM: tl.constexpr):
    """gradient of _ln_silu_fwd w.r.t. its input, fp16, written to out[e, out_off : out_off + H];
    g [E, H] fp32 or fp16; the input is re-read (fp16) and the normalisation recomputed"""
    pid = tl.program_id(0)
    r = (pid * BM + tl.arange(0, BM)).to(tl.int64)
    rm = (r < E)[:, None]
    c = tl.arange(0, H)
    x = tl.load(in_ptr + r[:, None] * in_stride + in_off + c[None, :], mask=rm, other=0.0).to(tl.float32)
    mu = tl.sum(x, axis=1) / H
    xc = x - mu[:, None]
    var = tl.sum(xc * xc, axis=1) / H
    rs = 1.0 / tl.sqrt(var + eps)
    xh = xc * rs[:, None]
    w = tl.load(w_ptr + c)
    b = tl.load(b_ptr + c)
    y = xh * w[None, :] + b[None, :]
    s = tl.sigmoid(y)
    g = tl.load(g_ptr + r[:, None] * H + c[None, :], mask=rm, other=0.0).to(tl.float32)
    gxh = g * (s * (1.0 + y * (1.0 - s))) * w[None, :]
    m1 = tl.sum(gxh, axis=1) / H
    m2 = tl.sum(gxh * xh, axis=1) / H
    gx = (gxh - m1[:, None] - xh * m2[:, None]) * rs[:, None]
    tl.store(out_ptr + r[:, None] * out_stride + out_off + c[None, :], gx.to(tl.float16), mask=rm)


def _pow2(n):
    return 1 << (int(n) - 1).bit_length()


def _grid(E):
    return (triton.cdiv(E, BM),)


class RadialW:
    """frozen weights of the 4 layer radial MLPs (unified radial MLP, radial fold) + the EDE radial MLP"""

    def __init__(self, backbone, dev):
        um = backbone._unified_radial_mlp
        ede = backbone.edge_degree_embedding
        net = ede.rad_func.net
        kinds = [type(m).__name__ for m in net]
        assert kinds == ["Linear", "LayerNorm", "SiLU", "Linear", "LayerNorm", "SiLU", "Linear"], kinds
        H = um.hidden_features
        L = um.num_layers
        assert H == 128 and net[0].out_features == H and net[3].out_features == H
        self.H, self.L, self.M = H, L, L + 1
        f32 = lambda t: t.detach().float().contiguous().to(dev)      # noqa: E731
        h16 = lambda t: t.detach().to(dev).half().contiguous()       # noqa: E731
        self.W1 = h16(torch.cat([um.W1_cat.detach(), net[0].weight.detach()], 0))        # [5H, F]
        self.b1 = h16(torch.cat([um.b1_cat.detach(), net[0].bias.detach()], 0))
        self.F = self.W1.shape[1]
        self.ln1 = [(f32(um.ln1_weight[i]), f32(um.ln1_bias[i])) for i in range(L)]
        self.ln1.append((f32(net[1].weight), f32(net[1].bias)))
        self.W2 = [h16(um.fc2_weight[i]) for i in range(L)] + [h16(net[3].weight)]
        self.b2 = [h16(um.fc2_bias[i]) for i in range(L)] + [h16(net[3].bias)]
        self.ln2 = [(f32(um.ln2_weight[i]), f32(um.ln2_bias[i])) for i in range(L)]
        self.ln2.append((f32(net[4].weight), f32(net[4].bias)))
        self.eps = [float(um.ln_eps)] * L + [float(net[1].eps)]
        assert float(net[4].eps) == float(net[1].eps)
        self.W3, self.b3 = f32(net[6].weight), f32(net[6].bias)                           # [3C, H] fp32 (TF32 GEMM)
        de = backbone.distance_expansion
        self.G = int(de.num_output)
        self.coeff = float(de.coeff)
        self.off = f32(de.offset)
        self.semb, self.temb = f32(backbone.source_embedding.weight), f32(backbone.target_embedding.weight)
        self.S = self.semb.shape[1]
        assert self.F == self.G + 2 * self.S, (self.F, self.G, self.S)


def ln_silu_fwd(x16, col, w, b, eps, E, H, out_f16, out=None):
    if out is None:
        out = torch.empty(E, H, device=x16.device, dtype=torch.float16 if out_f16 else torch.float32)
    else:
        assert out.shape[1] == H and out.shape[0] >= E and out.is_contiguous() and not out_f16
    if E:
        _ln_silu_fwd[_grid(E)](x16, w, b, out, E, x16.shape[1], col, eps, H=H, BM=BM, OUT_F16=out_f16, num_warps=NW)
    return out


def ln_silu_bwd(g, x16, col, w, b, eps, E, H, out=None, out_col=0):
    if out is None:
        out = torch.empty(E, H, device=x16.device, dtype=torch.float16)
    if E:
        assert g.is_contiguous() and g.shape[1] == H
        _ln_silu_bwd[_grid(E)](g, x16, w, b, out, E, x16.shape[1], col, out.shape[1], out_col, eps, H=H, BM=BM,
                               num_warps=NW)
    return out


def radial_fwd(rw: RadialW, dist, z, src, tgt, h_out=None):
    """-> ([h_0 .. h_{L-1}] fp32 [E, H], radial_ede fp32 [E, 3C], saved state for radial_bwd)
    h_out: optional L buffers [>= E, H] fp32; layer i's h is written into rows [0, E) of h_out[i] (a view is
    returned)"""
    E, H, M = dist.shape[0], rw.H, rw.M
    dev = dist.device
    x16 = torch.empty(E, rw.F, device=dev, dtype=torch.float16)
    if E:
        _xedge_fwd[_grid(E)](dist, src, tgt, z, rw.off, rw.semb, rw.temb, x16, E, rw.coeff,
                             G=rw.G, S=rw.S, BG=_pow2(rw.G), BS=_pow2(rw.S), BM=BM, num_warps=NW)
    h1 = torch.addmm(rw.b1, x16, rw.W1.t())                      # [E, M*H] fp16
    del x16
    hs, h2s = [], []
    for i in range(M):
        a1 = ln_silu_fwd(h1, i * H, *rw.ln1[i], rw.eps[i], E, H, True)
        h2 = torch.addmm(rw.b2[i], a1, rw.W2[i].t())
        ob = h_out[i] if h_out is not None and i < len(h_out) else None
        hs.append(ln_silu_fwd(h2, 0, *rw.ln2[i], rw.eps[i], E, H, False, out=ob)[:E])
        h2s.append(h2)
    radial = torch.addmm(rw.b3, hs[-1], rw.W3.t())
    return hs[:-1], radial, (h1, h2s)


def radial_bwd(rw: RadialW, dist, state, ghs, gradial):
    """d / d dist [E] from the gradients of the layer h's (ghs: list of [E, H] fp32 or None) and of radial_ede"""
    E, H, M = dist.shape[0], rw.H, rw.M
    h1, h2s = state
    g1 = torch.empty(E, M * H, device=dist.device, dtype=torch.float16)
    gs = list(ghs) + [None if gradial is None else torch.mm(gradial, rw.W3)]
    for i in range(M):
        if gs[i] is None:
            g1[:, i * H:(i + 1) * H] = 0
            continue
        g2 = ln_silu_bwd(gs[i].contiguous(), h2s[i], 0, *rw.ln2[i], rw.eps[i], E, H)
        ga1 = torch.mm(g2, rw.W2[i])
        ln_silu_bwd(ga1, h1, i * H, *rw.ln1[i], rw.eps[i], E, H, out=g1, out_col=i * H)
    gx16 = torch.mm(g1, rw.W1)                                   # [E, F] fp16
    gd = torch.empty(E, device=dist.device, dtype=torch.float32)
    if E:
        _xedge_bwd[_grid(E)](gx16, dist, rw.off, gd, E, rw.coeff, rw.F, G=rw.G, BG=_pow2(rw.G), BM=BM, num_warps=NW)
    return gd


class RadialFn(torch.autograd.Function):
    """(dist [E], z [N], src [E], tgt [E]) -> (h_0 .. h_{L-1}, radial_ede); gradient only w.r.t. dist"""

    @staticmethod
    def forward(ctx, dist, z, src, tgt, rw: RadialW, h_out=None):
        dist = dist.contiguous()
        hs, radial, state = radial_fwd(rw, dist, z, src, tgt, h_out)
        ctx.save_for_backward(dist)
        ctx.rw, ctx.state = rw, state
        return (*hs, radial)

    @staticmethod
    def backward(ctx, *gs):
        (dist,) = ctx.saved_tensors
        gd = radial_bwd(ctx.rw, dist, ctx.state, gs[:-1], gs[-1])
        ctx.state = None
        return gd, None, None, None, None, None
