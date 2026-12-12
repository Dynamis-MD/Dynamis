"""Fused node-side kernels of the UMA-s block (lean path: no torch.compile).

All shapes are runtime arguments (one Triton compile per constexpr variant, never per N): a repartition or a halo
rebuild changes nothing here. Layouts:
  atom-major  [n, 9, C] fp32 contiguous (row stride 9*C): block inputs / outputs, residuals, their gradients
  m-major     [9, n, C] fp16 contiguous: the FFN operands, so every degree l is one plain GEMM on rows
              [m0(l) * n, (m0(l) + 2l + 1) * n) (cuBLAS, FP16 operands, fp32 accumulation, FP16 output)

Numerics follow the patched fairchem path (fairchem_patches._rms_sh_v2_forward, fp16_patches node parts):
  rms_sh norm  f = x with the l=0 row centred; r = (sum_m bdw[m] * mean_c f^2 + eps)^-1/2; out = f * (r * w[l(m)])
               (+ bias, + system embedding on the l=0 row)
  FFN          glin = fp16(z0 @ Wg^T + bg); u = fp16(z @ W1[l]^T); u0 += b1; a = [silu(u0), u_m * sigmoid(silu(glin_l))]
               v = fp16(fp16(a) @ W2[l]^T); x2 = x1 + (v + b2 on the l=0 row)
Weights are frozen (inference): no weight gradients anywhere.
"""
import torch
import triton
import triton.language as tl


# ------------------------------------------------------------------------------------------------ rms_sh norm
@triton.jit
def _norm_fwd(x_ptr, add_ptr, c_ptr, w_ptr, b_ptr, bdw_ptr, sys_ptr, x1_ptr, out_ptr, rstd_ptr,
              n, xs_a, ads_a, os_a, os_m, eps,
              C: tl.constexpr, BA: tl.constexpr, CB0: tl.constexpr, CB1: tl.constexpr,
              HAS_ADD: tl.constexpr, HAS_C: tl.constexpr, HAS_SYS: tl.constexpr, ROW0_ONLY: tl.constexpr,
              OUT_F16: tl.constexpr):
    """x_in = x - c (l=0 row, channels [CB0, CB1)); if HAS_ADD: x_in = add + x_in, stored to x1 (atom-major);
    out = norm(x_in) (+ sys on the l=0 row) at out_ptr + a*os_a + m*os_m (+ c); rstd[a] = r."""
    pid = tl.program_id(0)
    a = pid * BA + tl.arange(0, BA)
    m = tl.arange(0, 16)
    c = tl.arange(0, C)
    a3 = a[:, None, None].to(tl.int64)
    m3 = m[None, :, None]
    c3 = c[None, None, :]
    amask = a3 < n
    mask = amask & (m3 < 9)
    x = tl.load(x_ptr + a3 * xs_a + m3 * C + c3, mask=mask, other=0.0)
    if HAS_C:
        cv = tl.load(c_ptr + (c - CB0), mask=(c >= CB0) & (c < CB1), other=0.0)
        x = x - tl.where(m3 == 0, cv[None, None, :], 0.0)
    if HAS_ADD:
        ad = tl.load(add_ptr + a3 * ads_a + m3 * C + c3, mask=mask, other=0.0)
        x = ad + x
        tl.store(x1_ptr + a3 * (9 * C) + m3 * C + c3, x, mask=mask)
    mu = tl.sum(tl.sum(tl.where(m3 == 0, x, 0.0), axis=1), axis=1) / C          # [BA]
    f = x - tl.where(m3 == 0, mu[:, None, None], 0.0)
    bdw = tl.load(bdw_ptr + m)                                                    # [16], zero padded
    s = tl.sum(tl.sum(f * f, axis=2) * bdw[None, :], axis=1) / C                  # [BA]
    r = 1.0 / tl.sqrt(s + eps)
    w = tl.load(w_ptr + m3 * C + c3, mask=m3 < 9, other=0.0)
    out = f * (r[:, None, None] * w)
    b = tl.load(b_ptr + c)
    out = out + tl.where(m3 == 0, b[None, None, :], 0.0)
    if HAS_SYS:
        sv = tl.load(sys_ptr + c)
        out = out + tl.where(m3 == 0, sv[None, None, :], 0.0)
    if ROW0_ONLY:
        smask = amask & (m3 == 0)
    else:
        smask = mask
    if OUT_F16:
        tl.store(out_ptr + a3 * os_a + m3 * os_m + c3, out.to(tl.float16), mask=smask)
    else:
        tl.store(out_ptr + a3 * os_a + m3 * os_m + c3, out, mask=smask)
    tl.store(rstd_ptr + a, r, mask=a < n)


@triton.jit
def _norm_bwd(go_ptr, go0_ptr, x_ptr, c_ptr, w_ptr, bdw_ptr, rstd_ptr, res_ptr, gx_ptr,
              n, gs_a, gs_m, xs_a, gxs_a,
              C: tl.constexpr, BA: tl.constexpr, CB0: tl.constexpr, CB1: tl.constexpr,
              GO_ROW0_ONLY: tl.constexpr, HAS_GO0: tl.constexpr, HAS_C: tl.constexpr, HAS_RES: tl.constexpr):
    """gx = d norm / d x_in . go (+ res); go at go_ptr + a*gs_a + m*gs_m (+ go0 [n, C] fp16 on the l=0 row).
    x_in recomputed as x - c (HAS_C). gx may alias res (same layout, element-wise)."""
    pid = tl.program_id(0)
    a = pid * BA + tl.arange(0, BA)
    m = tl.arange(0, 16)
    c = tl.arange(0, C)
    a3 = a[:, None, None].to(tl.int64)
    m3 = m[None, :, None]
    c3 = c[None, None, :]
    amask = a3 < n
    mask = amask & (m3 < 9)
    if GO_ROW0_ONLY:
        gmask = amask & (m3 == 0)
    else:
        gmask = mask
    go = tl.load(go_ptr + a3 * gs_a + m3 * gs_m + c3, mask=gmask, other=0.0).to(tl.float32)
    if HAS_GO0:
        g0 = tl.load(go0_ptr + a3 * C + c3 + m3 * 0, mask=amask & (m3 == 0), other=0.0).to(tl.float32)
        go = go + g0
    x = tl.load(x_ptr + a3 * xs_a + m3 * C + c3, mask=mask, other=0.0)
    if HAS_C:
        cv = tl.load(c_ptr + (c - CB0), mask=(c >= CB0) & (c < CB1), other=0.0)
        x = x - tl.where(m3 == 0, cv[None, None, :], 0.0)
    mu = tl.sum(tl.sum(tl.where(m3 == 0, x, 0.0), axis=1), axis=1) / C
    f = x - tl.where(m3 == 0, mu[:, None, None], 0.0)
    bdw = tl.load(bdw_ptr + m)
    r = tl.load(rstd_ptr + a, mask=a < n, other=0.0)
    w = tl.load(w_ptr + m3 * C + c3, mask=m3 < 9, other=0.0)
    gw = go * w
    D = tl.sum(tl.sum(gw * f, axis=2), axis=1)                                     # [BA]
    k = (r * r * r / C) * D                                                       # [BA]
    gf = gw * r[:, None, None] - k[:, None, None] * bdw[None, :, None] * f
    mg = tl.sum(tl.sum(tl.where(m3 == 0, gf, 0.0), axis=1), axis=1) / C
    gx = gf - tl.where(m3 == 0, mg[:, None, None], 0.0)
    if HAS_RES:
        gx = gx + tl.load(res_ptr + a3 * gxs_a + m3 * C + c3, mask=mask, other=0.0)
    tl.store(gx_ptr + a3 * gxs_a + m3 * C + c3, gx, mask=mask)


# ------------------------------------------------------------------------------------------------ gate activation
@triton.jit
def _gate_fwd(u_ptr, g_ptr, b1_ptr, a_ptr, n, C: tl.constexpr, BA: tl.constexpr):
    """a = [silu(u0 + b1), u_m * sigmoid(silu(glin[l(m) - 1]))], u / a fp16 m-major [9, n, C], glin fp16 [n, 2C]"""
    pid = tl.program_id(0)
    a = pid * BA + tl.arange(0, BA)
    m = tl.arange(0, 16)
    c = tl.arange(0, C)
    a3 = a[:, None, None].to(tl.int64)
    m3 = m[None, :, None]
    c3 = c[None, None, :]
    amask = a3 < n
    mask = amask & (m3 < 9)
    off = m3.to(tl.int64) * n * C + a3 * C + c3
    u = tl.load(u_ptr + off, mask=mask, other=0.0).to(tl.float32)
    b1 = tl.load(b1_ptr + c)
    u = u + tl.where(m3 == 0, b1[None, None, :], 0.0)
    gi = tl.where(m3 >= 4, 1, 0)
    gl = tl.load(g_ptr + a3 * (2 * C) + gi * C + c3, mask=mask & (m3 >= 1), other=0.0).to(tl.float32)
    gs = gl * tl.sigmoid(gl)
    gate = tl.sigmoid(gs)
    out = tl.where(m3 == 0, u * tl.sigmoid(u), u * gate)
    tl.store(a_ptr + off, out.to(tl.float16), mask=mask)


@triton.jit
def _gate_bwd(ga_ptr, u_ptr, g_ptr, b1_ptr, gu_ptr, gg_ptr, n, C: tl.constexpr, BA: tl.constexpr):
    """gu (fp16 m-major [9, n, C]), gglin (fp16 [n, 2C]) from ga (fp16 m-major)"""
    pid = tl.program_id(0)
    a = pid * BA + tl.arange(0, BA)
    m = tl.arange(0, 16)
    c = tl.arange(0, C)
    a3 = a[:, None, None].to(tl.int64)
    m3 = m[None, :, None]
    c3 = c[None, None, :]
    amask = a3 < n
    mask = amask & (m3 < 9)
    off = m3.to(tl.int64) * n * C + a3 * C + c3
    ga = tl.load(ga_ptr + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + off, mask=mask, other=0.0).to(tl.float32)
    b1 = tl.load(b1_ptr + c)
    u = u + tl.where(m3 == 0, b1[None, None, :], 0.0)
    gi = tl.where(m3 >= 4, 1, 0)
    gl = tl.load(g_ptr + a3 * (2 * C) + gi * C + c3, mask=mask & (m3 >= 1), other=0.0).to(tl.float32)
    sg = tl.sigmoid(gl)
    gs = gl * sg
    gate = tl.sigmoid(gs)
    su = tl.sigmoid(u)
    gu = tl.where(m3 == 0, ga * (su * (1.0 + u * (1.0 - su))), ga * gate)
    tl.store(gu_ptr + off, gu.to(tl.float16), mask=mask)
    # d gate: sum over the rows of each degree, then through sigmoid(silu(glin))
    gp = tl.where(m3 >= 1, ga * u, 0.0)
    g1 = tl.sum(tl.where((m3 >= 1) & (m3 < 4), gp, 0.0), axis=1)                    # [BA, C]
    g2 = tl.sum(tl.where(m3 >= 4, gp, 0.0), axis=1)
    a2 = a[:, None].to(tl.int64)
    c2 = c[None, :]
    am2 = a2 < n
    l1 = tl.load(g_ptr + a2 * (2 * C) + c2, mask=am2, other=0.0).to(tl.float32)
    l2 = tl.load(g_ptr + a2 * (2 * C) + C + c2, mask=am2, other=0.0).to(tl.float32)
    s1 = tl.sigmoid(l1)
    t1 = tl.sigmoid(l1 * s1)
    d1 = g1 * t1 * (1.0 - t1) * (s1 * (1.0 + l1 * (1.0 - s1)))
    s2 = tl.sigmoid(l2)
    t2 = tl.sigmoid(l2 * s2)
    d2 = g2 * t2 * (1.0 - t2) * (s2 * (1.0 + l2 * (1.0 - s2)))
    tl.store(gg_ptr + a2 * (2 * C) + c2, d1.to(tl.float16), mask=am2)
    tl.store(gg_ptr + a2 * (2 * C) + C + c2, d2.to(tl.float16), mask=am2)


# ------------------------------------------------------------------------------------------------ residual out
@triton.jit
def _resid_fwd(x1_ptr, v_ptr, b2_ptr, x2_ptr, n, C: tl.constexpr, BA: tl.constexpr):
    """x2 = x1 + (float(v) + b2 on the l=0 row); x1 / x2 fp32 atom-major, v fp16 m-major"""
    pid = tl.program_id(0)
    a = pid * BA + tl.arange(0, BA)
    m = tl.arange(0, 16)
    c = tl.arange(0, C)
    a3 = a[:, None, None].to(tl.int64)
    m3 = m[None, :, None]
    c3 = c[None, None, :]
    mask = (a3 < n) & (m3 < 9)
    v = tl.load(v_ptr + m3.to(tl.int64) * n * C + a3 * C + c3, mask=mask, other=0.0).to(tl.float32)
    b2 = tl.load(b2_ptr + c)
    v = v + tl.where(m3 == 0, b2[None, None, :], 0.0)
    am = a3 * (9 * C) + m3 * C + c3
    x1 = tl.load(x1_ptr + am, mask=mask, other=0.0)
    tl.store(x2_ptr + am, x1 + v, mask=mask)


@triton.jit
def _to_mmajor16(g_ptr, out_ptr, n, C: tl.constexpr, BA: tl.constexpr):
    """out[m, a, c] = fp16(g[a, m, c])"""
    pid = tl.program_id(0)
    a = pid * BA + tl.arange(0, BA)
    m = tl.arange(0, 16)
    c = tl.arange(0, C)
    a3 = a[:, None, None].to(tl.int64)
    m3 = m[None, :, None]
    c3 = c[None, None, :]
    mask = (a3 < n) & (m3 < 9)
    g = tl.load(g_ptr + a3 * (9 * C) + m3 * C + c3, mask=mask, other=0.0)
    tl.store(out_ptr + m3.to(tl.int64) * n * C + a3 * C + c3, g.to(tl.float16), mask=mask)


# ------------------------------------------------------------------------------------------------ launchers
BA = 2      # atoms per program; tuned on GB200: 4 warps beat 8 by ~2x on the norm / gate kernels
NW = 4


def _grid(n):
    return (triton.cdiv(n, BA),)


class NormW:
    """frozen rms_sh norm weights: w [9, C] (affine weight expanded per coefficient row), b [C], bdw [16] padded"""

    def __init__(self, mod, dev):
        C = mod.num_channels
        assert mod.centering and mod.std_balance_degrees and mod.affine and mod.lmax == 2, "UMA-s rms_sh norm only"
        self.C = C
        self.eps = float(mod.eps)
        self.w = mod.affine_weight.detach().view(3, C).index_select(0, mod.expand_index).float().contiguous().to(dev)
        self.b = mod.affine_bias.detach().float().contiguous().to(dev)
        bdw = torch.zeros(16, dtype=torch.float32, device=dev)
        bdw[:9] = mod.balance_degree_weight.detach().view(-1).float().to(dev)
        self.bdw = bdw


def norm_fwd(nw: NormW, x, n, *, c=None, cb=(0, 0), add=None, x1=None, sys=None, out_mmajor=False, out_f16=False,
             row0_only=False):
    """see _norm_fwd. Returns (out, rstd). x / add: [>= n, 9, C] row-contiguous fp32 (any row stride)."""
    C = nw.C
    dev = x.device
    rstd = torch.empty(n, device=dev, dtype=torch.float32)
    dt = torch.float16 if out_f16 else torch.float32
    if row0_only:
        out, os_a, os_m = torch.empty(n, C, device=dev, dtype=dt), C, 0
    elif out_mmajor:
        out, os_a, os_m = torch.empty(9, n, C, device=dev, dtype=dt), C, n * C
    else:
        out, os_a, os_m = torch.empty(n, 9, C, device=dev, dtype=dt), 9 * C, C
    if n == 0:
        return out, rstd
    assert x.stride(2) == 1 and x.stride(1) == C
    _norm_fwd[_grid(n)](x, add if add is not None else x, c if c is not None else nw.b, nw.w, nw.b, nw.bdw,
                        sys if sys is not None else nw.b, x1 if x1 is not None else x, out, rstd,
                        n, x.stride(0), add.stride(0) if add is not None else 0, os_a, os_m, nw.eps,
                        C=C, BA=BA, CB0=cb[0], CB1=cb[1], HAS_ADD=add is not None, HAS_C=c is not None,
                        HAS_SYS=sys is not None, ROW0_ONLY=row0_only, OUT_F16=out_f16, num_warps=NW)
    return out, rstd


def norm_bwd(nw: NormW, go, x, rstd, n, *, go_mmajor=False, go_row0_only=False, go0=None, c=None, cb=(0, 0),
             res=None, gx=None):
    """gradient of norm_fwd w.r.t. its input (x - c); go: fp32 / fp16 atom-major [n, 9, C], m-major [9, n, C] or
    row 0 only [n, C]; + go0 (fp16 [n, C]) on the l=0 row; + res. gx may be res (in place) or a view [n, 9, C]."""
    C = nw.C
    if gx is None:
        gx = torch.empty(n, 9, C, device=x.device, dtype=torch.float32)
    if n == 0:
        return gx
    if go_row0_only:
        gs_a, gs_m = go.stride(0), 0
    elif go_mmajor:
        gs_a, gs_m = C, n * C
    else:
        gs_a, gs_m = go.stride(0), C
    assert gx.stride(2) == 1 and gx.stride(1) == C
    if res is not None:
        assert res.stride(0) == gx.stride(0) and res.stride(1) == C
    _norm_bwd[_grid(n)](go, go0 if go0 is not None else go, x, c if c is not None else nw.b, nw.w, nw.bdw, rstd,
                        res if res is not None else gx, gx,
                        n, gs_a, gs_m, x.stride(0), gx.stride(0),
                        C=C, BA=BA, CB0=cb[0], CB1=cb[1], GO_ROW0_ONLY=go_row0_only, HAS_GO0=go0 is not None, HAS_C=c is not None,
                        HAS_RES=res is not None, num_warps=NW)
    return gx


def gate_fwd(u, glin, b1, n):
    a = torch.empty_like(u)
    if n:
        _gate_fwd[_grid(n)](u, glin, b1, a, n, C=u.shape[2], BA=BA, num_warps=NW)
    return a


def gate_bwd(ga, u, glin, b1, n):
    gu = torch.empty_like(u)
    gg = torch.empty_like(glin)
    if n:
        _gate_bwd[_grid(n)](ga, u, glin, b1, gu, gg, n, C=u.shape[2], BA=BA, num_warps=NW)
    return gu, gg


def resid_fwd(x1, v, b2, n):
    x2 = torch.empty_like(x1)
    if n:
        _resid_fwd[_grid(n)](x1, v, b2, x2, n, C=x1.shape[2], BA=BA, num_warps=NW)
    return x2


def to_mmajor16(g, n):
    out = torch.empty(9, n, g.shape[2], device=g.device, dtype=torch.float16)
    if n:
        _to_mmajor16[_grid(n)](g, out, n, C=g.shape[2], BA=BA, num_warps=NW)
    return out


# ------------------------------------------------------------------------------------------------ FFN GEMMs
_LROWS = ((0, 1), (1, 4), (4, 9))   # coefficient rows of degree l = 0, 1, 2


def so3_mm(x16, W16, n, transpose_w=True):
    """per-degree GEMMs on m-major fp16 [9, n, C]: out[rows(l)] = x[rows(l)] @ W[l]^T (transpose_w) or @ W[l]"""
    C = x16.shape[2]
    out = torch.empty(9, n, W16.shape[1] if transpose_w else W16.shape[2], device=x16.device, dtype=torch.float16)
    if n == 0:
        return out
    for l, (r0, r1) in enumerate(_LROWS):
        k = r1 - r0
        w = W16[l].t() if transpose_w else W16[l]
        torch.mm(x16[r0:r1].reshape(k * n, C), w, out=out[r0:r1].view(k * n, out.shape[2]))
    return out
