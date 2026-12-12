"""Fused edge geometry of UMA-s (lmax = 2) for the lean path: positions -> distance, Wigner D [E, 9, 9] (edge -> +Y,
roll gamma = 0) and envelope-scaled inverse, forward and hand-written backward (no autograd graph of small ops).

    vec  = pos[src] - pos[tgt] + shift;  d = |vec|;  e = vec / d
    q    = fairchem quaternion_edge_to_y_stable(e)   (two charts, C-inf blend in e_y, NLERP)
    D    = blockdiag(1, R(q), D_l2(q))               (l=1: rotation matrix, l=2: 35 quartic monomials, wigner_l2.py)
    Dinv_env = D^T * env(d / cutoff)                 (polynomial envelope, exponent 5)

Kernels: _geo_q_fwd (1-D, per edge), wigner_l2._wig_l2_fwd, _geo_asm_fwd (writes all 81 entries of both outputs);
backward: _geo_bwd_pre (folds dD and dDinv_env into the l=1 / l=2 blocks + d env), wigner_l2._wig_l2_bwd1,
_geo_bwd_post (per edge: d q -> d e -> d vec, + the distance path), then the deterministic pos_diff scatter.
All fp32, fixed summation order, E is a runtime argument.
"""
import torch
import triton
import triton.language as tl

from dynamis_model.nnp.det_ops import pos_diff_bwd
from dynamis_model.nnp.uma_fused import wigner_l2 as WL

BQ = 256      # edges per program, 1-D kernels
BT = 32       # edges per program, tile kernels
NW = 4
_EPS = 1.1920928955078125e-07    # torch.finfo(float32).eps
_B0 = -0.9                       # fairchem BLEND_START
_BW = 1.8                        # fairchem BLEND_WIDTH


@triton.jit
def _quat(ex, ey, ez, EPS: tl.constexpr, B0: tl.constexpr, BW: tl.constexpr):
    """(q0..q3) and the intermediates the backward needs"""
    # chart 1: (1 + ey, -ez, 0, ex), chart 2: (-ez, 1 - ey, ex, 0)
    s1 = (1.0 + ey) * (1.0 + ey) + ez * ez + ex * ex
    n1 = tl.sqrt(tl.maximum(s1, EPS))
    b0 = (1.0 + ey) / n1
    b1 = -ez / n1
    b3 = ex / n1
    s2 = ez * ez + (1.0 - ey) * (1.0 - ey) + ex * ex
    n2 = tl.sqrt(tl.maximum(s2, EPS))
    a0 = -ez / n2
    a1 = (1.0 - ey) / n2
    a2 = ex / n2
    t = (ey - B0) / BW
    tc = tl.minimum(tl.maximum(t, 0.0), 1.0)
    num = 2.0 * tc - 1.0
    den = tc * (1.0 - tc)
    dens = tl.maximum(den, EPS)
    sm = tl.sigmoid(num / dens)
    sm = tl.where(tc < EPS, 0.0, sm)
    sm = tl.where(tc > 1.0 - EPS, 1.0, sm)
    dot = a0 * b0 + a1 * b1
    sg = tl.where(dot < 0, -1.0, 1.0)
    r0 = (1.0 - sm) * sg * a0 + sm * b0
    r1 = (1.0 - sm) * sg * a1 + sm * b1
    r2 = (1.0 - sm) * sg * a2
    r3 = sm * b3
    rn = tl.maximum(tl.sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3), 1e-12)
    return r0 / rn, r1 / rn, r2 / rn, r3 / rn, rn, sm, sg, a0, a1, a2, b0, b1, b3, n1, n2, s1, s2, t, tc, num, den, dens


@triton.jit
def _geo_q_fwd(pos_ptr, src_ptr, tgt_ptr, sh_ptr, vec_ptr, dist_ptr, env_ptr, q_ptr, E, inv_cut, ea, eb, ec,
               BLOCK: tl.constexpr, EPS: tl.constexpr, B0: tl.constexpr, BW: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < E
    e64 = e.to(tl.int64)
    s = tl.load(src_ptr + e64, mask=m, other=0)
    t = tl.load(tgt_ptr + e64, mask=m, other=0)
    vx = tl.load(pos_ptr + s * 3, mask=m, other=0.0) - tl.load(pos_ptr + t * 3, mask=m, other=0.0) \
        + tl.load(sh_ptr + e64 * 3, mask=m, other=0.0)
    vy = tl.load(pos_ptr + s * 3 + 1, mask=m, other=0.0) - tl.load(pos_ptr + t * 3 + 1, mask=m, other=0.0) \
        + tl.load(sh_ptr + e64 * 3 + 1, mask=m, other=0.0)
    vz = tl.load(pos_ptr + s * 3 + 2, mask=m, other=1.0) - tl.load(pos_ptr + t * 3 + 2, mask=m, other=0.0) \
        + tl.load(sh_ptr + e64 * 3 + 2, mask=m, other=0.0)
    d = tl.sqrt(vx * vx + vy * vy + vz * vz)
    dn = tl.maximum(d, 1e-12)
    x = d * inv_cut
    x5 = x * x * x * x * x
    env = tl.where(x < 1.0, 1.0 + x5 * (ea + x * (eb + ec * x)), 0.0)
    q0, q1, q2, q3, rn, sm, sg, a0, a1, a2, b0, b1, b3, n1, n2, s1, s2, tt, tc, num, den, dens = _quat(
        vx / dn, vy / dn, vz / dn, EPS, B0, BW)
    tl.store(vec_ptr + e64 * 3, vx, mask=m)
    tl.store(vec_ptr + e64 * 3 + 1, vy, mask=m)
    tl.store(vec_ptr + e64 * 3 + 2, vz, mask=m)
    tl.store(dist_ptr + e64, d, mask=m)
    tl.store(env_ptr + e64, env, mask=m)
    tl.store(q_ptr + e64 * 4, q0, mask=m)
    tl.store(q_ptr + e64 * 4 + 1, q1, mask=m)
    tl.store(q_ptr + e64 * 4 + 2, q2, mask=m)
    tl.store(q_ptr + e64 * 4 + 3, q3, mask=m)


@triton.jit
def _geo_asm_fwd(q_ptr, d2_ptr, env_ptr, D_ptr, Di_ptr, E, BLOCK: tl.constexpr):
    """D [E, 81] and Dinv_env [E, 81] (all entries written) from q, the l=2 block d2 [E, 25] and env"""
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < E
    e64 = e.to(tl.int64)
    col = tl.arange(0, 128)
    # zeros only where no block entry is written below: two stores to one address from different lanes of a program
    # are NOT ordered (the zero could land last)
    zr = col // 9
    zc = col % 9
    blk = (col == 0) | ((zr >= 1) & (zr <= 3) & (zc >= 1) & (zc <= 3)) | ((zr >= 4) & (zc >= 4))
    zm = m[:, None] & ((col < 81) & (blk.to(tl.int32) == 0))[None, :]
    z = tl.zeros([BLOCK, 128], dtype=tl.float32)
    base = e64 * 81
    tl.store(D_ptr + base[:, None] + col[None, :], z, mask=zm)
    tl.store(Di_ptr + base[:, None] + col[None, :], z, mask=zm)
    env = tl.load(env_ptr + e64, mask=m, other=0.0)
    c = tl.arange(0, 32)
    i5 = c // 5
    j5 = c % 5
    m25 = m[:, None] & (c[None, :] < 25)
    v = tl.load(d2_ptr + e64[:, None] * 25 + c[None, :], mask=m25, other=0.0)
    tl.store(D_ptr + base[:, None] + ((4 + i5) * 9 + 4 + j5)[None, :], v, mask=m25)
    tl.store(Di_ptr + base[:, None] + ((4 + j5) * 9 + 4 + i5)[None, :], v * env[:, None], mask=m25)
    w = tl.load(q_ptr + e64 * 4, mask=m, other=1.0)
    x = tl.load(q_ptr + e64 * 4 + 1, mask=m, other=0.0)
    y = tl.load(q_ptr + e64 * 4 + 2, mask=m, other=0.0)
    zq = tl.load(q_ptr + e64 * 4 + 3, mask=m, other=0.0)
    r00 = 1.0 - 2.0 * (y * y + zq * zq)
    r01 = 2.0 * (x * y - w * zq)
    r02 = 2.0 * (x * zq + w * y)
    r10 = 2.0 * (x * y + w * zq)
    r11 = 1.0 - 2.0 * (x * x + zq * zq)
    r12 = 2.0 * (y * zq - w * x)
    r20 = 2.0 * (x * zq - w * y)
    r21 = 2.0 * (y * zq + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    one = tl.zeros([BLOCK], dtype=tl.float32) + 1.0
    tl.store(D_ptr + base, one, mask=m)
    tl.store(Di_ptr + base, env, mask=m)
    tl.store(D_ptr + base + 10, r00, mask=m)
    tl.store(D_ptr + base + 11, r01, mask=m)
    tl.store(D_ptr + base + 12, r02, mask=m)
    tl.store(D_ptr + base + 19, r10, mask=m)
    tl.store(D_ptr + base + 20, r11, mask=m)
    tl.store(D_ptr + base + 21, r12, mask=m)
    tl.store(D_ptr + base + 28, r20, mask=m)
    tl.store(D_ptr + base + 29, r21, mask=m)
    tl.store(D_ptr + base + 30, r22, mask=m)
    tl.store(Di_ptr + base + 10, r00 * env, mask=m)
    tl.store(Di_ptr + base + 19, r01 * env, mask=m)
    tl.store(Di_ptr + base + 28, r02 * env, mask=m)
    tl.store(Di_ptr + base + 11, r10 * env, mask=m)
    tl.store(Di_ptr + base + 20, r11 * env, mask=m)
    tl.store(Di_ptr + base + 29, r12 * env, mask=m)
    tl.store(Di_ptr + base + 12, r20 * env, mask=m)
    tl.store(Di_ptr + base + 21, r21 * env, mask=m)
    tl.store(Di_ptr + base + 30, r22 * env, mask=m)


@triton.jit
def _geo_bwd_pre(gD_ptr, gDi_ptr, D_ptr, env_ptr, G2_ptr, G1_ptr, genv_ptr, E, BLOCK: tl.constexpr):
    """G = dD + env * dDinv_env^T on the l=2 ([E, 25]) and l=1 ([E, 9]) blocks; genv = <dDinv_env, D^T>"""
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < E
    e64 = e.to(tl.int64)
    base = e64 * 81
    env = tl.load(env_ptr + e64, mask=m, other=0.0)
    col = tl.arange(0, 128)
    cm = m[:, None] & (col[None, :] < 81)
    tcol = (col % 9) * 9 + col // 9
    gdi = tl.load(gDi_ptr + base[:, None] + col[None, :], mask=cm, other=0.0)
    dt = tl.load(D_ptr + base[:, None] + tcol[None, :], mask=cm, other=0.0)
    tl.store(genv_ptr + e64, tl.sum(gdi * dt, axis=1), mask=m)
    c = tl.arange(0, 32)
    i5 = c // 5
    j5 = c % 5
    m25 = m[:, None] & (c[None, :] < 25)
    g2 = tl.load(gD_ptr + base[:, None] + ((4 + i5) * 9 + 4 + j5)[None, :], mask=m25, other=0.0) \
        + env[:, None] * tl.load(gDi_ptr + base[:, None] + ((4 + j5) * 9 + 4 + i5)[None, :], mask=m25, other=0.0)
    tl.store(G2_ptr + e64[:, None] * 25 + c[None, :], g2, mask=m25)
    k = tl.arange(0, 16)
    i3 = k // 3
    j3 = k % 3
    m9 = m[:, None] & (k[None, :] < 9)
    g1 = tl.load(gD_ptr + base[:, None] + ((1 + i3) * 9 + 1 + j3)[None, :], mask=m9, other=0.0) \
        + env[:, None] * tl.load(gDi_ptr + base[:, None] + ((1 + j3) * 9 + 1 + i3)[None, :], mask=m9, other=0.0)
    tl.store(G1_ptr + e64[:, None] * 9 + k[None, :], g1, mask=m9)


@triton.jit
def _geo_bwd_post(vec_ptr, G1_ptr, dq2_ptr, genv_ptr, gdist_ptr, gvec_ptr, E, inv_cut, ea, eb, ec,
                  BLOCK: tl.constexpr, EPS: tl.constexpr, B0: tl.constexpr, BW: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = e < E
    e64 = e.to(tl.int64)
    vx = tl.load(vec_ptr + e64 * 3, mask=m, other=0.0)
    vy = tl.load(vec_ptr + e64 * 3 + 1, mask=m, other=0.0)
    vz = tl.load(vec_ptr + e64 * 3 + 2, mask=m, other=1.0)
    d = tl.sqrt(vx * vx + vy * vy + vz * vz)
    dn = tl.maximum(d, 1e-12)
    ex = vx / dn
    ey = vy / dn
    ez = vz / dn
    (w, x, y, z, rn, sm, sg, a0, a1, a2, b0, b1, b3, n1, n2, s1, s2, t, tc, num, den,
     dens) = _quat(ex, ey, ez, EPS, B0, BW)
    # ---- d q: l=2 part (wigner_l2 backward) + l=1 part (rotation matrix)
    g00 = tl.load(G1_ptr + e64 * 9 + 0, mask=m, other=0.0)
    g01 = tl.load(G1_ptr + e64 * 9 + 1, mask=m, other=0.0)
    g02 = tl.load(G1_ptr + e64 * 9 + 2, mask=m, other=0.0)
    g10 = tl.load(G1_ptr + e64 * 9 + 3, mask=m, other=0.0)
    g11 = tl.load(G1_ptr + e64 * 9 + 4, mask=m, other=0.0)
    g12 = tl.load(G1_ptr + e64 * 9 + 5, mask=m, other=0.0)
    g20 = tl.load(G1_ptr + e64 * 9 + 6, mask=m, other=0.0)
    g21 = tl.load(G1_ptr + e64 * 9 + 7, mask=m, other=0.0)
    g22 = tl.load(G1_ptr + e64 * 9 + 8, mask=m, other=0.0)
    gw = tl.load(dq2_ptr + e64 * 4, mask=m, other=0.0) \
        + 2.0 * (-z * g01 + y * g02 + z * g10 - x * g12 - y * g20 + x * g21)
    gx = tl.load(dq2_ptr + e64 * 4 + 1, mask=m, other=0.0) \
        + 2.0 * (y * g01 + z * g02 + y * g10 - 2.0 * x * g11 - w * g12 + z * g20 + w * g21 - 2.0 * x * g22)
    gy = tl.load(dq2_ptr + e64 * 4 + 2, mask=m, other=0.0) \
        + 2.0 * (-2.0 * y * g00 + x * g01 + w * g02 + x * g10 + z * g12 - w * g20 + z * g21 - 2.0 * y * g22)
    gz = tl.load(dq2_ptr + e64 * 4 + 3, mask=m, other=0.0) \
        + 2.0 * (-2.0 * z * g00 - w * g01 + x * g02 + w * g10 - 2.0 * z * g11 + y * g12 + x * g20 + y * g21)
    # ---- q = r / |r|
    qg = w * gw + x * gx + y * gy + z * gz
    gr0 = (gw - w * qg) / rn
    gr1 = (gx - x * qg) / rn
    gr2 = (gy - y * qg) / rn
    gr3 = (gz - z * qg) / rn
    # ---- r = (1 - sm) sg a + sm b      (a = chart 2 (a0, a1, a2, 0), b = chart 1 (b0, b1, 0, b3))
    gsm = gr0 * (b0 - sg * a0) + gr1 * (b1 - sg * a1) - gr2 * sg * a2 + gr3 * b3
    fa = (1.0 - sm) * sg
    ga0 = fa * gr0
    ga1 = fa * gr1
    ga2 = fa * gr2
    gb0 = sm * gr0
    gb1 = sm * gr1
    gb3 = sm * gr3
    # ---- charts: c / sqrt(max(|c|^2, eps))   (clamped norm: constant)
    bg = tl.where(s1 > EPS, b0 * gb0 + b1 * gb1 + b3 * gb3, 0.0)
    c10 = (gb0 - b0 * bg) / n1
    c11 = (gb1 - b1 * bg) / n1
    c13 = (gb3 - b3 * bg) / n1
    ag = tl.where(s2 > EPS, a0 * ga0 + a1 * ga1 + a2 * ga2, 0.0)
    c20 = (ga0 - a0 * ag) / n2
    c21 = (ga1 - a1 * ag) / n2
    c22 = (ga2 - a2 * ag) / n2
    gex = c13 + c22
    gey = c10 - c21
    gez = -c11 - c20
    # ---- smooth step of t = (ey - B0) / BW
    live = (t >= 0.0) & (t <= 1.0) & (tc >= EPS) & (tc <= 1.0 - EPS)
    dden = tl.where(den >= EPS, 1.0 - 2.0 * tc, 0.0)
    dsm = sm * (1.0 - sm) * (2.0 / dens - num / (dens * dens) * dden)
    gey += tl.where(live, gsm * dsm / BW, 0.0)
    # ---- e = vec / |vec|, distance path (radial MLPs + envelope)
    xs = d * inv_cut
    x4 = xs * xs * xs * xs
    denv = tl.where(xs < 1.0, (5.0 * x4 * (ea + xs * (eb + ec * xs)) + x4 * xs * (eb + 2.0 * ec * xs)) * inv_cut, 0.0)
    gd = tl.load(gdist_ptr + e64, mask=m, other=0.0) + tl.load(genv_ptr + e64, mask=m, other=0.0) * denv
    eg = ex * gex + ey * gey + ez * gez
    tl.store(gvec_ptr + e64 * 3, (gex - ex * eg) / dn + gd * vx / dn, mask=m)
    tl.store(gvec_ptr + e64 * 3 + 1, (gey - ey * eg) / dn + gd * vy / dn, mask=m)
    tl.store(gvec_ptr + e64 * 3 + 2, (gez - ez * eg) / dn + gd * vz / dn, mask=m)


class GeoW:
    """constants of the geometry: folded l=2 coefficients, cutoff, envelope polynomial"""

    def __init__(self, backbone, dev):
        env = backbone.envelope
        assert type(env).__name__ == "PolynomialEnvelope" and float(env.p) == 5.0
        assert backbone.lmax == 2 and backbone.mmax == 2
        self.c35 = WL.fold_c35(backbone.wigner_data.custom_kernels.C_l2.to(dev))
        self.inv_cut = 1.0 / float(backbone.cutoff)
        self.ea, self.eb, self.ec = float(env.a), float(env.b), float(env.c)


def supported(backbone) -> bool:
    return (getattr(backbone, "_det_gamma0", False) and getattr(backbone, "use_quaternion_wigner", False)
            and backbone.lmax == 2 and backbone.mmax == 2 and type(backbone.envelope).__name__ == "PolynomialEnvelope"
            and float(backbone.envelope.p) == 5.0 and "UMASFast" in type(backbone.backend).__name__)


def _g1(E):
    return (triton.cdiv(E, BQ),)


def _g2(E):
    return (triton.cdiv(E, BT),)


def geo_fwd(gw: GeoW, pos, src, tgt, shifts):
    """-> dist [E], D [E, 9, 9], Dinv_env [E, 9, 9], saved (vec [E, 3], q [E, 4], env [E])"""
    E, dev = src.shape[0], pos.device
    f32 = dict(device=dev, dtype=torch.float32)
    vec, dist, env, q = (torch.empty(E, 3, **f32), torch.empty(E, **f32), torch.empty(E, **f32),
                         torch.empty(E, 4, **f32))
    d2 = torch.empty(E, 25, **f32)
    D, Di = torch.empty(E, 81, **f32), torch.empty(E, 81, **f32)
    if E:
        _geo_q_fwd[_g1(E)](pos, src, tgt, shifts, vec, dist, env, q, E, gw.inv_cut, gw.ea, gw.eb, gw.ec,
                           BLOCK=BQ, EPS=_EPS, B0=_B0, BW=_BW, num_warps=NW)
        WL._wig_l2_fwd[(triton.cdiv(E, WL._BLOCK),)](q, gw.c35, d2, E, BLOCK=WL._BLOCK, num_warps=4)
        _geo_asm_fwd[_g2(E)](q, d2, env, D, Di, E, BLOCK=BT, num_warps=NW)
    return dist, D.view(E, 9, 9), Di.view(E, 9, 9), (vec, q, env)


def geo_bwd(gw: GeoW, saved, D, gdist, gD, gDi):
    """-> d vec [E, 3]"""
    vec, q, env = saved
    E, dev = vec.shape[0], vec.device
    f32 = dict(device=dev, dtype=torch.float32)
    z81 = None
    if gD is None or gDi is None:
        z81 = torch.zeros(E, 81, **f32)
    gD = z81 if gD is None else gD.reshape(E, 81).contiguous()
    gDi = z81 if gDi is None else gDi.reshape(E, 81).contiguous()
    gdist = torch.zeros(E, **f32) if gdist is None else gdist.contiguous()
    G2, G1, genv, dq2 = torch.empty(E, 25, **f32), torch.empty(E, 9, **f32), torch.empty(E, **f32), \
        torch.empty(E, 4, **f32)
    gvec = torch.empty(E, 3, **f32)
    if E:
        _geo_bwd_pre[_g2(E)](gD, gDi, D.reshape(E, 81), env, G2, G1, genv, E, BLOCK=BT, num_warps=NW)
        WL._wig_l2_bwd1[(triton.cdiv(E, 256),)](q, gw.c35, G2, dq2, E, BLOCK=256, num_warps=4)
        _geo_bwd_post[_g1(E)](vec, G1, dq2, genv, gdist, gvec, E, gw.inv_cut, gw.ea, gw.eb, gw.ec,
                              BLOCK=BQ, EPS=_EPS, B0=_B0, BW=_BW, num_warps=NW)
    return gvec


class GeoFn(torch.autograd.Function):
    """(pos [N, 3], src [E], tgt [E], shifts [E, 3]) -> (dist [E], D [E, 9, 9], Dinv_env [E, 9, 9]); gradient w.r.t.
    pos only"""

    @staticmethod
    def forward(ctx, pos, src, tgt, shifts, gw: GeoW):
        dist, D, Di, saved = geo_fwd(gw, pos.contiguous(), src, tgt, shifts.contiguous())
        ctx.save_for_backward(src, tgt, D, *saved)
        ctx.gw, ctx.n = gw, pos.shape[0]
        return dist, D, Di

    @staticmethod
    def backward(ctx, gdist, gD, gDi):
        src, tgt, D, vec, q, env = ctx.saved_tensors
        gvec = geo_bwd(ctx.gw, (vec, q, env), D, gdist, gD, gDi)
        return pos_diff_bwd(gvec, src, tgt, ctx.n), None, None, None, None
