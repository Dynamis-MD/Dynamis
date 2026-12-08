"""Lean UMA-s backbone forward for the fused path without torch.compile.

Every node-side op of a message-passing layer (norm_1 (+ system embedding), halo push, fused edge op, residual,
norm_2, gate MLP, SO(3) linears, gate activation, residual, charge balance) runs inside ONE autograd.Function per
layer with an explicit backward: Triton kernels (node_ops) + cuBLAS FP16 GEMMs + the fused edge op + the exchanger's
push, all with runtime shapes. Nothing is traced by dynamo, so
  - no graph breaks / eager fallback on several ranks (the push is a plain call inside the Function),
  - no recompilation when num_local / N / E change (repartition, halo rebuild): Triton kernels take n as an argument,
  - the whole call is still captured as one CUDA graph by GraphedPredict (re-capture when N changes, as before).
The per-edge radial MLPs (4 layers + EDE) are one Function too (edge_mlp_ops.RadialFn), and so is the edge geometry
(geo_ops.GeoFn: distance, Wigner D, envelope-scaled inverse); the EDE scatter is the existing fused op. Same numerics
as the compiled fused path up to fp32 summation order (see node_ops).

Enabled by UMAModel for fused=True with compile=False (enable_lean). Single system (MD) only.
"""
import torch
import torch.distributed as dist

from dynamis_model.nnp.uma_fused import node_ops as K
from dynamis_model.nnp.uma_fused.node_ops import NormW


class LeanLayer:
    """frozen weights of one eSCNMD block (merged MOLE, fused edge op)"""

    def __init__(self, blk, fb, dev):
        self.n1 = NormW(blk.norm_1, dev)
        self.n2 = NormW(blk.norm_2, dev)
        aw = blk.atom_wise
        lin0 = aw.scalar_mlp[0]
        h16 = lambda t: t.detach().to(dev).half().contiguous()   # noqa: E731
        self.Wg16, self.bg16 = h16(lin0.weight), h16(lin0.bias)              # [2C, C], [2C]
        self.W1_16, self.b1 = h16(aw.so3_linear_1.weight), aw.so3_linear_1.bias.detach().float().to(dev)
        self.W2_16, self.b2 = h16(aw.so3_linear_2.weight), aw.so3_linear_2.bias.detach().float().to(dev)
        assert self.W1_16.shape == (3, 128, 128) and self.Wg16.shape == (256, 128)
        self.fb = fb


class CallCtx:
    """per-call constants shared by the layer Functions (python ints / device tensors; no host syncs)"""

    def __init__(self, n, edge_index, cb, tgt, nat, sys, exchanger=None, part_info=None, slots=False):
        self.n, self.edge_index = n, edge_index
        self.cb, self.tgt, self.nat = cb, tgt, nat        # balanced channels [cb0, cb1) of the l=0 row
        self.sys = sys                                      # system embedding row [C] (single system)
        self.exchanger, self.part_info = exchanger, part_info
        self.slots = slots                                  # layer i's push is received in persistent slot i
        self.multi = exchanger is not None and dist.is_initialized() and dist.get_world_size() > 1


def _all_reduce(t):
    t = t.contiguous()
    dist.all_reduce(t)
    return t


def _balance_corr(x, cc: CallCtx):
    """c = (sum over owned atoms of x[:, 0, cb] (all ranks) - target) / natoms"""
    a, b = cc.cb
    s = x[:cc.n, 0, a:b].sum(0)
    if cc.multi:
        s = _all_reduce(s)
    return ((s - cc.tgt) / cc.nat).contiguous()


def _balance_bwd(gx, cc: CallCtx):
    """gx = d L / d x_c (x_c = x - c) -> d L / d x, in place (c depends on the column sums of x)"""
    a, b = cc.cb
    gc = -gx[:cc.n, 0, a:b].sum(0)
    if cc.multi:
        gc = _all_reduce(gc)
    gx[:cc.n, 0, a:b] += (gc / cc.nat).view(1, -1)


def _edge_fwd(fb, h_full, cc, wigner, wigi, radial):
    from dynamis_model.nnp.uma_fused.edge_block import _fwd
    return _fwd(fb, h_full, cc.edge_index, wigner, wigi, radial)


def _edge_bwd(fb, state, g_n):
    from dynamis_model.nnp.uma_fused.edge_block import _bwd
    return _bwd(fb, state, g_n)


class _LayerFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_in, radial, wigner, wigi, L: LeanLayer, cc: CallCtx, balance: bool, layer: int):
        n, C = cc.n, 128
        c = _balance_corr(x_in, cc) if balance else None
        cb = cc.cb if balance else (0, 0)
        h, r1 = K.norm_fwd(L.n1, x_in, n, c=c, cb=cb, sys=cc.sys)
        if cc.multi:
            h_full = cc.exchanger.feature_push_forward(h.view(n, 9 * C), cc.part_info,
                                                       layer if cc.slots else None).view(-1, 9, C)
        else:
            h_full = h
        m_out, st = _edge_fwd(L.fb, h_full, cc, wigner, wigi, radial)
        x1 = torch.empty(n, 9, C, device=x_in.device, dtype=torch.float32)
        z16, r2 = K.norm_fwd(L.n2, x_in, n, c=c, cb=cb, add=m_out, x1=x1, out_mmajor=True, out_f16=True)
        glin = torch.addmm(L.bg16, z16[0], L.Wg16.t())
        u = K.so3_mm(z16, L.W1_16, n)
        a = K.gate_fwd(u, glin, L.b1, n)
        v = K.so3_mm(a, L.W2_16, n)
        x2 = K.resid_fwd(x1, v, L.b2, n)
        ctx.save_for_backward(x_in, r1, x1, r2, u, glin, *(() if c is None else (c,)))
        ctx.L, ctx.cc, ctx.st, ctx.balance, ctx.N = L, cc, st, balance, h_full.shape[0]
        return x2

    @staticmethod
    def backward(ctx, g_x2):
        L, cc = ctx.L, ctx.cc
        n, C = cc.n, 128
        x_in, r1, x1, r2, u, glin, *rest = ctx.saved_tensors
        c = rest[0] if rest else None
        cb = cc.cb if ctx.balance else (0, 0)
        g_x2 = g_x2.contiguous()
        gv = K.to_mmajor16(g_x2, n)
        ga = K.so3_mm(gv, L.W2_16, n, transpose_w=False)
        gu, gg = K.gate_bwd(ga, u, glin, L.b1, n)
        gz = K.so3_mm(gu, L.W1_16, n, transpose_w=False)
        gz0b = torch.mm(gg, L.Wg16)
        # d x1 (= d edge-op output = residual part of d x_in), written straight into the edge op's fixed-address dOut
        # buffer (no copy in edge_block._bwd); it then also carries d x_in
        gm = K.norm_bwd(L.n2, gz, x1, r2, n, go_mmajor=True, go0=gz0b, res=g_x2, gx=ctx.st["gs"]["dout"][:n])
        dx, dw, dwi, dr = _edge_bwd(L.fb, ctx.st, gm)
        ctx.st = None
        if cc.multi:
            gh = cc.exchanger.feature_push_backward(dx.reshape(ctx.N, 9 * C), torch.Size([n, 9 * C]),
                                                    cc.part_info).view(n, 9, C)
        else:
            gh = dx
        gx = K.norm_bwd(L.n1, gh, x_in, r1, n, c=c, cb=cb, res=gm, gx=gm)
        if ctx.balance:
            _balance_bwd(gx, cc)
        return gx, dr, dw, dwi, None, None, None, None


class _FinalNormFn(torch.autograd.Function):
    """charge balance + final norm, l=0 row only (the energy head reads node_embedding[:, 0, :])"""

    @staticmethod
    def forward(ctx, x_in, nw: NormW, cc: CallCtx, balance: bool):
        c = _balance_corr(x_in, cc) if balance else None
        cb = cc.cb if balance else (0, 0)
        out0, r = K.norm_fwd(nw, x_in, cc.n, c=c, cb=cb, row0_only=True)
        ctx.save_for_backward(x_in, r, *(() if c is None else (c,)))
        ctx.nw, ctx.cc, ctx.balance = nw, cc, balance
        return out0

    @staticmethod
    def backward(ctx, g0):
        x_in, r, *rest = ctx.saved_tensors
        c = rest[0] if rest else None
        cc = ctx.cc
        cb = cc.cb if ctx.balance else (0, 0)
        gx = K.norm_bwd(ctx.nw, g0.contiguous(), x_in, r, cc.n, go_row0_only=True, c=c, cb=cb)
        if ctx.balance:
            _balance_bwd(gx, cc)
        return gx, None, None, None


def enable_lean(backbone):
    """attach the lean forward's frozen weights to a fused (enable_fused) merged UMA-s backbone"""
    if getattr(backbone, "_lean", None) is not None:
        return backbone._lean
    fbs = backbone._dynamis_fused
    dev = next(backbone.parameters()).device
    assert backbone.spin_channel_end <= backbone.spin_channel_start, "lean path: spin-balanced channels unsupported"
    assert backbone.charge_channel_end > backbone.charge_channel_start
    from dynamis_model.nnp.uma_fused.edge_mlp_ops import RadialW
    from dynamis_model.nnp.uma_fused.geo_ops import GeoW, supported as geo_supported
    assert geo_supported(backbone), (
        "lean path: needs the fixed Wigner frame (deterministic item 'gamma0', the default), quaternion Wigner, "
        "lmax = mmax = 2 and the polynomial envelope (uma-s); use compile=True otherwise")
    backbone._lean = dict(layers=[LeanLayer(b, fb, dev) for b, fb in zip(backbone.blocks, fbs)],
                          final=NormW(backbone.norm, dev), csd=None, radial=RadialW(backbone, dev),
                          geo=GeoW(backbone, dev))
    return backbone._lean


def lean_forward(self, data_dict):
    """DistributedESCNMDBackbone.forward for the lean path (single system, external graph filtered to owned targets;
    on several ranks every layer pushes its norm_1 output). Returns node_embedding [n, 1, C] (l=0 row of the final
    norm, owned rows)."""
    from dynamis_model.nnp import uma as U
    from dynamis_model.nnp.uma_fused.ede_fused import edge_degree_scatter_fused
    from dynamis_model.nnp.uma_fused.edge_block import hbuf_for
    from dynamis_model.nnp.uma_fused.edge_mlp_ops import RadialFn
    from dynamis_model.nnp.uma_fused.geo_ops import GeoFn
    lean = self._lean
    an = data_dict["atomic_numbers"].long()
    data_dict["atomic_numbers"] = an
    data_dict["atomic_numbers_full"] = an
    data_dict["batch_full"] = data_dict["batch"]
    assert len(data_dict["natoms"]) == 1, "lean path: one system per call"
    if lean["csd"] is None:
        # charge / spin / dataset are fixed in MD: computed once (eagerly, outside any capture: the dataset lookup
        # copies host data)
        lean["csd"] = self.csd_embedding(charge=data_dict["charge"], spin=data_dict["spin"],
                                         dataset=data_dict.get("dataset", default=None)).detach()
    csd = lean["csd"]
    N = an.shape[0]
    nl = data_dict["num_local"] if "num_local" in data_dict else N
    n = int(nl.item()) if isinstance(nl, torch.Tensor) else int(nl)
    n = N if n <= 0 else n
    self.num_local = n
    if not self.regress_config.direct_forces and (self.regress_config.forces or self.regress_config.stress):
        data_dict["pos"].requires_grad_(True)
    # regress_config.stress may be set (UMA checkpoints): Dynamis' head (MaskedHeadWrapper) only differentiates the
    # energy w.r.t. pos, so the cell needs no gradient here
    ei = data_dict["edge_index"]
    # as the compiled path: every rank of a multi-rank run pushes and all-reduces, also one without ghost atoms
    multi = self._feature_exchanger is not None and U._needs_exchange()
    assert n == N or "edges_local_only" in data_dict, "lean path: edges must target owned atoms"
    pos = data_dict["pos"]
    shifts = data_dict["cell_offsets"].to(data_dict["cell"].dtype) @ data_dict["cell"].squeeze(0)
    # distance, Wigner D and envelope-scaled inverse: fused kernels with a hand-written backward (geo_ops)
    dist_e, wigner, wigi_env = GeoFn.apply(pos, ei[0], ei[1], shifts, lean["geo"])
    # the 4 layer radial MLPs (last hidden h; fc3 is inside the fused edge op) + the EDE radial MLP, fused; each
    # layer's h goes straight into its edge op's fixed-address buffer (no copy in edge_block._fwd)
    hbufs = [hbuf_for(L.fb, ei, N) for L in lean["layers"]]
    *radial, radial_ede = RadialFn.apply(dist_e, an, ei[0], ei[1], lean["radial"], hbufs)

    C = self.sphere_channels
    sys = csd[0].contiguous()
    x = torch.zeros(n, self.sph_feature_size, C, device=pos.device, dtype=pos.dtype)
    x[:, 0, :] = self.sphere_embedding(an[:n]) + sys
    ede = self.edge_degree_embedding
    x = edge_degree_scatter_fused(x, radial_ede, wigi_env, ei[1], ede.m_0_num_coefficients, ede.sphere_channels,
                                  ede.rescale_factor)

    cb = (self.charge_channel_start, self.charge_channel_end)
    tgt = data_dict["charge"].to(x.dtype).reshape(1)
    nat = data_dict["num_global"].to(x.dtype).reshape(1) if "num_global" in data_dict else \
        data_dict["natoms"].to(x.dtype).reshape(1)
    cc = CallCtx(n, ei, cb, tgt, nat, sys,
                 exchanger=self._feature_exchanger if multi else None,
                 part_info=self._distributed_state.local_partition_info if multi else None,
                 slots="slot_push" in U._UMA_OPT)
    for i, L in enumerate(lean["layers"]):
        x = _LayerFn.apply(x, radial[i], wigner, wigi_env, L, cc, i > 0, i)
    out0 = _FinalNormFn.apply(x, lean["final"], cc, True)
    return {"node_embedding": out0.view(n, 1, C), "batch": data_dict["batch"]}
