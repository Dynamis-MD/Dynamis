"""16-bit (FP16) GEMMs for the non-edge-block parts of uma-s-1p2 + exact fp32 l=2 Wigner.

Per-instance monkeypatches (frozen weights, cast once at patch time). Every patched Linear runs FP16 x FP16 operands
with fp32 accumulation (cuBLAS reduced-precision split-K reduction disabled, see apply_all) and FP16 output;
LayerNorm / SiLU / reductions / geometry stay fp32 math; the backward is plain autograd through the casts.

Parts (``UMAModel(fp16_parts=...)``, default "all,wig32"): comma list of rad1 (unified radial fc1 288->4x128), rad2
(radial fc2 128->128, x4), ede (edge_degree_embedding rad_func except its last Linear), node (SpectralAtomwise gate
Linear + SO3_Linear_1/2 bmm), wig32 (exact fp32 l=2 Wigner, wigner_l2.py); "all" = rad1,rad2,ede,node; "off" = none.
"""
import types

import torch
import torch.nn.functional as F

DT = torch.float16


def parse_parts(spec: str) -> set:
    parts = {p for p in spec.split(",") if p and p not in ("off", "none", "0")}
    if "all" in parts:
        parts |= {"rad1", "rad2", "ede", "node"}
    return parts


def lin16(x, w16, b16):
    return F.linear(x.to(w16.dtype), w16, b16)


def _c(t):
    return t.detach().to(DT).contiguous()


# ---------------- unified radial MLP (radial fold: returns hidden h [E,128] fp32) ----------------
def _rad_forward(self, x):
    if self._w1_16 is not None:
        h_all = lin16(x, self._w1_16, self._b1_16)
    else:
        h_all = F.linear(x, self.W1_cat, self.b1_cat)
    h_per_layer = h_all.split(self.hidden_features, dim=1)
    return [self.umas_radial_mlp(h_per_layer[i], i) for i in range(self.num_layers)]


def _rad_hidden(self, h, i):
    H = self.hidden_features
    h = F.silu(F.layer_norm(h.float(), (H,), self.ln1_weight[i], self.ln1_bias[i], self.ln_eps))
    if self._w2_16 is not None:
        h = lin16(h, self._w2_16[i], self._b2_16[i])
    else:
        h = F.linear(h, self.fc2_weight[i], self.fc2_bias[i])
    return F.silu(F.layer_norm(h.float(), (H,), self.ln2_weight[i], self.ln2_bias[i], self.ln_eps))


def patch_radial(um, parts) -> bool:
    """needs the radial fold (umas_radial_mlp returns the hidden h); replaces it + forward"""
    if type(um).__name__ != "UnifiedRadialMLP" or not ({"rad1", "rad2"} & parts):
        return False
    um._w1_16, um._b1_16 = (_c(um.W1_cat), _c(um.b1_cat)) if "rad1" in parts else (None, None)
    um._w2_16 = [_c(um.fc2_weight[i]) for i in range(um.num_layers)] if "rad2" in parts else None
    um._b2_16 = [_c(um.fc2_bias[i]) for i in range(um.num_layers)] if "rad2" in parts else None
    um.forward = types.MethodType(_rad_forward, um)
    um.umas_radial_mlp = types.MethodType(_rad_hidden, um)
    return True


# ---------------- edge_degree_embedding rad_func ----------------
def _radialmlp16_forward(self, x):
    h = x
    for m, (w16, b16) in zip(self.net, self._wb16):
        if isinstance(m, torch.nn.Linear) and w16 is None:   # last Linear kept TF32 (fp32 radial for ede_fused)
            h = F.linear(h.float(), m.weight, m.bias)
        elif isinstance(m, torch.nn.Linear):
            h = lin16(h, w16, b16)
        elif isinstance(m, torch.nn.LayerNorm):
            h = F.layer_norm(h.float(), m.normalized_shape, m.weight, m.bias, m.eps)
        else:
            h = m(h)
    return h.float()


def patch_ede_radial(ede, parts) -> bool:
    if "ede" not in parts:
        return False
    rf = ede.rad_func
    rf._wb16 = [(_c(m.weight), _c(m.bias)) if isinstance(m, torch.nn.Linear) else (None, None) for m in rf.net]
    rf._wb16[-1] = (None, None)   # ede_fused reads fp32 radial / writes fp32 d radial: last layer stays fp32 (TF32)
    rf.forward = types.MethodType(_radialmlp16_forward, rf)
    return True


# ---------------- node: SpectralAtomwise (gate Linear + SO3 linears) ----------------
def _so3_16_forward(self, x):
    w = torch.index_select(self._w16, 0, self.expand_index)          # [9, Cout, Cin]
    out = torch.bmm(x.to(DT).transpose(0, 1), w.transpose(1, 2))   # [9, N, Cout], fp32 accumulate
    out = out.transpose(0, 1).float().contiguous()
    out[:, 0:1, :] = out.narrow(1, 0, 1) + self.bias.view(1, 1, self.out_features)
    return out


def _spectral16_forward(self, x):
    g = lin16(x[:, 0, :], self._g16w, self._g16b).float()
    gating_scalars = self.scalar_mlp[1:](g).unsqueeze(1)
    x = self.so3_linear_1(x)
    x = self.act(gating_scalars, x)
    return self.so3_linear_2(x)


def patch_node(aw, parts) -> bool:
    if "node" not in parts or type(aw).__name__ != "SpectralAtomwise":
        return False
    lin0 = aw.scalar_mlp[0]
    aw._g16w, aw._g16b = _c(lin0.weight), _c(lin0.bias)
    for s in (aw.so3_linear_1, aw.so3_linear_2):
        s._w16 = _c(s.weight)
        s.forward = types.MethodType(_so3_16_forward, s)
    aw.forward = types.MethodType(_spectral16_forward, aw)
    return True


def apply_all(pred_or_backbone, spec: str = "all,wig32") -> list:
    """Patch the backbone's non-edge GEMMs to 16-bit operands (per instance) for the parts in ``spec``.
    Process-wide side effect (unless spec selects nothing): cuBLAS reduced-precision split-K reductions for FP16 / BF16
    GEMMs are switched off (torch.backends.cuda.matmul.allow_{fp16,bf16}_reduced_precision_reduction = False), so the
    patched GEMMs accumulate in fp32 end to end; this also applies to other FP16 / BF16 matmuls of the process."""
    parts = parse_parts(spec)
    if not parts:
        return []
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    bb = getattr(pred_or_backbone, "model", None)
    bb = bb.module.backbone if bb is not None else pred_or_backbone
    done = []
    if patch_radial(bb._unified_radial_mlp, parts):
        done.append("rad1" if "rad1" in parts else "")
        done.append("rad2" if "rad2" in parts else "")
    if patch_ede_radial(bb.edge_degree_embedding, parts):
        done.append("ede")
    if "node" in parts:
        assert all(patch_node(b.atom_wise, parts) for b in bb.blocks)
        done.append("node")
    if "wig32" in parts and patch_wigner_l2_fp32():
        done.append("wig32")
    return [d for d in done if d]


# ---------------- exact fp32 l=2 Wigner (default): no GEMM -> no TF32 ----------------
def patch_wigner_l2_fp32() -> bool:
    """fairchem's l=2 Wigner einsum (a TF32 GEMM under allow_tf32: ~1e-3 relative error in D) -> the hand-written
    Triton fwd / bwd custom op of wigner_l2.py (exact fp32, deterministic)"""
    from dynamis_model.nnp.uma_fused.wigner_l2 import quaternion_to_wigner_d_l2_triton as fn
    import fairchem.core.models.uma.common.quaternion.wigner_d_hybrid as wh
    wh.quaternion_to_wigner_d_l2_einsum = fn
    return True
