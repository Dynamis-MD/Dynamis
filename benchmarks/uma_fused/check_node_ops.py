"""Numerics check of the lean path's node kernels (uma_fused/node_ops) against the patched fairchem modules
(fairchem_patches rms_sh norm, fp16_patches SpectralAtomwise) of uma-s-1p2, forward and backward, no edge op:

  reference  xc = x - c (l=0 row, charge channels); h = norm_1(xc) + sys; x1 = m + xc; x2 = x1 + atom_wise(norm_2(x1));
             y0 = final_norm(x2 - c2)[:, 0]            (autograd for d/dx, d/dm with random upstream gradients)
  lean       the same with node_ops kernels and hand-written backward (as lean_backbone._LayerFn, minus edge op/push)

    python benchmarks/uma_fused/check_node_ops.py [--n 3000]
Prints max |diff| / max |ref| per tensor; exits 1 above the tolerances."""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    from fairchem.core.calculate.pretrained_mlip import get_predict_unit
    from fairchem.core.units.mlip_unit import InferenceSettings
    from dynamis_model.nnp.uma_fused.fairchem_patches import patch_rms_norm_sh, patch_spectral_atomwise
    from dynamis_model.nnp.uma_fused.fp16_patches import patch_node
    from dynamis_model.nnp.uma_fused import node_ops as K
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    s = InferenceSettings(tf32=True, merge_mole=False, compile=False, activation_checkpointing=False,
                          external_graph_gen=True)
    bb = get_predict_unit("uma-s-1p2", device="cuda", inference_settings=s).model.module.backbone
    bb.to(dev)   # the predict unit moves the model lazily
    blk = bb.blocks[1]
    for mod in (blk.norm_1, blk.norm_2, bb.norm):
        assert patch_rms_norm_sh(mod)
    assert patch_spectral_atomwise(blk.atom_wise)
    assert patch_node(blk.atom_wise, {"node"})
    for p in bb.parameters():
        p.requires_grad_(False)

    from dynamis_model.nnp.uma_fused.lean_backbone import LeanLayer
    L = LeanLayer(blk, None, dev)
    nf = K.NormW(bb.norm, dev)
    n, C = a.n, 128
    cb = (bb.charge_channel_start, bb.charge_channel_end)
    x = (torch.randn(n, 9, C, device=dev) * 2.0).requires_grad_(True)
    m = (torch.randn(n, 9, C, device=dev) * 0.5).requires_grad_(True)
    sys_row = torch.randn(C, device=dev) * 0.3
    tgt = torch.tensor([1.0], device=dev)
    nat = torch.tensor([float(n)], device=dev)
    gh = torch.randn(n, 9, C, device=dev)
    gy = torch.randn(n, C, device=dev)

    def corr(t):
        s_ = t[:, 0, cb[0]:cb[1]].sum(0)
        return (s_ - tgt) / nat

    # ---------------- reference (autograd)
    c = corr(x)
    xc = x - torch.nn.functional.pad(c, (cb[0], C - cb[1])).view(1, 1, C) * (torch.arange(9, device=dev) == 0).view(1, 9, 1)
    h_ref = blk.norm_1(xc)
    h_ref = h_ref + torch.nn.functional.pad(sys_row.view(1, 1, C), (0, 0, 0, 8))
    x1 = m + xc
    x2_ref = x1 + blk.atom_wise(blk.norm_2(x1))
    c2 = corr(x2_ref)
    x2c = x2_ref - torch.nn.functional.pad(c2, (cb[0], C - cb[1])).view(1, 1, C) * (torch.arange(9, device=dev) == 0).view(1, 9, 1)
    y_ref = bb.norm(x2c)[:, 0, :]
    loss = (h_ref * gh).sum() + (y_ref * gy).sum()
    gx_ref, gm_ref = torch.autograd.grad(loss, (x, m))

    # ---------------- lean
    with torch.no_grad():
        xd, md = x.detach(), m.detach()
        cl = corr(xd).contiguous()
        h, r1 = K.norm_fwd(L.n1, xd, n, c=cl, cb=cb, sys=sys_row)
        x1l = torch.empty(n, 9, C, device=dev)
        z16, r2 = K.norm_fwd(L.n2, xd, n, c=cl, cb=cb, add=md, x1=x1l, out_mmajor=True, out_f16=True)
        glin = torch.addmm(L.bg16, z16[0], L.Wg16.t())
        u = K.so3_mm(z16, L.W1_16, n)
        act = K.gate_fwd(u, glin, L.b1, n)
        v = K.so3_mm(act, L.W2_16, n)
        x2 = K.resid_fwd(x1l, v, L.b2, n)
        c2l = corr(x2).contiguous()
        y, r3 = K.norm_fwd(nf, x2, n, c=c2l, cb=cb, row0_only=True)
        # backward: final norm (+ its balance) -> d x2
        g_x2 = K.norm_bwd(nf, gy, x2, r3, n, go_row0_only=True, c=c2l, cb=cb)
        gc = -g_x2[:, 0, cb[0]:cb[1]].sum(0)
        g_x2[:, 0, cb[0]:cb[1]] += (gc / nat).view(1, -1)
        gv = K.to_mmajor16(g_x2, n)
        ga = K.so3_mm(gv, L.W2_16, n, transpose_w=False)
        gu, gg = K.gate_bwd(ga, u, glin, L.b1, n)
        gz = K.so3_mm(gu, L.W1_16, n, transpose_w=False)
        gz0b = torch.mm(gg, L.Wg16)
        gm = K.norm_bwd(L.n2, gz, x1l, r2, n, go_mmajor=True, go0=gz0b, res=g_x2)
        gm_lean = gm.clone()
        gx = K.norm_bwd(L.n1, gh, xd, r1, n, c=cl, cb=cb, res=gm, gx=gm)
        gc = -gx[:, 0, cb[0]:cb[1]].sum(0)
        gx[:, 0, cb[0]:cb[1]] += (gc / nat).view(1, -1)

    bad = False
    for name, got, ref, tol in (("h", h, h_ref, 1e-5), ("x2", x2, x2_ref, 2e-3), ("y0", y, y_ref, 2e-3),
                                ("d m", gm_lean, gm_ref, 5e-3), ("d x", gx, gx_ref, 5e-3)):
        ref = ref.detach()
        err = (got.float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-30)
        rms = ((got.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        ok = err <= tol
        bad |= not ok
        print(f"{name:4s} max|diff|/max|ref| {err:.2e}  rms rel {rms:.2e}  (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")
    # timing of the lean node kernels vs the reference modules (fwd only, n atoms)
    for nn_ in (a.n, 32768):
        xb = torch.randn(nn_, 9, C, device=dev)
        def lean_fwd():
            h_, _ = K.norm_fwd(L.n1, xb, nn_, sys=sys_row)
            x1_ = torch.empty(nn_, 9, C, device=dev)
            z_, _ = K.norm_fwd(L.n2, xb, nn_, add=xb, x1=x1_, out_mmajor=True, out_f16=True)
            g_ = torch.addmm(L.bg16, z_[0], L.Wg16.t())
            u_ = K.so3_mm(z_, L.W1_16, nn_)
            a_ = K.gate_fwd(u_, g_, L.b1, nn_)
            v_ = K.so3_mm(a_, L.W2_16, nn_)
            return K.resid_fwd(x1_, v_, L.b2, nn_)
        def ref_fwd():
            with torch.no_grad():
                blk.norm_1(xb)
                x1_ = xb + xb
                return x1_ + blk.atom_wise(blk.norm_2(x1_))
        for nm, f in (("lean", lean_fwd), ("ref eager", ref_fwd)):
            for _ in range(3):
                f()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(20):
                f()
            e1.record()
            torch.cuda.synchronize()
            print(f"node fwd n={nn_}: {nm:10s} {e0.elapsed_time(e1) / 20:.3f} ms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
