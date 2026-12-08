"""Numerics check of the lean path's fused radial MLPs (uma_fused/edge_mlp_ops) against the fp16-patched fairchem
modules (unified radial MLP with the radial fold + EDE rad_func) of uma-s-1p2: forward h_i / radial_ede and d/d dist.

    python benchmarks/uma_fused/check_edge_mlp.py [--edges 200000]"""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=int, default=200000)
    ap.add_argument("--atoms", type=int, default=6000)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    from fairchem.core.calculate.pretrained_mlip import get_predict_unit
    from fairchem.core.models.uma.nn.unified_radial import UnifiedRadialMLP
    from fairchem.core.units.mlip_unit import InferenceSettings
    from dynamis_model.nnp.uma_fused.fairchem_patches import patch_unified_radial_hidden
    from dynamis_model.nnp.uma_fused.fp16_patches import patch_ede_radial, patch_radial
    from dynamis_model.nnp.uma_fused import edge_mlp_ops as R
    s = InferenceSettings(tf32=True, merge_mole=False, compile=False, activation_checkpointing=False,
                          external_graph_gen=True)
    bb = get_predict_unit("uma-s-1p2", device="cuda", inference_settings=s).model.module.backbone
    bb.to(dev)
    for p in bb.parameters():
        p.requires_grad_(False)
    um = UnifiedRadialMLP([blk.edge_wise.so2_conv_1.rad_func for blk in bb.blocks]).to(dev)
    assert patch_unified_radial_hidden(um)
    assert patch_radial(um, {"rad1", "rad2"})
    assert patch_ede_radial(bb.edge_degree_embedding, {"ede"})
    bb._unified_radial_mlp = um
    rw = R.RadialW(bb, dev)
    E, N = a.edges, a.atoms
    z = torch.tensor([1, 6], device=dev)[torch.randint(0, 2, (N,), device=dev)]
    ei = torch.randint(0, N, (2, E), device=dev)
    dist = (torch.rand(E, device=dev) * 5.0 + 0.9).requires_grad_(True)
    G = [torch.randn(E, 128, device=dev) for _ in range(rw.L)]
    Gr = torch.randn(E, rw.W3.shape[0], device=dev)

    x_edge = torch.cat((bb.distance_expansion(dist), bb.source_embedding(z[ei[0]]), bb.target_embedding(z[ei[1]])), 1)
    hs_ref = um(x_edge)
    rad_ref = bb.edge_degree_embedding.rad_func(x_edge)
    loss = sum((h * g).sum() for h, g in zip(hs_ref, G)) + (rad_ref * Gr).sum()
    (gd_ref,) = torch.autograd.grad(loss, dist)

    d2 = dist.detach().clone().requires_grad_(True)
    *hs, rad = R.RadialFn.apply(d2, z, ei[0], ei[1], rw)
    loss2 = sum((h * g).sum() for h, g in zip(hs, G)) + (rad * Gr).sum()
    (gd,) = torch.autograd.grad(loss2, d2)

    bad = False
    items = [(f"h_{i}", hs[i], hs_ref[i], 2e-3) for i in range(rw.L)] + [("radial_ede", rad, rad_ref, 2e-3),
                                                                           ("d dist", gd, gd_ref, 5e-3)]
    for name, got, ref, tol in items:
        ref = ref.detach().float()
        err = (got.detach().float() - ref).abs().max().item() / max(ref.abs().max().item(), 1e-30)
        rms = ((got.detach().float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        ok = err <= tol
        bad |= not ok
        print(f"{name:10s} max|diff|/max|ref| {err:.2e}  rms rel {rms:.2e}  (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")

    E2 = 1_100_000
    ei2 = torch.randint(0, N, (2, E2), device=dev)
    dd = torch.rand(E2, device=dev) * 5.0 + 0.9
    G2 = [torch.randn(E2, 128, device=dev) for _ in range(rw.L)]
    Gr2 = torch.randn(E2, rw.W3.shape[0], device=dev)

    def lean():
        hs_, rad_, st = R.radial_fwd(rw, dd, z, ei2[0], ei2[1])
        return R.radial_bwd(rw, dd, st, G2, Gr2)

    def ref():
        d = dd.clone().requires_grad_(True)
        xe = torch.cat((bb.distance_expansion(d), bb.source_embedding(z[ei2[0]]), bb.target_embedding(z[ei2[1]])), 1)
        l_ = sum((h * g).sum() for h, g in zip(um(xe), G2)) + (bb.edge_degree_embedding.rad_func(xe) * Gr2).sum()
        return torch.autograd.grad(l_, d)[0]

    for nm, f in (("lean", lean), ("ref eager", ref)):
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            f()
        e1.record()
        torch.cuda.synchronize()
        print(f"radial MLPs fwd+bwd E={E2}: {nm:10s} {e0.elapsed_time(e1) / 10:.2f} ms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
