"""Numerics check of the lean path's fused edge geometry (uma_fused/geo_ops) against fairchem's eager code
(pos_diff, norm, axis_angle_wigner_hybrid with gamma = 0 and the exact fp32 l=2 kernel, envelope) of uma-s-1p2:
dist, Wigner D, Dinv_env and d/d pos for random upstream gradients. Edge directions include the +-Y poles and the
chart blend region; distances reach beyond the cutoff.

    python benchmarks/uma_fused/check_geo.py [--edges 300000]"""
import argparse
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", type=int, default=300000)
    ap.add_argument("--atoms", type=int, default=20000)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    from fairchem.core.calculate.pretrained_mlip import get_predict_unit
    from fairchem.core.models.uma.common.quaternion import wigner_d_hybrid as WH
    from fairchem.core.units.mlip_unit import InferenceSettings
    from dynamis_model.nnp.det_ops import pos_diff
    from dynamis_model.nnp.uma_fused.fp16_patches import patch_wigner_l2_fp32
    from dynamis_model.nnp.uma_fused import geo_ops as G
    s = InferenceSettings(tf32=True, merge_mole=False, compile=False, activation_checkpointing=False,
                          external_graph_gen=True)
    bb = get_predict_unit("uma-s-1p2", device="cuda", inference_settings=s).model.module.backbone
    bb.to(dev)
    assert patch_wigner_l2_fp32()
    gw = G.GeoW(bb, dev)
    wd = bb.wigner_data
    E, N = a.edges, a.atoms
    cut = float(bb.cutoff)
    # directions: random, + clusters at the poles (+-Y), the blend edges (ey = +-0.9) and the axes; lengths 0.7 .. 1.1 cutoff
    dirs = torch.nn.functional.normalize(torch.randn(E, 3, device=dev, dtype=torch.float64), dim=-1)
    k = E // 10
    for j, ey in enumerate((1.0, -1.0, 0.9, -0.9, 0.0)):
        sl = slice(j * k, (j + 1) * k)
        pert = torch.randn(k, 3, device=dev, dtype=torch.float64) * (10.0 ** -torch.randint(1, 7, (k, 1), device=dev))
        base = torch.zeros(k, 3, device=dev, dtype=torch.float64)
        base[:, 1] = ey
        base[:, 0] = (1 - ey * ey) ** 0.5
        dirs[sl] = torch.nn.functional.normalize(base + pert, dim=-1)
    dirs[:3] = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]], device=dev, dtype=torch.float64)
    length = 0.7 + torch.rand(E, 1, device=dev, dtype=torch.float64) * (1.1 * cut - 0.7)
    vec0 = (dirs * length).float()
    src = torch.randint(0, N, (E,), device=dev)
    tgt = torch.randint(0, N, (E,), device=dev)
    pos = (torch.rand(N, 3, device=dev) * 40.0)
    # shifts chosen so that pos[src] - pos[tgt] + shift = vec0 (up to fp32 rounding)
    shifts = (vec0 - (pos[src] - pos[tgt])).contiguous()
    gdist = torch.randn(E, device=dev)
    gD = torch.randn(E, 9, 9, device=dev)
    gDi = torch.randn(E, 9, 9, device=dev)

    def ref(p):
        vec = pos_diff(p, src, tgt) + shifts
        dist = torch.linalg.norm(vec, dim=-1)
        D, Dinv = WH.axis_angle_wigner_hybrid(vec, 2, gamma=vec.new_zeros(E), coeffs=wd.coeffs, U_blocks=wd.U_blocks,
                                              custom_kernels=wd.custom_kernels)
        env = bb.envelope(dist / bb.cutoff).reshape(-1, 1, 1)
        return dist, D, Dinv * env

    p1 = pos.clone().requires_grad_(True)
    d_ref, D_ref, Di_ref = ref(p1)
    (gp_ref,) = torch.autograd.grad((d_ref * gdist).sum() + (D_ref * gD).sum() + (Di_ref * gDi).sum(), p1)
    p2 = pos.clone().requires_grad_(True)
    d, D, Di = G.GeoFn.apply(p2, src, tgt, shifts, gw)
    (gp,) = torch.autograd.grad((d * gdist).sum() + (D * gD).sum() + (Di * gDi).sum(), p2)
    # fp64 reference of the position gradient (the fp32 references differ from each other by rounding)
    bad = False
    for name, got, r, tol in (("dist", d, d_ref, 1e-6), ("D", D, D_ref, 2e-5), ("Dinv_env", Di, Di_ref, 2e-5),
                              ("d pos", gp, gp_ref, 2e-3)):
        r = r.detach()
        assert torch.isfinite(got).all(), name
        err = (got.detach() - r).abs().max().item() / max(r.abs().max().item(), 1e-30)
        rms = ((got.detach() - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()
        ok = err <= tol
        bad |= not ok
        print(f"{name:9s} max|diff|/max|ref| {err:.2e}  rms rel {rms:.2e}  (tol {tol:.0e})  {'ok' if ok else 'FAIL'}")
    # per-edge gradient d vec (no scatter): isolates the kernel from the summation over edges
    v = (pos[src] - pos[tgt] + shifts).clone().requires_grad_(True)
    dist = torch.linalg.norm(v, dim=-1)
    Dr, Dinv = WH.axis_angle_wigner_hybrid(v, 2, gamma=v.new_zeros(E), coeffs=wd.coeffs, U_blocks=wd.U_blocks,
                                           custom_kernels=wd.custom_kernels)
    env = bb.envelope(dist / bb.cutoff).reshape(-1, 1, 1)
    (gv_ref,) = torch.autograd.grad((dist * gdist).sum() + (Dr * gD).sum() + (Dinv * env * gDi).sum(), v)
    with torch.no_grad():
        _, D2, _, saved = G.geo_fwd(gw, pos, src, tgt, shifts)
        gv = G.geo_bwd(gw, saved, D2, gdist, gD, gDi)
    den = gv_ref.norm(dim=1).clamp_min(1e-3)
    rel = (gv - gv_ref).norm(dim=1) / den
    names = ["+Y pole", "-Y pole", "ey=0.9", "ey=-0.9", "equator", "random"]
    for j, nm in enumerate(names):
        sl = slice(j * k, (j + 1) * k) if j < 5 else slice(5 * k, E)
        print(f"d vec per edge, {nm:8s}: max rel {rel[sl].max().item():.2e}  median {rel[sl].median().item():.2e}")
    ok = rel.max().item() <= 5e-2 and rel.median().item() <= 1e-4
    bad |= not ok
    print(f"d vec per edge: max rel {rel.max().item():.2e} median {rel.median().item():.2e}  {'ok' if ok else 'FAIL'}")

    E2 = 1_100_000
    src2 = torch.randint(0, N, (E2,), device=dev)
    tgt2 = (src2 + 1 + torch.randint(0, N - 1, (E2,), device=dev)) % N
    sh2 = torch.zeros(E2, 3, device=dev)
    pos2 = torch.rand(N, 3, device=dev) * 6.0
    g1, g2, g3 = torch.randn(E2, device=dev), torch.randn(E2, 9, 9, device=dev), torch.randn(E2, 9, 9, device=dev)

    def lean():
        p = pos2.clone().requires_grad_(True)
        d_, D_, Di_ = G.GeoFn.apply(p, src2, tgt2, sh2, gw)
        return torch.autograd.grad((d_ * g1).sum() + (D_ * g2).sum() + (Di_ * g3).sum(), p)[0]

    def eager():
        p = pos2.clone().requires_grad_(True)
        vec = pos_diff(p, src2, tgt2) + sh2
        dist_ = torch.linalg.norm(vec, dim=-1)
        D_, Dinv_ = WH.axis_angle_wigner_hybrid(vec, 2, gamma=vec.new_zeros(E2), coeffs=wd.coeffs,
                                                U_blocks=wd.U_blocks, custom_kernels=wd.custom_kernels)
        Di_ = Dinv_ * bb.envelope(dist_ / bb.cutoff).reshape(-1, 1, 1)
        return torch.autograd.grad((dist_ * g1).sum() + (D_ * g2).sum() + (Di_ * g3).sum(), p)[0]

    for nm, f in (("lean", lean), ("ref eager", eager)):
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(10):
            f()
        e1.record()
        torch.cuda.synchronize()
        print(f"geometry fwd+bwd E={E2} (incl. the 3 test dot products): {nm:10s} {e0.elapsed_time(e1) / 10:.2f} ms")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
