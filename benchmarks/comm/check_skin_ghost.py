"""1-GPU check of SkinNeighborList on a domain-decomposition layout (owned rows + halo ghost rows + pad rows).

    python benchmarks/comm/check_skin_ghost.py [--system ch4_2k_mixed] [--data-dir DIR] [--skin 0.5] [--steps 60]

Builds a synthetic partition of a real system on one GPU: owned = atoms with x < L / 4, ghosts = the other atoms
within cutoff + halo margin of an owned atom (raw, unwrapped positions, like Dynamis' pushed ghosts), then pad rows
(copies of row 0, as PaddedGPUDirectExchanger). Random-walk steps (sigma per step) move every row; at every step the
skin list (n_rows = owned + ghosts, n_tgt = owned) must equal the exact radius graph on the same rows restricted to
owned targets: same (source, target, cell offset) set, edges grouped by target, padding self-loops only on owned rows,
E_cap edges in total. Midway the halo changes (a third of the ghosts dropped, new token) -> must rebuild.
A pair at |d - cutoff| < 1e-4 A may differ (fp rounding of the two distance computations); counted separately.
"""
import argparse
import os
import re

import torch


def read_xyz(path):
    with open(path) as f:
        n = int(f.readline())
        hdr = f.readline()
        L = [float(x) for x in re.search(r'Lattice="([^"]+)"', hdr).group(1).split()]
        xyz = [list(map(float, f.readline().split()[1:4])) for _ in range(n)]
    return torch.tensor(xyz, dtype=torch.float32), torch.tensor(L, dtype=torch.float32).view(3, 3)


def radius(pos, cell, r):
    from dynamis_state import radius_graph_pbc_cuda
    d = type("Data", (object,), {"pos": pos, "cell": cell[None], "natoms": [pos.shape[0]],
                                 "pbc": torch.tensor([[True, True, True]], device=pos.device)})()
    ei, off, _ = radius_graph_pbc_cuda(data=d, radius=r, max_num_neighbors_threshold=0,
                                       enforce_max_neighbors_strictly=False)
    return ei, off


def edge_set(ei, off):
    o = off.round().long()
    k = torch.stack([ei[0], ei[1], o[:, 0], o[:, 1], o[:, 2]], 1).cpu().tolist()
    return set(map(tuple, k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="ch4_2k_mixed")
    ap.add_argument("--data-dir", default=os.environ.get("DYNAMIS_DATA_DIR"),
                    help="directory with <system>.xyz (default: $DYNAMIS_DATA_DIR)")
    ap.add_argument("--cutoff", type=float, default=6.0)
    ap.add_argument("--skin", type=float, default=0.5)
    ap.add_argument("--halo-margin", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.03, help="random-walk step (A) per call")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--pad-rows", type=int, default=40)
    args = ap.parse_args()
    if not args.data_dir and not args.system.endswith(".xyz"):
        ap.error("--data-dir (or $DYNAMIS_DATA_DIR) is required")

    from dynamis_model.nnp.uma_fused.dynamis_fused import SkinNeighborList
    from dynamis_model.nnp.uma_fused.graphed_predict import PAD_CELLS

    dev = torch.device("cuda")
    torch.manual_seed(0)
    pos_all, cell = read_xyz(os.path.join(args.data_dir, args.system + ".xyz"))
    pos_all, cell = pos_all.to(dev), cell.to(dev)
    Lx = float(cell[0, 0])

    def layout(drop_frac=0.0):
        owned = torch.nonzero(pos_all[:, 0] < Lx / 4).view(-1)
        ei, _ = radius(pos_all, cell, args.cutoff + args.halo_margin)
        is_owned = torch.zeros(pos_all.shape[0], dtype=torch.bool, device=dev)
        is_owned[owned] = True
        src = ei[0][is_owned[ei[1]] & ~is_owned[ei[0]]]
        ghosts = torch.unique(src)
        if drop_frac:
            g = torch.Generator(device="cpu").manual_seed(1)
            ghosts = ghosts[torch.randperm(ghosts.numel(), generator=g)[int(drop_frac * ghosts.numel()):].to(dev)]
            ghosts = ghosts.sort().values
        rows = torch.cat([owned, ghosts])
        return rows, owned.numel()

    rows, n_tgt = layout()
    n_rows = rows.numel()
    print(f"{args.system}: N {pos_all.shape[0]}  owned {n_tgt}  ghosts {n_rows - n_tgt}  pad rows {args.pad_rows}")
    nl = SkinNeighborList(args.cutoff, args.skin, pad=1.01)
    walk = torch.zeros_like(pos_all)
    fails = near = 0
    token = 1
    for step in range(args.steps):
        if step == args.steps // 2:            # halo rebuild: new ghost set / row order, same padded row count
            rows, n_tgt = layout(drop_frac=0.33)
            n_rows = rows.numel()
            token += 1
            print(f"step {step}: halo change -> owned {n_tgt} ghosts {n_rows - n_tgt}")
        walk += args.sigma * torch.randn_like(walk)
        p_real = (pos_all + walk)[rows]
        n_full = n_rows + args.pad_rows
        pos = torch.cat([p_real, p_real[:1].expand(n_full - n_rows, 3)])   # padded layout
        b0 = nl.stats["builds"]
        ei, off, E_cap, E = nl(pos, cell[None], torch.tensor([[True] * 3], device=dev), n_rows=n_rows, n_tgt=n_tgt,
                               token=token)
        rebuilt = nl.stats["builds"] > b0
        # --- structure: E_cap edges, grouped by target, padding only on owned rows
        assert ei.shape[1] == E_cap and off.shape[0] == E_cap
        t = ei[1]
        nseg = int((t[1:] != t[:-1]).sum()) + 1
        assert nseg == int(t.unique().numel()), "not grouped by target"
        assert int(t.max()) < n_tgt, "edge / padding on a non-owned row"
        is_pad = (off == PAD_CELLS).all(1)
        assert bool((ei[0][is_pad] == ei[1][is_pad]).all()), "padding edge is not a self-loop"
        assert int((~is_pad).sum()) == E, (int((~is_pad).sum()), E)
        # --- content vs the exact list on the same rows
        rei, roff = radius(p_real, cell, args.cutoff)
        k = rei[1] < n_tgt
        ref = edge_set(rei[:, k], roff[k])
        got = edge_set(ei[:, ~is_pad], off[~is_pad])
        diff = ref ^ got
        n_bad = 0
        for (s, tt, a, b, c) in diff:
            v = p_real[s] - p_real[tt] + torch.tensor([a, b, c], dtype=torch.float32, device=dev) @ cell
            if abs(float(v.norm()) - args.cutoff) < 1e-4:
                near += 1
            else:
                n_bad += 1
        fails += n_bad
        if step % 10 == 0 or rebuilt or n_bad:
            print(f"step {step:3d}  E {E:7d}  E_cap {E_cap:7d}  rebuilt {int(rebuilt)}  missing {len(ref - got)}  "
                  f"extra {len(got - ref)}  bad {n_bad}")
    print(f"stats {nl.stats}  boundary pairs {near}")
    print("PASS" if fails == 0 and nl.stats["builds"] >= 3 else f"FAIL ({fails} wrong pairs, builds {nl.stats['builds']})")


if __name__ == "__main__":
    main()
