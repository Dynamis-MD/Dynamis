"""Synthetic dense carbon structures for the fused UMA-s tests of targets with more than 128 neighbours (issue #187).

All configurations have the same 1728 atoms in a cubic periodic box of 25 A (cutoff 6 A):

    A        stretched diamond lattice (C-C 1.80 A) + noise: 93 .. 104 neighbours per atom
    A2       A with 48 atoms moved to interstitial sites around one point: 26 atoms get 129 .. 148 neighbours, the
             edge count changes by +0.4 % only (inside every edge capacity: no re-allocation / re-capture)
    B        slab of compressed diamond (C-C 1.35 A) with 16 % vacancies: 105 .. 228 neighbours
    C        thinner, denser slab (C-C 1.20 A): 149 .. 273 neighbours (every atom above 128)

numpy only (no GPU); `degrees` is the brute-force neighbour count used to check these numbers.
"""
import numpy as np

SIDE = 25.0
CUTOFF = 6.0
_BASIS = np.array([(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0),
                   (.25, .25, .25), (.25, .75, .75), (.75, .25, .75), (.75, .75, .25)])
_INTERSTITIAL = np.array([(.5, .5, .5), (.5, 0, 0), (0, .5, 0), (0, 0, .5),
                          (.75, .75, .75), (.75, .25, .25), (.25, .75, .25), (.25, .25, .75)])


def _lattice(nx, ny, nz, a, basis=_BASIS):
    g = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"), -1).reshape(-1, 1, 3)
    return ((g + basis[None]) * a).reshape(-1, 3)


def degrees(pos, side=SIDE, cutoff=CUTOFF):
    """neighbours of every atom inside the cutoff (minimum image; side > 2 * cutoff)"""
    d = pos[:, None] - pos[None]
    d -= side * np.round(d / side)
    return ((d ** 2).sum(-1) < cutoff * cutoff).sum(1) - 1


def configs(seed=0):
    """dict name -> positions [1728, 3] float64 (A)"""
    rng = np.random.default_rng(seed)
    n = 6
    a = _lattice(n, n, n, SIDE / n) + rng.uniform(-0.15, 0.15, (8 * n ** 3, 3))
    num = len(a)
    out = {"A": a}
    # A2: 48 scattered atoms (far from the centre) -> the 48 interstitial sites nearest to the centre
    k = 48
    ctr = np.full(3, SIDE / 2 + 0.3)
    sites = _lattice(n, n, n, SIDE / n, _INTERSTITIAL)
    pick = sites[np.argsort(np.linalg.norm(sites - ctr, axis=1))[:k]]
    dist = np.linalg.norm((a - ctr) - SIDE * np.round((a - ctr) / SIDE), axis=1)
    moved = np.argsort(-dist)[::7][:k]
    a2 = a.copy()
    a2[moved] = pick + rng.uniform(-0.1, 0.1, (k, 3))
    out["A2"] = a2
    for name, nb, nx in (("B", 8, 4), ("C", 9, 3)):
        s = _lattice(nx, nb, nb, SIDE / nb)
        keep = np.sort(rng.permutation(len(s))[:num])
        out[name] = s[keep] + rng.uniform(-0.1, 0.1, (num, 3))
    return out


def write_xyz(path, pos, side=SIDE):
    from ase import Atoms
    from ase.io import write
    write(path, Atoms("C" * len(pos), positions=pos, cell=[side] * 3, pbc=True))
