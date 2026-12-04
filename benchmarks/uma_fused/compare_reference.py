"""Compare dist_bench --dump files against fp32_reference.py references (docs/uma_fused/README.md section 4).

    python benchmarks/uma_fused/compare_reference.py <ref.npz> <dump.npz> [<dump.npz> ...]

Prints per dump: dE (eV), dE/atom, forces relative ||dF|| / ||F_ref||, max |dF| (eV/A). A dump holds the forces
ordered by global vertex id (= file order), like the reference.
"""
import argparse

import numpy as np


def metrics(F, E, Fr, Er):
    d = F - Fr
    return E - Er, np.linalg.norm(d) / np.linalg.norm(Fr), np.abs(d).max()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("dumps", nargs="+")
    args = ap.parse_args()
    r = np.load(args.ref)
    print(f"{'dump':<40}{'N':>8}{'dE eV':>10}{'dE/atom':>11}{'F rel':>10}{'F max':>9}")
    for f in args.dumps:
        d = np.load(f)
        assert (d["vid"] == np.arange(len(d["vid"]))).all(), f"{f}: vertex ids not 0..N-1"
        dE, fr, fm = metrics(d["forces"], float(d["energy"]), r["forces"], float(r["energy"]))
        n = len(d["vid"])
        print(f"{f[-40:]:<40}{n:>8}{dE:>+10.3f}{dE / n:>+11.2e}{fr:>10.2e}{fm:>9.1e}")


if __name__ == "__main__":
    main()
