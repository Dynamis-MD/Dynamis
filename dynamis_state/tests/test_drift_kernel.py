"""write_drift_flag against the torch fallback in SimState.write_local_drift_flag."""

import pytest
import torch

from dynamis_state.dynamis_state_impl import write_drift_flag

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _reference(cur, ref, vel, prev, threshold, dt):
    disp = (cur - ref).norm(dim=1)
    reach = disp + dt * (vel.norm(dim=1) + (vel - prev).norm(dim=1))
    return int(reach.max() >= threshold) * 1 + int(disp.max() > threshold) * 2


@requires_cuda
@pytest.mark.parametrize("n", [0, 1, 31, 1000, 300_000])
def test_matches_torch(n):
    g = torch.Generator(device="cuda").manual_seed(n)
    cur = torch.randn(n, 3, device="cuda", generator=g)
    ref = cur + 0.01 * torch.randn(n, 3, device="cuda", generator=g)
    vel = 0.02 * torch.randn(n, 3, device="cuda", generator=g)
    prev = vel + 0.001 * torch.randn(n, 3, device="cuda", generator=g)
    flag = torch.full((1,), 7, dtype=torch.int32, device="cuda")
    if n == 0:
        write_drift_flag(cur, ref, vel, prev.clone(), flag, 0.25, 0.5)
        assert int(flag) == 0
        return
    disp = (cur - ref).norm(dim=1)
    reach = disp + 0.5 * (vel.norm(dim=1) + (vel - prev).norm(dim=1))
    # Thresholds that give each outcome: none, trip only, trip + breach.
    for thr in (float(reach.max()) * 1.01, float(reach.max()) * 0.99, float(disp.max()) * 0.5):
        p = prev.clone()
        write_drift_flag(cur, ref, vel, p, flag, thr, 0.5)
        assert int(flag) == _reference(cur, ref, vel, prev, thr, 0.5), thr
        assert torch.equal(p, vel)


@requires_cuda
def test_single_outlier_atom_is_seen():
    n = 100_000
    cur = torch.zeros(n, 3, device="cuda")
    ref, vel, prev = cur.clone(), cur.clone(), cur.clone()
    cur[n - 7, 2] = 1.0
    flag = torch.zeros(1, dtype=torch.int32, device="cuda")
    write_drift_flag(cur, ref, vel, prev, flag, 0.25, 0.5)
    assert int(flag) == 3
