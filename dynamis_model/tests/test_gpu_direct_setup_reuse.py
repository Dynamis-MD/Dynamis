"""GPUDirectExchanger re-setup reuse: buffers / counters / peer mappings are kept while the
halo fits, and pushes stay bitwise equal to PythonNCCLExchanger across a sequence of
re-setups that grow, shrink and overflow the allocated capacity."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from dynamis_state import PartitionMessagePassingInfo
from dynamis_model.comm.exchanger import GPUDirectExchanger, PythonNCCLExchanger

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Need at least 2 CUDA GPUs",
)

F_MAX = 24


def random_topology(seed, world_size, n_local, halo):
    """Global topology: n_local[r] atoms per rank, rank r sends ~halo[r] random atoms to each peer.

    Returns per-rank (n_local, send_offsets, send_local_indices, recv_offsets)."""
    g = torch.Generator().manual_seed(seed)
    sends = {}
    for r in range(world_size):
        for c in range(world_size):
            if r == c:
                sends[(r, c)] = torch.empty(0, dtype=torch.int64)
                continue
            k = min(halo[r] - int(torch.randint(0, 4, (1,), generator=g)), n_local[r])
            sends[(r, c)] = torch.randperm(n_local[r], generator=g)[:k].sort().values
    out = []
    for r in range(world_size):
        so = [0]
        idx = []
        for c in range(world_size):
            idx.append(sends[(r, c)])
            so.append(so[-1] + sends[(r, c)].numel())
        ro = [0]
        for c in range(world_size):
            ro.append(ro[-1] + sends[(c, r)].numel())
        out.append((n_local[r], so, torch.cat(idx), ro))
    return out


def make_info(topo, device):
    n, so, idx, ro = topo
    info = PartitionMessagePassingInfo()
    info.partition_indices = torch.arange(n, dtype=torch.int64, device=device)
    info.send_offsets = torch.tensor(so, dtype=torch.int64, device=device)
    info.send_local_indices = idx.to(device)
    info.recv_offsets = torch.tensor(ro, dtype=torch.int64, device=device)
    return info


# (n_local base, halo base) scale per step: base, grow within headroom, shrink, same,
# overflow (forces reallocation), shrink again, grow within the new headroom.
STEPS = [(1.0, 1.0), (1.1, 1.1), (0.6, 0.5), (0.6, 0.5), (2.5, 2.5), (1.0, 1.0), (2.6, 2.6)]
EXPECT_FULL = [True, False, False, False, True, False, False]
# Each step does 4 forward + 4 backward pushes = 8 generations. With the push-count reset
# threshold forced to 12, every second re-setup crosses it and must take the full path
# (counters re-created at 0): steps 2 and 6 in addition to the overflow at step 4 (which
# is also past the threshold, so n_counter_resets counts steps 2, 4 and 6).
PUSHES_PER_STEP = 8
LOW_THRESHOLD = 12
EXPECT_FULL_LOW = [True, False, True, False, True, False, True]
EXPECT_RESETS_LOW = 3


def _worker(rank, world_size, port, result_dict, counter_threshold, expect_full):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    ex = GPUDirectExchanger(max_feature_dim=F_MAX)
    if counter_threshold is not None:
        ex.counter_reset_threshold = counter_threshold
    ref = PythonNCCLExchanger(max_feature_dim=F_MAX)
    ok = True
    msgs = []
    last_full = 0
    for step, (sn, sh) in enumerate(STEPS):
        n_local = [int(sn * (200 + 37 * r)) for r in range(world_size)]
        halo = [int(sh * (40 + 11 * r)) for r in range(world_size)]
        topo = random_topology(1000 + step, world_size, n_local, halo)
        info = make_info(topo[rank], device)
        full_before = ex.n_full_setups
        ex.setup_exchanger(F_MAX, info, device)
        did_full = ex.n_full_setups > full_before
        if did_full != expect_full[step]:
            ok = False
            msgs.append(f"step {step}: full={did_full}, expected {expect_full[step]}")
        # The generation count restarts at 0 on a full setup and continues on a reuse.
        want = 0 if did_full else PUSHES_PER_STEP * (step - last_full)
        if ex.exchanger.push_count != want:
            ok = False
            msgs.append(f"step {step}: push_count={ex.exchanger.push_count}, expected {want}")
        if did_full:
            last_full = step
        ref.setup_exchanger(F_MAX, info, device)
        n = n_local[rank]
        n_tot = n + topo[rank][3][-1]
        g = torch.Generator(device=device).manual_seed(step * 97 + rank)
        # Several pushes per setup (both slot parities, varying widths <= F_MAX).
        for F in (F_MAX, 3, 1, 17):
            x = torch.randn(n, F, device=device, generator=g)
            y = ex.feature_push_forward(x, info)
            y_ref = ref.feature_push_forward(x, info)
            # Integer-valued grads: index_add sums are exact, so bitwise comparison holds.
            go = torch.randint(-8, 8, (n_tot, F), device=device, generator=g).float()
            gi = ex.feature_push_backward(go, torch.Size([n, F]), info)
            gi_ref = ref.feature_push_backward(go, torch.Size([n, F]), info)
            if not torch.equal(y, y_ref):
                ok = False
                msgs.append(f"step {step} F={F}: forward mismatch")
            if not torch.equal(gi, gi_ref):
                ok = False
                msgs.append(f"step {step} F={F}: backward mismatch")
    torch.cuda.synchronize()
    result_dict[rank] = {
        "ok": ok,
        "msgs": msgs,
        "full": ex.n_full_setups,
        "reused": ex.n_reused_setups,
        "resets": ex.n_counter_resets,
    }
    ex.teardown()
    dist.destroy_process_group()


def _run(world_size, port, counter_threshold=None):
    expect_full = EXPECT_FULL if counter_threshold is None else EXPECT_FULL_LOW
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()
    mp.spawn(
        _worker,
        args=(world_size, port, result_dict, counter_threshold, expect_full),
        nprocs=world_size,
        join=True,
    )
    for rank in range(world_size):
        r = result_dict[rank]
        assert r["ok"], f"rank {rank}: {r['msgs']}"
        assert r["full"] == sum(expect_full)
        assert r["reused"] == len(STEPS) - sum(expect_full)
        assert r["resets"] == (0 if counter_threshold is None else EXPECT_RESETS_LOW)


def test_setup_reuse_bitwise_2gpu():
    _run(2, 29561)


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="Need 4 CUDA GPUs")
def test_setup_reuse_bitwise_4gpu():
    _run(4, 29562)


@pytest.mark.skipif(
    os.environ.get("DYNAMIS_DISABLE_FABRIC") == "1", reason="fabric disabled explicitly"
)
def test_setup_reuse_legacy_ipc_2gpu(monkeypatch):
    """Same sequence on the legacy cudaIpc path (DYNAMIS_DISABLE_FABRIC=1)."""
    monkeypatch.setenv("DYNAMIS_DISABLE_FABRIC", "1")
    _run(2, 29563)


def test_setup_reuse_counter_reset_2gpu():
    """Push-count wrap guard: with the reset threshold forced low, re-setups past it take
    the full path (counters back to 0) and pushes stay bitwise correct across the reset."""
    _run(2, 29564, counter_threshold=LOW_THRESHOLD)
