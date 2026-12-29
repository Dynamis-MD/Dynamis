"""
Test GPUDirectExchanger forward and backward passes on 2 GPUs.

Uses torch.multiprocessing to spawn 2 processes, each on a different GPU.
Each rank has N_local atoms with F features. A PartitionMessagePassingInfo
struct carries the CSR halo maps. After feature_push_forward, each rank's
ghost region should contain the correct features from the peer; after
feature_push_backward, gradients should accumulate correctly.
"""

import os
import socket
import time
import pytest
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from dynamis_state import PartitionMessagePassingInfo
from dynamis_model.comm import drift_flags
from dynamis_model.comm.exchanger import GPUDirectExchanger, PaddedGPUDirectExchanger

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Need at least 2 CUDA GPUs",
)

# Local atom count per rank for the 2-rank test topology.
N_LOCAL = (50, 60)


def _build_partition_info(rank, world_size, device):
    """Build a PartitionMessagePassingInfo for a 2-rank test topology.

    Rank 0 sends atoms [0,2,4,6,8]    (5 atoms) to rank 1.
    Rank 1 sends atoms [1,3,5,7,9,11] (6 atoms) to rank 0.

    The global_send_recv_matrix is fully populated (as if all-reduced):
        matrix[r][c] = number of atoms rank r sends to rank c
    """
    info = PartitionMessagePassingInfo()

    # Local (owned) atom indices for this partition. Production partitioners
    # always populate this; GPUDirectExchanger.setup_exchanger reads
    # len(partition_indices) to size the IPC halo buffer.
    info.partition_indices = torch.arange(
        N_LOCAL[rank], dtype=torch.int64, device=device
    )

    # [world_size, world_size]: matrix[sender][receiver] = atom count
    gsrm = torch.zeros(world_size, world_size, dtype=torch.int64, device=device)
    gsrm[0, 1] = 5  # rank 0 → rank 1
    gsrm[1, 0] = 6  # rank 1 → rank 0
    info.global_send_recv_matrix = gsrm

    if rank == 0:
        # send_offsets[r] = start index in send_local_indices for data to rank r
        info.send_offsets = torch.tensor([0, 0, 5], dtype=torch.int64, device=device)
        info.send_local_indices = torch.tensor(
            [0, 2, 4, 6, 8], dtype=torch.int64, device=device
        )
        info.recv_offsets = torch.tensor([0, 0, 6], dtype=torch.int64, device=device)
    else:
        info.send_offsets = torch.tensor([0, 6, 6], dtype=torch.int64, device=device)
        info.send_local_indices = torch.tensor(
            [1, 3, 5, 7, 9, 11], dtype=torch.int64, device=device
        )
        info.recv_offsets = torch.tensor([0, 5, 5], dtype=torch.int64, device=device)

    return info


def _worker_forward_backward(rank, world_size, result_dict):
    """Worker: test GPUDirectExchanger forward and backward passes."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29500",
        rank=rank,
        world_size=world_size,
    )

    F = 16
    n_local = N_LOCAL[rank]

    partition_info = _build_partition_info(rank, world_size, device)

    total_recv = int(partition_info.global_send_recv_matrix.sum(dim=0)[rank].item())

    # Features: deterministic values so we can verify ghost correctness.
    # atom i on rank r has value r * 1000 + i in every feature channel.
    local_features = torch.zeros(n_local, F, dtype=torch.float32, device=device)
    for i in range(n_local):
        local_features[i, :] = rank * 1000.0 + i

    exchanger = GPUDirectExchanger()

    # --- Forward pass ---
    output = exchanger.feature_push_forward(local_features, partition_info)
    torch.cuda.synchronize()

    # Output shape must be [n_local + total_recv, F]
    expected_shape = (n_local + total_recv, F)
    shape_ok = output.shape == torch.Size(expected_shape)

    # Local region must be unchanged
    local_ok = torch.allclose(output[:n_local], local_features)

    # Ghost region: each ghost slot should contain the sender's value
    ghost = output[n_local:]
    if rank == 0:
        # Received atoms [1,3,5,7,9,11] from rank 1 (value = 1000 + idx)
        expected_ghost = torch.zeros(6, F, dtype=torch.float32, device=device)
        for i, idx in enumerate([1, 3, 5, 7, 9, 11]):
            expected_ghost[i, :] = 1000.0 + idx
    else:
        # Received atoms [0,2,4,6,8] from rank 0 (value = 0 + idx)
        expected_ghost = torch.zeros(5, F, dtype=torch.float32, device=device)
        for i, idx in enumerate([0, 2, 4, 6, 8]):
            expected_ghost[i, :] = float(idx)

    ghost_ok = torch.allclose(ghost, expected_ghost)

    # --- Backward pass ---
    # Gradient of 1.0 everywhere at the output.
    grad_output = torch.ones(
        n_local + total_recv, F, dtype=torch.float32, device=device
    )

    grad_input = exchanger.feature_push_backward(
        grad_output,
        [n_local, F],
        partition_info,
    )
    torch.cuda.synchronize()

    # grad_input must be [n_local, F]
    grad_shape_ok = grad_input.shape == torch.Size((n_local, F))

    # Each atom that was sent also receives a gradient of 1.0 from the peer,
    # so atoms in send_local_indices accumulate gradient 2.0 while others stay 1.0.
    expected_grad = torch.ones(n_local, F, dtype=torch.float32, device=device)
    for idx in partition_info.send_local_indices.cpu().tolist():
        expected_grad[idx, :] = 2.0
    grad_ok = torch.allclose(grad_input, expected_grad)

    exchanger.exchanger.teardown()
    dist.destroy_process_group()

    result_dict[rank] = {
        "shape_ok": shape_ok,
        "local_ok": local_ok,
        "ghost_ok": ghost_ok,
        "grad_shape_ok": grad_shape_ok,
        "grad_ok": grad_ok,
        "output_shape": tuple(output.shape),
        "grad_shape": tuple(grad_input.shape),
    }


def _worker_reset_buffers(rank, world_size, result_dict):
    """Worker: verify that reset_buffers clears state and allows re-setup."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29501",
        rank=rank,
        world_size=world_size,
    )

    F = 8
    n_local = N_LOCAL[rank]

    partition_info = _build_partition_info(rank, world_size, device)
    total_recv = int(partition_info.global_send_recv_matrix.sum(dim=0)[rank].item())

    local_features = torch.ones(n_local, F, dtype=torch.float32, device=device)

    exchanger = GPUDirectExchanger()

    # First forward pass triggers setup
    out1 = exchanger.feature_push_forward(local_features, partition_info)
    torch.cuda.synchronize()
    assert (
        exchanger.is_ipc_setup
    ), "Exchanger should be marked as set up after first forward"

    # reset_buffers must clear the setup flag and internal buffers
    exchanger.reset_buffers()
    assert (
        not exchanger.is_ipc_setup
    ), "Exchanger should not be set up after reset_buffers"
    assert exchanger.send_buffer is None, "send_buffer should be None after reset"
    assert (
        exchanger.grad_recv_buffer is None
    ), "grad_recv_buffer should be None after reset"

    # Second forward pass must re-trigger setup and produce identical results
    out2 = exchanger.feature_push_forward(local_features, partition_info)
    torch.cuda.synchronize()
    assert exchanger.is_ipc_setup, "Exchanger should be re-set-up after second forward"

    shapes_match = out1.shape == out2.shape
    values_match = torch.allclose(out1, out2)

    exchanger.exchanger.teardown()
    dist.destroy_process_group()

    result_dict[rank] = {
        "shapes_match": shapes_match,
        "values_match": values_match,
        "output_shape": tuple(out1.shape),
        "expected_shape": (n_local + total_recv, F),
    }


def _worker_backward_without_forward(rank, world_size, result_dict):
    """Worker: verify that calling backward before forward raises RuntimeError."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29502",
        rank=rank,
        world_size=world_size,
    )

    F = 8
    n_local = N_LOCAL[rank]
    total_recv = 6 if rank == 0 else 5

    partition_info = _build_partition_info(rank, world_size, device)

    exchanger = GPUDirectExchanger()
    grad_output = torch.ones(
        n_local + total_recv, F, dtype=torch.float32, device=device
    )

    raised = False
    try:
        exchanger.feature_push_backward(grad_output, [n_local, F], partition_info)
    except RuntimeError:
        raised = True

    dist.destroy_process_group()
    result_dict[rank] = {"raised": raised}


def _worker_variable_message_sizes(rank, world_size, result_dict):
    """Worker: verify a single exchanger set up with max_feature_dim=64 handles F=1, 3, 16, 64."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29503",
        rank=rank,
        world_size=world_size,
    )

    max_f = 64
    n_local = N_LOCAL[rank]
    partition_info = _build_partition_info(rank, world_size, device)
    total_recv = int(partition_info.global_send_recv_matrix.sum(dim=0)[rank].item())

    exchanger = GPUDirectExchanger(max_feature_dim=max_f)
    exchanger.setup_exchanger(max_f, partition_info, device)

    all_ok = True
    for F in (3, 1, 16, 64, 16, 3):
        local_features = torch.zeros(n_local, F, dtype=torch.float32, device=device)
        for i in range(n_local):
            local_features[i, :] = rank * 1000.0 + i + F * 0.01

        output = exchanger.feature_push_forward(local_features, partition_info)
        if output.shape != torch.Size((n_local + total_recv, F)):
            all_ok = False
        if not torch.allclose(output[:n_local], local_features):
            all_ok = False

        ghost = output[n_local:]
        peer_indices = [1, 3, 5, 7, 9, 11] if rank == 0 else [0, 2, 4, 6, 8]
        peer_rank = 1 - rank
        expected_ghost = torch.zeros(
            len(peer_indices), F, dtype=torch.float32, device=device
        )
        for i, idx in enumerate(peer_indices):
            expected_ghost[i, :] = peer_rank * 1000.0 + idx + F * 0.01
        if not torch.allclose(ghost, expected_ghost):
            all_ok = False

        grad_output = torch.ones(
            n_local + total_recv, F, dtype=torch.float32, device=device
        )
        grad_input = exchanger.feature_push_backward(
            grad_output, [n_local, F], partition_info
        )
        expected_grad = torch.ones(n_local, F, dtype=torch.float32, device=device)
        for idx in partition_info.send_local_indices.cpu().tolist():
            expected_grad[idx, :] = 2.0
        if not torch.allclose(grad_input, expected_grad):
            all_ok = False

    torch.cuda.synchronize()
    exchanger.teardown()
    dist.destroy_process_group()
    result_dict[rank] = {"all_ok": all_ok}


def _build_custom_partition_info(
    rank, world_size, device, n_local_pair, send_indices_pair
):
    """Build a 2-rank PartitionMessagePassingInfo with arbitrary local counts and send lists."""
    info = PartitionMessagePassingInfo()
    info.partition_indices = torch.arange(
        n_local_pair[rank], dtype=torch.int64, device=device
    )

    s0 = len(send_indices_pair[0])
    s1 = len(send_indices_pair[1])
    gsrm = torch.zeros(world_size, world_size, dtype=torch.int64, device=device)
    gsrm[0, 1] = s0
    gsrm[1, 0] = s1
    info.global_send_recv_matrix = gsrm

    if rank == 0:
        info.send_offsets = torch.tensor([0, 0, s0], dtype=torch.int64, device=device)
        info.send_local_indices = torch.tensor(
            send_indices_pair[0], dtype=torch.int64, device=device
        )
        info.recv_offsets = torch.tensor([0, 0, s1], dtype=torch.int64, device=device)
    else:
        info.send_offsets = torch.tensor([0, s1, s1], dtype=torch.int64, device=device)
        info.send_local_indices = torch.tensor(
            send_indices_pair[1], dtype=torch.int64, device=device
        )
        info.recv_offsets = torch.tensor([0, s0, s0], dtype=torch.int64, device=device)

    return info


def _verify_exchange_round(exchanger, rank, device, n_local_pair, send_indices_pair, F, partition_info, step_tag=0.0):
    """Run forward + backward and return True iff shapes and values match exactly."""
    n_local = n_local_pair[rank]
    peer_rank = 1 - rank
    peer_indices = send_indices_pair[peer_rank]
    total_recv = len(peer_indices)

    local_features = torch.zeros(n_local, F, dtype=torch.float32, device=device)
    for i in range(n_local):
        local_features[i, :] = rank * 1000.0 + i + step_tag

    output = exchanger.feature_push_forward(local_features, partition_info)
    if output.shape != torch.Size((n_local + total_recv, F)):
        return False
    if not torch.allclose(output[:n_local], local_features):
        return False

    expected_ghost = torch.zeros(total_recv, F, dtype=torch.float32, device=device)
    for i, idx in enumerate(peer_indices):
        expected_ghost[i, :] = peer_rank * 1000.0 + idx + step_tag
    if not torch.allclose(output[n_local:], expected_ghost):
        return False

    grad_output = torch.ones(n_local + total_recv, F, dtype=torch.float32, device=device)
    grad_input = exchanger.feature_push_backward(grad_output, [n_local, F], partition_info)
    expected_grad = torch.ones(n_local, F, dtype=torch.float32, device=device)
    for idx in send_indices_pair[rank]:
        expected_grad[idx, :] += 1.0
    if not torch.allclose(grad_input, expected_grad):
        return False

    return True


def _worker_halo_rebuild_reuses_handles(rank, world_size, result_dict):
    """Worker: halo rebuilds within over-allocated capacity must not reallocate handles."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29504",
        rank=rank,
        world_size=world_size,
    )

    F = 16
    exchanger = GPUDirectExchanger(max_feature_dim=F, buffer_growth_factor=1.5)

    n_local_1 = (50, 60)
    sends_1 = ([0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    info_1 = _build_custom_partition_info(rank, world_size, device, n_local_1, sends_1)
    exchanger.setup_exchanger(F, info_1, device)

    ok = True
    for s in range(2):
        ok = ok and _verify_exchange_round(
            exchanger, rank, device, n_local_1, sends_1, F, info_1, step_tag=0.1 * s
        )

    # Halo rebuild: different send indices & slightly larger counts, still within 1.5x headroom
    n_local_2 = (54, 62)
    sends_2 = (
        [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
        [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
    )
    info_2 = _build_custom_partition_info(rank, world_size, device, n_local_2, sends_2)
    exchanger.setup_exchanger(F, info_2, device)

    for s in range(2):
        ok = ok and _verify_exchange_round(
            exchanger, rank, device, n_local_2, sends_2, F, info_2, step_tag=1.0 + 0.1 * s
        )

    # Second halo rebuild: smaller halo counts, still reusing same handles
    n_local_3 = (48, 55)
    sends_3 = ([5, 10, 15], [2, 4, 6, 8])
    info_3 = _build_custom_partition_info(rank, world_size, device, n_local_3, sends_3)
    exchanger.setup_exchanger(F, info_3, device)

    for s in range(2):
        ok = ok and _verify_exchange_round(
            exchanger, rank, device, n_local_3, sends_3, F, info_3, step_tag=2.0 + 0.1 * s
        )

    torch.cuda.synchronize()
    result_dict[rank] = {
        "ok": ok,
        "x_alloc_count": exchanger.exchanger.x_alloc_count(),
        "grad_alloc_count": exchanger.exchanger.grad_alloc_count(),
        "sync_alloc_count": exchanger.exchanger.sync_alloc_count(),
        "x_cap": exchanger.exchanger.x_capacity_rows(),
        "grad_cap": exchanger.exchanger.grad_capacity_rows(),
    }
    exchanger.teardown()
    dist.destroy_process_group()


def _worker_asymmetric_overflow(rank, world_size, result_dict):
    """Worker: when only one rank overflows a buffer, only that buffer reallocates."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29505",
        rank=rank,
        world_size=world_size,
    )

    F = 16
    # growth_factor=1.0 forces exact-fit allocation so +2 atoms deterministically overflows.
    exchanger = GPUDirectExchanger(max_feature_dim=F, buffer_growth_factor=1.0)

    n_local_1 = (50, 60)
    sends_1 = ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9, 11])
    info_1 = _build_custom_partition_info(rank, world_size, device, n_local_1, sends_1)
    exchanger.setup_exchanger(F, info_1, device)

    ok = _verify_exchange_round(exchanger, rank, device, n_local_1, sends_1, F, info_1, 0.0)

    # Only rank 1 -> rank 0 grows (6 -> 10 atoms).
    # Rank 0 x_buffer overflows (56 -> 60), rank 0 grad_recv_buffer stays 5 <= 5.
    # Rank 1 x_buffer stays 65 <= 65, rank 1 grad_recv_buffer overflows (6 -> 10).
    sends_2 = ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9, 11, 13, 15, 17, 19])
    info_2 = _build_custom_partition_info(rank, world_size, device, n_local_1, sends_2)
    exchanger.setup_exchanger(F, info_2, device)

    for s in range(2):
        ok = ok and _verify_exchange_round(
            exchanger, rank, device, n_local_1, sends_2, F, info_2, 1.0 + 0.1 * s
        )

    torch.cuda.synchronize()
    result_dict[rank] = {
        "ok": ok,
        "x_alloc_count": exchanger.exchanger.x_alloc_count(),
        "grad_alloc_count": exchanger.exchanger.grad_alloc_count(),
        "sync_alloc_count": exchanger.exchanger.sync_alloc_count(),
    }
    exchanger.teardown()
    dist.destroy_process_group()


def _worker_feature_dim_growth(rank, world_size, result_dict):
    """Worker: growing max_feature_dim reallocates x & grad buffers but preserves sync counter."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29506",
        rank=rank,
        world_size=world_size,
    )

    n_local = (50, 60)
    sends = ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9, 11])
    info = _build_custom_partition_info(rank, world_size, device, n_local, sends)

    exchanger = GPUDirectExchanger(max_feature_dim=8, buffer_growth_factor=1.25)
    exchanger.setup_exchanger(8, info, device)
    ok = _verify_exchange_round(exchanger, rank, device, n_local, sends, 8, info, 0.0)

    # Grow max_feature_dim from 8 -> 32
    exchanger.setup_exchanger(32, info, device)
    ok = ok and _verify_exchange_round(exchanger, rank, device, n_local, sends, 32, info, 1.0)
    ok = ok and _verify_exchange_round(exchanger, rank, device, n_local, sends, 3, info, 2.0)

    torch.cuda.synchronize()
    result_dict[rank] = {
        "ok": ok,
        "x_alloc_count": exchanger.exchanger.x_alloc_count(),
        "grad_alloc_count": exchanger.exchanger.grad_alloc_count(),
        "sync_alloc_count": exchanger.exchanger.sync_alloc_count(),
    }
    exchanger.teardown()
    dist.destroy_process_group()


def _worker_counter_reset(rank, world_size, result_dict):
    """Worker: sync counter resets cleanly at threshold without reallocating x/grad buffers."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="tcp://127.0.0.1:29507",
        rank=rank,
        world_size=world_size,
    )

    F = 16
    n_local = (50, 60)
    sends = ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9, 11])
    info = _build_custom_partition_info(rank, world_size, device, n_local, sends)

    exchanger = GPUDirectExchanger(max_feature_dim=F, buffer_growth_factor=1.5)
    exchanger.exchanger.set_counter_reset_threshold(4)
    exchanger.setup_exchanger(F, info, device)

    ok = True
    # 2 rounds * (1 forward + 1 backward) = 4 pushes == threshold
    for s in range(2):
        ok = ok and _verify_exchange_round(
            exchanger, rank, device, n_local, sends, F, info, step_tag=0.1 * s
        )
    count_before = exchanger.exchanger.push_count()

    # Re-setup at threshold must reset only the sync counter (x & grad stay at alloc count 1)
    exchanger.setup_exchanger(F, info, device)
    count_after_reset = exchanger.exchanger.push_count()

    # Verify pushes continue working identically after counter reset
    for s in range(2):
        ok = ok and _verify_exchange_round(
            exchanger, rank, device, n_local, sends, F, info, step_tag=1.0 + 0.1 * s
        )

    torch.cuda.synchronize()
    result_dict[rank] = {
        "ok": ok,
        "count_before": count_before,
        "count_after_reset": count_after_reset,
        "x_alloc_count": exchanger.exchanger.x_alloc_count(),
        "grad_alloc_count": exchanger.exchanger.grad_alloc_count(),
        "sync_alloc_count": exchanger.exchanger.sync_alloc_count(),
    }
    exchanger.teardown()
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Test entry points
# ---------------------------------------------------------------------------


def test_gpu_direct_exchanger_forward_backward_2gpu():
    """GPUDirectExchanger forward and backward produce correct values on 2 GPUs."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_forward_backward,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        r = result_dict[rank]
        assert r["shape_ok"], f"Rank {rank}: wrong output shape {r['output_shape']}"
        assert r["local_ok"], f"Rank {rank}: local features mutated after forward"
        assert r["ghost_ok"], f"Rank {rank}: ghost features incorrect after forward"
        assert r[
            "grad_shape_ok"
        ], f"Rank {rank}: wrong gradient shape {r['grad_shape']}"
        assert r["grad_ok"], f"Rank {rank}: gradient values incorrect after backward"


def test_gpu_direct_exchanger_reset_buffers_2gpu():
    """reset_buffers clears IPC state; a subsequent forward re-initialises correctly."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_reset_buffers,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        r = result_dict[rank]
        assert r[
            "shapes_match"
        ], f"Rank {rank}: output shape changed after reset and re-forward"
        assert r[
            "values_match"
        ], f"Rank {rank}: output values differ after reset and re-forward"
        assert (
            r["output_shape"] == r["expected_shape"]
        ), f"Rank {rank}: expected shape {r['expected_shape']}, got {r['output_shape']}"


def test_gpu_direct_exchanger_backward_without_forward_raises_2gpu():
    """Calling feature_push_backward before feature_push_forward raises RuntimeError."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_backward_without_forward,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        assert result_dict[rank][
            "raised"
        ], f"Rank {rank}: expected RuntimeError when calling backward before forward"


def test_gpu_direct_exchanger_variable_message_sizes_2gpu():
    """A single GPUDirectExchanger set up once with max_feature_dim=64 handles F=1, 3, 16, 64."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_variable_message_sizes,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        assert result_dict[rank][
            "all_ok"
        ], f"Rank {rank}: multi-size exchange failed on single exchanger"


def test_gpu_direct_exchanger_halo_rebuild_reuses_handles_2gpu():
    """Halo rebuilds within capacity reuse x, grad, and sync handles with zero reallocations."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_halo_rebuild_reuses_handles,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        r = result_dict[rank]
        assert r["ok"], f"Rank {rank}: forward/backward mismatch after halo rebuild"
        assert r["x_alloc_count"] == 1, f"Rank {rank}: unexpected x realloc ({r['x_alloc_count']})"
        assert (
            r["grad_alloc_count"] == 1
        ), f"Rank {rank}: unexpected grad realloc ({r['grad_alloc_count']})"
        assert (
            r["sync_alloc_count"] == 1
        ), f"Rank {rank}: unexpected sync realloc ({r['sync_alloc_count']})"


def test_gpu_direct_exchanger_asymmetric_overflow_partial_realloc_2gpu():
    """When only one rank overflows a buffer, only that buffer is reallocated and re-imported."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_asymmetric_overflow,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    r0, r1 = result_dict[0], result_dict[1]
    assert r0["ok"] and r1["ok"], "Forward/backward mismatch after asymmetric partial realloc"
    assert r0["x_alloc_count"] == 2 and r0["grad_alloc_count"] == 1
    assert r1["x_alloc_count"] == 1 and r1["grad_alloc_count"] == 2
    assert r0["sync_alloc_count"] == 1 and r1["sync_alloc_count"] == 1


def test_gpu_direct_exchanger_feature_dim_growth_2gpu():
    """Growing max_feature_dim reallocates x & grad buffers while keeping sync counter alive."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_feature_dim_growth,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        r = result_dict[rank]
        assert r["ok"], f"Rank {rank}: forward/backward mismatch after feature_dim growth"
        assert r["x_alloc_count"] == 2
        assert r["grad_alloc_count"] == 2
        assert r["sync_alloc_count"] == 1


def test_gpu_direct_exchanger_counter_reset_2gpu():
    """Reaching counter_reset_threshold resets only the sync counter and preserves x/grad buffers."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()

    mp.spawn(
        _worker_counter_reset,
        args=(world_size, result_dict),
        nprocs=world_size,
        join=True,
    )

    for rank in range(world_size):
        r = result_dict[rank]
        assert r["ok"], f"Rank {rank}: forward/backward mismatch across sync counter reset"
        assert r["count_before"] == 4
        assert r["count_after_reset"] == 0
        assert r["x_alloc_count"] == 1
        assert r["grad_alloc_count"] == 1
        assert r["sync_alloc_count"] == 2


def test_gpu_direct_exchanger_growth_factor_env_var(monkeypatch):
    """DYNAMIS_EXCHANGER_BUFFER_GROWTH_FACTOR configures default buffer growth factor."""
    monkeypatch.setenv("DYNAMIS_EXCHANGER_BUFFER_GROWTH_FACTOR", "1.75")
    ex = GPUDirectExchanger()
    assert ex.buffer_growth_factor == pytest.approx(1.75)

    # Explicit constructor argument overrides the environment variable.
    ex_explicit = GPUDirectExchanger(buffer_growth_factor=1.1)
    assert ex_explicit.buffer_growth_factor == pytest.approx(1.1)

    # Invalid values fail fast.
    monkeypatch.setenv("DYNAMIS_EXCHANGER_BUFFER_GROWTH_FACTOR", "0.5")
    with pytest.raises(RuntimeError):
        GPUDirectExchanger()


# ---------------------------------------------------------------------------
# Helpers for graph-capture, determinism, counter-sync, and watchdog tests
# ---------------------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _init_dist(rank, world_size, port):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    return device


def _spawn_2gpu(worker_fn):
    world_size = 2
    port = _free_port()
    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    result_dict = manager.dict()
    mp.spawn(
        worker_fn,
        args=(world_size, port, result_dict),
        nprocs=world_size,
        join=True,
    )
    return result_dict


def _make_padded_inputs(rank, n_local_pair, sends_pair, n_full, F, step, device):
    """Build deterministic forward features, grad_output (with poison on pad rows),
    and exact expected forward/backward outputs for 2-rank PaddedGPUDirectExchanger."""
    n_local = n_local_pair[rank]
    peer = 1 - rank
    peer_sends = sends_pair[peer]
    own_sends = sends_pair[rank]
    n_recv = len(peer_sends)
    n_real = n_local + n_recv

    atom_ids = torch.arange(n_local, dtype=torch.float32, device=device).unsqueeze(1)
    feat_ids = torch.arange(F, dtype=torch.float32, device=device).unsqueeze(0)
    x = (rank + 1) * 100.0 + atom_ids + feat_ids * 0.01 + step * 0.375

    # Expected forward: [local | peer ghosts | row-0 pad]
    expected_fwd = torch.empty((n_full, F), dtype=torch.float32, device=device)
    expected_fwd[:n_local] = x
    if n_recv > 0:
        peer_idx = torch.tensor(peer_sends, dtype=torch.float32, device=device).unsqueeze(1)
        expected_fwd[n_local:n_real] = (
            (peer + 1) * 100.0 + peer_idx + feat_ids * 0.01 + step * 0.375
        )
    if n_full > n_real:
        expected_fwd[n_real:] = x[0:1].expand(n_full - n_real, F)

    # Non-trivial grad_output with poison on pad rows [n_real : n_full]
    grad_out = torch.empty((n_full, F), dtype=torch.float32, device=device)
    grad_out[:n_local] = 1.25 + step * 0.125 + atom_ids * 0.01 + feat_ids * 0.003
    if n_recv > 0:
        g_ids = torch.arange(n_recv, dtype=torch.float32, device=device).unsqueeze(1)
        grad_out[n_local:n_real] = (
            (rank + 1) * 2.0 + step * 0.25 + g_ids * 0.05 + feat_ids * 0.007
        )
    if n_full > n_real:
        grad_out[n_real:] = 9999.0

    # Expected backward: local grad + peer's ghost grads for atoms we sent to peer
    expected_bwd = grad_out[:n_local].clone()
    if len(own_sends) > 0:
        peer_g_ids = torch.arange(len(own_sends), dtype=torch.float32, device=device).unsqueeze(1)
        peer_ghost_grad = (
            (peer + 1) * 2.0 + step * 0.25 + peer_g_ids * 0.05 + feat_ids * 0.007
        )
        send_idx_t = torch.tensor(own_sends, dtype=torch.int64, device=device)
        expected_bwd.index_add_(0, send_idx_t, peer_ghost_grad)

    return x, grad_out, expected_fwd, expected_bwd


def _worker_graph_capture_replay_rebuild(rank, world_size, port, result_dict):
    """Test Group 1: CUDA graph capture + replay + in-capacity halo rebuild parity."""
    device = _init_dist(rank, world_size, port)
    F = 16
    n_local = (50, 60)
    sends_1 = ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9, 11])
    sends_2 = ([1, 3, 5, 7, 9, 11, 13], [0, 2, 4, 6, 8, 10, 12, 14, 16])

    ex = PaddedGPUDirectExchanger(max_feature_dim=F, buffer_growth_factor=2.0)
    default_graph_capture = ex.graph_capture_mode
    info_1 = _build_custom_partition_info(rank, world_size, device, n_local, sends_1)
    ex.setup_exchanger(F, info_1, device)
    replay_safe_after_setup = ex.replay_safe
    gen_1 = ex.generation
    n_full = ex.n_full

    static_x = torch.zeros((n_local[rank], F), dtype=torch.float32, device=device)
    static_grad_out = torch.zeros((n_full, F), dtype=torch.float32, device=device)
    static_fwd_out = torch.zeros((n_full, F), dtype=torch.float32, device=device)
    static_bwd_out = torch.zeros((n_local[rank], F), dtype=torch.float32, device=device)

    # Warmup on side stream before CUDA graph capture
    warmup_stream = torch.cuda.Stream(device=device)
    warmup_stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(warmup_stream):
        static_fwd_out.copy_(ex.feature_push_forward(static_x, info_1))
        static_bwd_out.copy_(
            ex.feature_push_backward(static_grad_out, [n_local[rank], F], info_1)
        )
    torch.cuda.current_stream(device=device).wait_stream(warmup_stream)
    torch.cuda.synchronize()
    dist.barrier()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_fwd_out.copy_(ex.feature_push_forward(static_x, info_1))
        static_bwd_out.copy_(
            ex.feature_push_backward(static_grad_out, [n_local[rank], F], info_1)
        )
    torch.cuda.synchronize()
    dist.barrier()

    phase1_ok = True
    for step in range(1, 4):
        x, grad_out, exp_fwd, exp_bwd = _make_padded_inputs(
            rank, n_local, sends_1, n_full, F, step, device
        )
        static_x.copy_(x)
        static_grad_out.copy_(grad_out)
        g.replay()
        torch.cuda.synchronize()
        if not torch.allclose(static_fwd_out, exp_fwd, rtol=1e-6, atol=1e-6):
            phase1_ok = False
        if not torch.allclose(static_bwd_out, exp_bwd, rtol=1e-5, atol=1e-5):
            phase1_ok = False

    # In-capacity halo rebuild (num_local unchanged, halo counts fit in n_full & 2x capacity)
    info_2 = _build_custom_partition_info(rank, world_size, device, n_local, sends_2)
    ex.setup_exchanger(F, info_2, device)
    gen_2 = ex.generation
    alloc_counts = (
        ex.exchanger.x_alloc_count(),
        ex.exchanger.grad_alloc_count(),
        ex.exchanger.sync_alloc_count(),
    )

    # Replay the SAME captured graph without re-capturing
    phase2_ok = True
    for step in range(10, 13):
        x, grad_out, exp_fwd, exp_bwd = _make_padded_inputs(
            rank, n_local, sends_2, n_full, F, step, device
        )
        static_x.copy_(x)
        static_grad_out.copy_(grad_out)
        g.replay()
        torch.cuda.synchronize()
        if not torch.allclose(static_fwd_out, exp_fwd, rtol=1e-6, atol=1e-6):
            phase2_ok = False
        if not torch.allclose(static_bwd_out, exp_bwd, rtol=1e-5, atol=1e-5):
            phase2_ok = False

    del g
    ex.teardown()
    dist.destroy_process_group()
    result_dict[rank] = {
        "default_graph_capture": default_graph_capture,
        "replay_safe_after_setup": replay_safe_after_setup,
        "phase1_ok": phase1_ok,
        "phase2_ok": phase2_ok,
        "gen_1": gen_1,
        "gen_2": gen_2,
        "alloc_counts": alloc_counts,
    }


def _worker_bitwise_bwd_determinism(rank, world_size, port, result_dict):
    """Test Group 2: Bitwise backward determinism for F=3 (scalar) and F=128 (float4)."""
    device = _init_dist(rank, world_size, port)
    n_local_pair = (50, 60)
    # Duplicate owned atom indices so multiple ghost grads accumulate into the same atom
    sends_pair = ([2, 5, 2, 7, 2, 5, 2, 10], [3, 1, 3, 8, 3, 1, 3])
    n_local = n_local_pair[rank]
    peer = 1 - rank
    own_sends = sends_pair[rank]
    n_recv = len(sends_pair[peer])

    ex = GPUDirectExchanger(max_feature_dim=128, graph_capture=True)
    info = _build_custom_partition_info(rank, world_size, device, n_local_pair, sends_pair)
    ex.setup_exchanger(128, info, device)

    results_by_f = {}
    for F in (3, 128):
        # Deterministic fractional float32 gradients where floating-point addition order matters
        gen = torch.Generator(device="cpu").manual_seed(1000 + rank * 77 + F)
        grad_out_cpu = torch.randn((n_local + n_recv, F), generator=gen, dtype=torch.float32)
        grad_out = grad_out_cpu.to(device)

        # Compute peer's grad_out identically on CPU to form exact float32 reference sum
        peer_n_local = n_local_pair[peer]
        peer_n_recv = len(own_sends)
        peer_gen = torch.Generator(device="cpu").manual_seed(1000 + peer * 77 + F)
        peer_grad_out = torch.randn(
            (peer_n_local + peer_n_recv, F), generator=peer_gen, dtype=torch.float32
        )
        ref_grad = grad_out_cpu[:n_local].clone()
        for src_row, atom_idx in enumerate(own_sends):
            ref_grad[atom_idx] += peer_grad_out[peer_n_local + src_row]
        ref_grad_gpu = ref_grad.to(device)

        # Eager reference under graph_capture=True
        eager_grad = ex.feature_push_backward(grad_out, [n_local, F], info).clone()
        torch.cuda.synchronize()

        # Capture CUDA graph for backward pass and replay 10 times
        static_grad_out = grad_out.clone()
        static_bwd_out = torch.zeros((n_local, F), dtype=torch.float32, device=device)

        warmup_stream = torch.cuda.Stream(device=device)
        warmup_stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(warmup_stream):
            static_bwd_out.copy_(ex.feature_push_backward(static_grad_out, [n_local, F], info))
        torch.cuda.current_stream(device=device).wait_stream(warmup_stream)
        torch.cuda.synchronize()
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_bwd_out.copy_(ex.feature_push_backward(static_grad_out, [n_local, F], info))
        torch.cuda.synchronize()
        dist.barrier()

        runs = []
        for _ in range(10):
            static_bwd_out.zero_()
            g.replay()
            torch.cuda.synchronize()
            runs.append(static_bwd_out.clone())

        del g
        ref_ok = torch.allclose(runs[0], ref_grad_gpu, rtol=1e-5, atol=1e-5)
        bitwise_replays = all(torch.equal(r, runs[0]) for r in runs[1:])
        bitwise_vs_eager = torch.equal(eager_grad, runs[0])
        results_by_f[F] = {
            "ref_ok": ref_ok,
            "bitwise_replays": bitwise_replays,
            "bitwise_vs_eager": bitwise_vs_eager,
        }

    ex.teardown()
    dist.destroy_process_group()
    result_dict[rank] = results_by_f


def _worker_eager_isolation_and_counter_sync(rank, world_size, port, result_dict):
    """Test Group 3: Eager default isolation + ce_threshold_bytes_ + counter_reset_threshold_."""
    device = _init_dist(rank, world_size, port)
    F = 16
    n_local_pair = (50, 60)
    sends_pair = ([0, 2, 4, 6, 8], [1, 3, 5, 7, 9, 11])
    info = _build_custom_partition_info(rank, world_size, device, n_local_pair, sends_pair)

    # Part A: Eager default isolation + ce_threshold_bytes_
    ex_eager = GPUDirectExchanger(max_feature_dim=F, buffer_growth_factor=1.5)
    eager_init_flags = (
        ex_eager.graph_capture_mode,
        ex_eager.exchanger.graph_capture_mode(),
        ex_eager.replay_safe,
    )
    ex_eager.setup_exchanger(F, info, device)
    eager_replay_safe_after_setup = ex_eager.replay_safe
    ex_eager.exchanger.set_ce_threshold_bytes(1)
    eager_ce_ok = True
    for s in range(2):
        eager_ce_ok = eager_ce_ok and _verify_exchange_round(
            ex_eager, rank, device, n_local_pair, sends_pair, F, info, step_tag=0.1 * s
        )
    torch.cuda.synchronize()
    eager_push_count = ex_eager.exchanger.push_count()
    ex_eager.teardown()

    # Part B: counter_reset_threshold_ synced from device replays + toggling graph_capture_mode(False)
    ex = GPUDirectExchanger(max_feature_dim=F, buffer_growth_factor=1.5, graph_capture=True)
    ex.exchanger.set_counter_reset_threshold(4)
    ex.setup_exchanger(F, info, device)
    cap_replay_safe = ex.replay_safe

    n_local = n_local_pair[rank]
    n_recv = len(sends_pair[1 - rank])
    static_x = torch.zeros((n_local, F), dtype=torch.float32, device=device)
    static_grad_out = torch.ones((n_local + n_recv, F), dtype=torch.float32, device=device)
    static_fwd_out = torch.zeros((n_local + n_recv, F), dtype=torch.float32, device=device)
    static_bwd_out = torch.zeros((n_local, F), dtype=torch.float32, device=device)

    warmup_stream = torch.cuda.Stream(device=device)
    warmup_stream.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(warmup_stream):
        static_fwd_out.copy_(ex.feature_push_forward(static_x, info))
        static_bwd_out.copy_(ex.feature_push_backward(static_grad_out, [n_local, F], info))
    torch.cuda.current_stream(device=device).wait_stream(warmup_stream)
    torch.cuda.synchronize()
    dist.barrier()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_fwd_out.copy_(ex.feature_push_forward(static_x, info))
        static_bwd_out.copy_(ex.feature_push_backward(static_grad_out, [n_local, F], info))
    torch.cuda.synchronize()
    dist.barrier()

    # Warmup incremented counter by 2 (1 fwd + 1 bwd); 2 graph replays advance GPU counter to 6 >= 4
    # while host call_counter_ remains 2 (< 4).
    for _ in range(2):
        g.replay()
    torch.cuda.synchronize()
    dist.barrier()

    # Re-setup must sync local_counter_[0] -> call_counter_ before threshold check
    ex.setup_exchanger(F, info, device)
    post_reset_counts = (
        ex.exchanger.sync_alloc_count(),
        ex.exchanger.x_alloc_count(),
        ex.exchanger.grad_alloc_count(),
        ex.exchanger.push_count(),
    )

    # Replay 1 more time (2 pushes on device while host call_counter_ == 0)
    g.replay()
    torch.cuda.synchronize()
    dist.barrier()

    # Toggle back to eager mode: must sync device counter (2) to host push_count()
    ex.set_graph_capture_mode(False)
    toggled_state = (
        ex.graph_capture_mode,
        ex.replay_safe,
        ex.exchanger.push_count(),
    )

    # Subsequent eager pushes with ce_threshold_bytes_ > 0 must run cleanly
    ex.exchanger.set_ce_threshold_bytes(1)
    post_toggle_ok = True
    for s in range(2):
        post_toggle_ok = post_toggle_ok and _verify_exchange_round(
            ex, rank, device, n_local_pair, sends_pair, F, info, step_tag=1.0 + 0.1 * s
        )
    torch.cuda.synchronize()
    final_push_count = ex.exchanger.push_count()

    del g
    ex.teardown()
    dist.destroy_process_group()
    result_dict[rank] = {
        "eager_init_flags": eager_init_flags,
        "eager_replay_safe_after_setup": eager_replay_safe_after_setup,
        "eager_ce_ok": eager_ce_ok,
        "eager_push_count": eager_push_count,
        "cap_replay_safe": cap_replay_safe,
        "post_reset_counts": post_reset_counts,
        "toggled_state": toggled_state,
        "post_toggle_ok": post_toggle_ok,
        "final_push_count": final_push_count,
    }


def _worker_neighbor_only_and_watchdog(rank, world_size, port, result_dict):
    """Test Group 4: Neighbor-only graphed wait + eager all-rank drift-watchdog piggyback."""
    device = _init_dist(rank, world_size, port)
    F = 8
    n_local_pair = (20, 20)

    # --- Part A: Disconnected topology (num_neighbors == 0) ---
    sends_disc = ([], [])
    info_disc = _build_custom_partition_info(rank, world_size, device, n_local_pair, sends_disc)
    flags = drift_flags.enable(device)
    ex = GPUDirectExchanger(max_feature_dim=F, graph_capture=True)
    ex.setup_exchanger(F, info_disc, device)

    static_x = torch.full((n_local_pair[rank], F), float(rank + 1), dtype=torch.float32, device=device)
    static_fwd = torch.zeros((n_local_pair[rank], F), dtype=torch.float32, device=device)

    # Warmup eager push so drift_flags are wired into DevPushMeta
    ex.feature_push_forward(static_x, info_disc)
    torch.cuda.synchronize()
    n_wired_disc = flags.n_wired
    flags.clear()
    torch.cuda.synchronize()
    dist.barrier()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        static_fwd.copy_(ex.feature_push_forward(static_x, info_disc))
    torch.cuda.synchronize()
    dist.barrier()

    # Graphed push on rank 0 must complete immediately while disconnected rank 1 sleeps,
    # and must leave wd_global untouched (0) even with flags.local == 3.
    rank0_fast_ok = True
    rank0_wd_untouched = True
    if rank == 1:
        torch.cuda._sleep(800_000_000)
        g.replay()
    else:
        flags.local.fill_(3)
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        rank0_fast_ok = elapsed < 0.15
        rank0_wd_untouched = int(flags.global_.item()) == 0
        flags.local.zero_()

    torch.cuda.synchronize()
    dist.barrier()

    # Eager push with watchdog wired must wait on ALL ranks (even disconnected rank 1)
    if rank == 1:
        torch.cuda._sleep(500_000_000)
        flags.local.fill_(2)
    else:
        flags.local.fill_(1)
    ex.feature_push_forward(static_x, info_disc)
    torch.cuda.synchronize()
    eager_all_rank_or = int(flags.global_.item())

    del g
    ex.teardown()
    drift_flags.disable()
    dist.barrier()

    # --- Part B: Connected topology, interleaved eager + odd/even graphed pushes ---
    sends_conn = ([0, 1, 2], [3, 4, 5])
    info_conn = _build_custom_partition_info(rank, world_size, device, n_local_pair, sends_conn)
    flags = drift_flags.enable(device)
    ex_conn = GPUDirectExchanger(max_feature_dim=F, graph_capture=True)
    ex_conn.setup_exchanger(F, info_conn, device)

    static_fwd_conn = torch.zeros(
        (n_local_pair[rank] + len(sends_conn[1 - rank]), F), dtype=torch.float32, device=device
    )
    # Warmup eager push to wire flags into DevPushMeta
    ex_conn.feature_push_forward(static_x, info_conn)
    torch.cuda.synchronize()
    n_wired_conn = flags.n_wired
    flags.clear()
    torch.cuda.synchronize()
    dist.barrier()

    g_conn = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_conn):
        static_fwd_conn.copy_(ex_conn.feature_push_forward(static_x, info_conn))
    torch.cuda.synchronize()
    dist.barrier()

    # Interleave eager watchdog pushes with odd (1, 3) and even (2) graphed pushes
    schedule = [
        ("eager", (1, 0)),
        ("graph", 1),
        ("eager", (0, 2)),
        ("graph", 2),
        ("eager", (2, 1)),
        ("graph", 3),
        ("eager", (0, 0)),
        ("graph", 2),
        ("eager", (3, 1)),
        ("eager", (0, 0)),
    ]
    interleave_ok = True
    for kind, arg in schedule:
        if kind == "eager":
            flags.local.fill_(arg[rank])
            ex_conn.feature_push_forward(static_x, info_conn)
            torch.cuda.synchronize()
            expected = arg[0] | arg[1]
            if int(flags.global_.item()) != expected:
                interleave_ok = False
        else:
            # Non-zero sentinel during graphed replays must not leak into c[1..2]
            flags.local.fill_(3)
            for _ in range(arg):
                g_conn.replay()
            torch.cuda.synchronize()

    del g_conn
    ex_conn.teardown()
    drift_flags.disable()
    dist.destroy_process_group()
    result_dict[rank] = {
        "n_wired_disc": n_wired_disc,
        "rank0_fast_ok": rank0_fast_ok,
        "rank0_wd_untouched": rank0_wd_untouched,
        "eager_all_rank_or": eager_all_rank_or,
        "n_wired_conn": n_wired_conn,
        "interleave_ok": interleave_ok,
    }


def test_gpu_direct_exchanger_graph_capture_replay_rebuild_2gpu():
    """PaddedGPUDirectExchanger captures forward+backward, replays, and handles in-capacity halo rebuilds."""
    result_dict = _spawn_2gpu(_worker_graph_capture_replay_rebuild)
    for rank in range(2):
        r = result_dict[rank]
        assert r["default_graph_capture"] is True
        assert r["replay_safe_after_setup"] is True
        assert r["phase1_ok"], f"Rank {rank}: graph replay parity mismatch before rebuild"
        assert r["phase2_ok"], f"Rank {rank}: graph replay parity mismatch after halo rebuild"
        assert r["gen_1"] == r["gen_2"], f"Rank {rank}: padded generation changed ({r['gen_1']} -> {r['gen_2']})"
        assert r["alloc_counts"] == (1, 1, 1), f"Rank {rank}: unexpected reallocs {r['alloc_counts']}"


def test_gpu_direct_exchanger_bitwise_bwd_determinism_2gpu():
    """Backward CSR gather is bitwise deterministic for F=3 and F=128 with duplicate send indices."""
    result_dict = _spawn_2gpu(_worker_bitwise_bwd_determinism)
    for rank in range(2):
        for F in (3, 128):
            res = result_dict[rank][F]
            assert res["ref_ok"], f"Rank {rank}, F={F}: backward numerical mismatch vs reference"
            assert res["bitwise_replays"], f"Rank {rank}, F={F}: replays were not bitwise identical"
            assert res["bitwise_vs_eager"], f"Rank {rank}, F={F}: eager vs replay not bitwise identical"


def test_gpu_direct_exchanger_eager_isolation_and_counter_sync_2gpu():
    """Eager default isolation, CE threshold, counter_reset_threshold sync, and mode toggle."""
    result_dict = _spawn_2gpu(_worker_eager_isolation_and_counter_sync)
    for rank in range(2):
        r = result_dict[rank]
        assert r["eager_init_flags"] == (False, False, False)
        assert r["eager_replay_safe_after_setup"] is False
        assert r["eager_ce_ok"], f"Rank {rank}: eager CE threshold push failed"
        assert r["eager_push_count"] == 4
        assert r["cap_replay_safe"] is True
        assert r["post_reset_counts"] == (2, 1, 1, 0), (
            f"Rank {rank}: expected (sync=2, x=1, grad=1, push=0), got {r['post_reset_counts']}"
        )
        assert r["toggled_state"] == (False, False, 2), (
            f"Rank {rank}: unexpected state after toggle {r['toggled_state']}"
        )
        assert r["post_toggle_ok"], f"Rank {rank}: eager push failed after mode toggle"
        assert r["final_push_count"] == 6


def test_gpu_direct_exchanger_neighbor_only_and_watchdog_2gpu():
    """Graphed neighbor-only wait and interleaved eager drift-watchdog ping-pong OR."""
    result_dict = _spawn_2gpu(_worker_neighbor_only_and_watchdog)
    assert result_dict[0]["rank0_fast_ok"], "Graphed push waited on disconnected peer"
    assert result_dict[0]["rank0_wd_untouched"], "Graphed push modified wd_global"
    for rank in range(2):
        r = result_dict[rank]
        assert r["n_wired_disc"] == 1 and r["n_wired_conn"] == 1
        assert r["eager_all_rank_or"] == 3, (
            f"Rank {rank}: eager push did not wait/OR disconnected peer ({r['eager_all_rank_or']})"
        )
        assert r["interleave_ok"], f"Rank {rank}: watchdog ping-pong OR failed across interleaved pushes"


if __name__ == "__main__":
    test_gpu_direct_exchanger_forward_backward_2gpu()
    test_gpu_direct_exchanger_reset_buffers_2gpu()
    test_gpu_direct_exchanger_backward_without_forward_raises_2gpu()
    test_gpu_direct_exchanger_variable_message_sizes_2gpu()
    test_gpu_direct_exchanger_halo_rebuild_reuses_handles_2gpu()
    test_gpu_direct_exchanger_asymmetric_overflow_partial_realloc_2gpu()
    test_gpu_direct_exchanger_feature_dim_growth_2gpu()
    test_gpu_direct_exchanger_counter_reset_2gpu()
    test_gpu_direct_exchanger_graph_capture_replay_rebuild_2gpu()
    test_gpu_direct_exchanger_bitwise_bwd_determinism_2gpu()
    test_gpu_direct_exchanger_eager_isolation_and_counter_sync_2gpu()
    test_gpu_direct_exchanger_neighbor_only_and_watchdog_2gpu()
