"""
Test GPUDirectExchanger forward and backward passes on 2 GPUs.

Uses torch.multiprocessing to spawn 2 processes, each on a different GPU.
Each rank has N_local atoms with F features. A PartitionMessagePassingInfo
struct carries the CSR halo maps. After feature_push_forward, each rank's
ghost region should contain the correct features from the peer; after
feature_push_backward, gradients should accumulate correctly.
"""

import os
import pytest
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from dynamis_state import PartitionMessagePassingInfo
from dynamis_model.comm.exchanger import GPUDirectExchanger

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


def _worker_persistent_slots(rank, world_size, result_dict):
    """Worker: PaddedGPUDirectExchanger.persistent_slots, two pushes per call, three calls."""
    from dynamis_model.comm.exchanger import PaddedGPUDirectExchanger

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29500", rank=rank, world_size=world_size)

    F = 16
    n_local = N_LOCAL[rank]
    info = _build_partition_info(rank, world_size, device)
    recv_idx = [1, 3, 5, 7, 9, 11] if rank == 0 else [0, 2, 4, 6, 8]  # the peer's atoms received here
    peer = 1 - rank

    def feats(r, n, tag):  # atom i of rank r: r * 1000 + i + tag
        return (torch.arange(n, dtype=torch.float32, device=device) + r * 1000.0 + tag).view(n, 1).repeat(1, F)

    exchanger = PaddedGPUDirectExchanger(max_feature_dim=F)
    exchanger.persistent_slots = 2
    exchanger.setup_exchanger(F, info, device)
    in_slots = exchanger.replay_safe  # host-sync mode: slot pushes fall back to the plain push

    ok, ptrs = True, None
    for call in range(3):
        tags = [100.0 * call + 10.0 * j for j in range(2)]
        outs = [exchanger.feature_push_forward(feats(rank, n_local, t), info, j) for j, t in enumerate(tags)]
        torch.cuda.synchronize()
        for out, t in zip(outs, tags):  # checked after both pushes: push 1 must leave slot 0 intact
            ok &= out.shape == (exchanger.n_full, F) and bool(torch.isfinite(out).all())
            ok &= torch.equal(out[:n_local], feats(rank, n_local, t))
            ok &= torch.equal(out[n_local:n_local + len(recv_idx)], feats(peer, N_LOCAL[peer], t)[recv_idx])
        if in_slots:
            ok &= outs[0].data_ptr() != outs[1].data_ptr()
            ok &= ptrs is None or ptrs == [o.data_ptr() for o in outs]  # a slot keeps its address
            ptrs = [o.data_ptr() for o in outs]

    grad = exchanger.feature_push_backward(
        torch.ones(exchanger.n_full, F, dtype=torch.float32, device=device), [n_local, F], info)
    torch.cuda.synchronize()
    expected = torch.ones(n_local, F, dtype=torch.float32, device=device)
    expected[info.send_local_indices] = 2.0
    grad_ok = torch.equal(grad, expected)

    del outs
    exchanger.exchanger.teardown()
    dist.destroy_process_group()
    result_dict[rank] = {"ok": bool(ok), "grad_ok": grad_ok, "in_slots": bool(in_slots)}


def test_padded_exchanger_persistent_slots_2gpu():
    """Pushes received into persistent slots return the plain push's values and stay valid for the whole call."""
    world_size = 2
    mp.set_start_method("spawn", force=True)
    result_dict = mp.Manager().dict()
    mp.spawn(_worker_persistent_slots, args=(world_size, result_dict), nprocs=world_size, join=True)
    for rank in range(world_size):
        r = result_dict[rank]
        assert r["ok"], f"Rank {rank}: slot push values / addresses wrong"
        assert r["grad_ok"], f"Rank {rank}: backward after slot pushes wrong"
        assert r["in_slots"] == (os.environ.get("DYNAMIS_PUSH_SYNC") != "host")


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


if __name__ == "__main__":
    test_gpu_direct_exchanger_forward_backward_2gpu()
    test_gpu_direct_exchanger_reset_buffers_2gpu()
    test_gpu_direct_exchanger_backward_without_forward_raises_2gpu()
    test_gpu_direct_exchanger_variable_message_sizes_2gpu()
    test_gpu_direct_exchanger_halo_rebuild_reuses_handles_2gpu()
    test_gpu_direct_exchanger_asymmetric_overflow_partial_realloc_2gpu()
    test_gpu_direct_exchanger_feature_dim_growth_2gpu()
