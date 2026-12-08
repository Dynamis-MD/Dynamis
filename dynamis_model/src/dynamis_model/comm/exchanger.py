from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from dynamis_model import FeatureExchanger
from dynamis_model.comm import drift_flags
from dynamis_state import DynamisState, PartitionMessagePassingInfo

if TYPE_CHECKING:
    pass


class Exchanger(ABC):
    """Base interface for halo feature exchangers in Dynamis.

    A single Exchanger instance per model is sized up to ``max_feature_dim`` and
    handles all message widths ``1 <= F <= max_feature_dim`` (e.g., 1D atom types,
    3D positions, and high-dimensional GNN latent features across all layers).
    """

    def __init__(self, max_feature_dim: int | None = None) -> None:
        super().__init__()
        self.max_feature_dim: int | None = max_feature_dim
        self.is_ipc_setup: bool = False

    @property
    def is_setup(self) -> bool:
        return self.is_ipc_setup

    def _resolve_max_feature_dim(
        self,
        feature_dim: int | None = None,
        max_feature_dim: int | None = None,
    ) -> int:
        resolved = max_feature_dim or feature_dim or self.max_feature_dim
        if resolved is None or int(resolved) <= 0:
            raise ValueError(
                "A positive feature_dim / max_feature_dim must be provided to setup_exchanger."
            )
        self.max_feature_dim = max(int(resolved), int(self.max_feature_dim or 0))
        return self.max_feature_dim

    @abstractmethod
    def setup_exchanger(
        self,
        feature_dim: int | None = None,
        partition_info: PartitionMessagePassingInfo | None = None,
        device: torch.device | str | None = None,
        *,
        max_feature_dim: int | None = None,
    ) -> None:
        """Allocate and connect communication buffers for the current partition topology.

        Args:
            feature_dim: Maximum feature dimension to support (alias for ``max_feature_dim``).
            partition_info: Partition halo metadata containing CSR offsets and send indices.
            device: CUDA device on which exchanged tensors reside.
            max_feature_dim: Optional keyword alias for ``feature_dim``.
        """
        ...

    def setup(
        self,
        partition_info: PartitionMessagePassingInfo,
        device: torch.device | str,
        max_feature_dim: int | None = None,
    ) -> None:
        """Ergonomic alias for :meth:`setup_exchanger`."""
        self.setup_exchanger(
            feature_dim=max_feature_dim,
            partition_info=partition_info,
            device=device,
            max_feature_dim=max_feature_dim,
        )

    @abstractmethod
    def reset_buffers(self) -> None:
        """Release internal communication buffers and reset setup state."""
        ...

    def teardown(self) -> None:
        """Tear down communication resources."""
        self.reset_buffers()

    @abstractmethod
    def feature_push_impl(
        self,
        features_to_push: torch.Tensor,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        """Backend-specific implementation of forward feature push."""
        ...

    @abstractmethod
    def feature_push_backward_impl(
        self,
        grad_output: torch.Tensor,
        input_feature_shape: torch.Size,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        """Backend-specific implementation of backward feature gradient push."""
        ...

    @staticmethod
    def _is_single_rank() -> bool:
        return dist.is_initialized() and dist.get_world_size() == 1

    # Never traced by dynamo: torch.compile reaches these through FeaturePushToExchange (after the graph break in its
    # forward, dynamo compiles the callee frames). Inductor functionalizes an in-place write into a peer-mapped buffer
    # (e.g. `peer_view.index_copy_(...)` into symmetric / IPC memory) as "copy the WHOLE peer buffer, scatter, copy it
    # back", which rewrites rows the peer fills itself in the same window -> a cross-GPU race, stale features, NaN.
    # Communication therefore always runs eagerly; eager in-place ops touch only their own rows.
    @torch.compiler.disable
    def feature_push_forward(
        self,
        features_to_push: torch.Tensor,
        partition_info: PartitionMessagePassingInfo,
        slot: int | None = None,
    ) -> torch.Tensor:
        """Perform the forward feature push operation for a 2D ``[N_local, F]`` tensor. ``slot``: index of this push
        within the call, for exchangers that receive every push of a call into its own persistent buffer
        (``feature_push_slot_impl``); others ignore it."""
        if self._is_single_rank():
            return features_to_push

        feature_dim = int(features_to_push.shape[-1])
        if (
            not self.is_ipc_setup
            or self.max_feature_dim is None
            or feature_dim > self.max_feature_dim
        ):
            target_dim = max(feature_dim, self.max_feature_dim or 0)
            self.setup_exchanger(
                target_dim, partition_info, features_to_push.device
            )
            self.is_ipc_setup = True

        if slot is not None:
            out = self.feature_push_slot_impl(features_to_push, partition_info, slot)
            if out is not None:
                return out
        return self.feature_push_impl(features_to_push, partition_info)

    def feature_push_slot_impl(self, features_to_push, partition_info, slot):
        """Push received into persistent buffer ``slot``; None = not supported (plain push)."""
        return None

    @torch.compiler.disable
    def feature_push_backward(
        self,
        grad_output: torch.Tensor,
        input_feature_shape: torch.Size,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        """Perform the backward pass for the feature push operation."""
        if self._is_single_rank():
            return grad_output

        if not self.is_ipc_setup:
            raise RuntimeError(
                "Exchanger is not setup for backward pass. Call feature_push_forward first."
            )
        return self.feature_push_backward_impl(
            grad_output, input_feature_shape, partition_info
        )

    def push(
        self,
        features_to_push: torch.Tensor,
        state: DynamisState,
        slot: int | None = None,
    ) -> torch.Tensor:
        """High-level differentiable halo exchange for 1D, 2D, or ND per-atom tensors.

        Automatically handles:
          - 1D tensors ``[N_local]`` (e.g., integer ``atom_types``): unsqueezes to ``[N_local, 1]``,
            casts to ``float32`` for transport, and restores the original 1D shape and dtype.
          - 2D tensors ``[N_local, F]`` (e.g., positions or flat node embeddings).
          - Higher-rank tensors ``[N_local, D1, D2, ...]`` (e.g., spherical harmonic channels):
            flattens trailing dimensions to ``[N_local, D1 * D2 * ...]`` and reshapes on return.
        """
        from dynamis_model.comm.feature_push import FeaturePushToExchange

        orig_dtype = features_to_push.dtype
        orig_shape = features_to_push.shape
        orig_ndim = features_to_push.dim()

        if orig_ndim == 0:
            raise ValueError("Cannot push a 0-D scalar tensor.")

        n_local = orig_shape[0]
        if orig_ndim == 1:
            tensor_2d = features_to_push.unsqueeze(-1)
        elif orig_ndim == 2:
            tensor_2d = features_to_push
        else:
            flat_dim = math.prod(orig_shape[1:])
            tensor_2d = features_to_push.reshape(n_local, flat_dim)

        if tensor_2d.dtype != torch.float32:
            tensor_2d = tensor_2d.to(torch.float32)

        exchanged_2d = FeaturePushToExchange.apply(tensor_2d, state, self, slot)

        if exchanged_2d.dtype != orig_dtype:
            exchanged_2d = exchanged_2d.to(orig_dtype)

        n_total = exchanged_2d.shape[0]
        if orig_ndim == 1:
            return exchanged_2d.reshape(n_total)
        if orig_ndim == 2:
            return exchanged_2d
        return exchanged_2d.reshape(n_total, *orig_shape[1:])

    __call__ = push


class PythonNCCLExchanger(Exchanger):
    """Pure-Python fallback exchanger using ``torch.distributed.all_to_all_single``."""

    def __init__(self, max_feature_dim: int | None = None) -> None:
        super().__init__(max_feature_dim=max_feature_dim)
        self.send_buffer: torch.Tensor | None = None
        self.grad_recv_buffer: torch.Tensor | None = None

    def setup_exchanger(
        self,
        feature_dim: int | None = None,
        partition_info: PartitionMessagePassingInfo | None = None,
        device: torch.device | str | None = None,
        *,
        max_feature_dim: int | None = None,
    ) -> None:
        assert dist.is_initialized(), "Distributed process group is not initialized"
        if feature_dim is not None or max_feature_dim is not None or self.max_feature_dim is not None:
            self._resolve_max_feature_dim(feature_dim, max_feature_dim)
        self.is_ipc_setup = True

    def feature_push_impl(
        self,
        features_to_push: torch.Tensor,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        device = features_to_push.device
        dtype = features_to_push.dtype
        n_local = features_to_push.shape[0]
        feature_dim = features_to_push.shape[1]
        world_size = dist.get_world_size()

        send_offsets = partition_info.send_offsets.cpu().tolist()
        recv_offsets = partition_info.recv_offsets.cpu().tolist()

        send_splits = [send_offsets[r + 1] - send_offsets[r] for r in range(world_size)]
        recv_splits = [recv_offsets[r + 1] - recv_offsets[r] for r in range(world_size)]

        total_send = send_offsets[-1]
        total_recv = recv_offsets[-1]

        output = torch.empty(
            (n_local + total_recv, feature_dim),
            dtype=dtype,
            device=device,
        )
        output[:n_local].copy_(features_to_push)

        if total_send > 0:
            send_local_indices = partition_info.send_local_indices.to(
                device=device, dtype=torch.int64
            )
            alloc_dim = max(feature_dim, self.max_feature_dim or feature_dim)
            if (
                self.send_buffer is None
                or self.send_buffer.numel() < total_send * feature_dim
                or self.send_buffer.dtype != dtype
                or self.send_buffer.device != device
            ):
                self.send_buffer = torch.empty(
                    (total_send, alloc_dim), dtype=dtype, device=device
                )
            send_tensor = self.send_buffer.view(-1)[: total_send * feature_dim].view(
                total_send, feature_dim
            )
            torch.index_select(
                features_to_push,
                dim=0,
                index=send_local_indices,
                out=send_tensor,
            )
        else:
            send_tensor = torch.empty((0, feature_dim), dtype=dtype, device=device)

        dist.all_to_all_single(
            output=output[n_local:],
            input=send_tensor,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
        )

        return output

    def feature_push_backward_impl(
        self,
        grad_output: torch.Tensor,
        input_feature_shape: torch.Size,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        device = grad_output.device
        dtype = grad_output.dtype
        n_local = input_feature_shape[0]
        feature_dim = input_feature_shape[1]
        world_size = dist.get_world_size()

        send_offsets = partition_info.send_offsets.cpu().tolist()
        recv_offsets = partition_info.recv_offsets.cpu().tolist()

        send_splits = [send_offsets[r + 1] - send_offsets[r] for r in range(world_size)]
        recv_splits = [recv_offsets[r + 1] - recv_offsets[r] for r in range(world_size)]

        total_send = send_offsets[-1]
        total_recv = recv_offsets[-1]

        grad_local = grad_output[:n_local]
        grad_ghost = grad_output[n_local : n_local + total_recv]

        if not grad_ghost.is_contiguous():
            grad_ghost = grad_ghost.contiguous()

        if total_send > 0:
            alloc_dim = max(feature_dim, self.max_feature_dim or feature_dim)
            if (
                self.grad_recv_buffer is None
                or self.grad_recv_buffer.numel() < total_send * feature_dim
                or self.grad_recv_buffer.dtype != dtype
                or self.grad_recv_buffer.device != device
            ):
                self.grad_recv_buffer = torch.empty(
                    (total_send, alloc_dim), dtype=dtype, device=device
                )
            grad_recv = self.grad_recv_buffer.view(-1)[: total_send * feature_dim].view(
                total_send, feature_dim
            )
        else:
            grad_recv = torch.empty((0, feature_dim), dtype=dtype, device=device)

        dist.all_to_all_single(
            output=grad_recv,
            input=grad_ghost,
            output_split_sizes=send_splits,
            input_split_sizes=recv_splits,
        )

        grad_input = grad_local.clone()
        if total_send > 0:
            send_local_indices = partition_info.send_local_indices.to(
                device=device, dtype=torch.int64
            )
            grad_input.index_add_(0, send_local_indices, grad_recv)

        return grad_input

    def reset_buffers(self) -> None:
        if self.send_buffer is not None:
            del self.send_buffer
            self.send_buffer = None
        if self.grad_recv_buffer is not None:
            del self.grad_recv_buffer
            self.grad_recv_buffer = None
        self.is_ipc_setup = False


class GPUDirectExchanger(Exchanger):
    """C++-backed halo exchanger using one-sided GPUDirect / NVLink / Fabric transport.

    Not replay-safe as part of a captured CUDA graph: the push's peer sync is cuStreamWriteValue32(own counter, g) +
    cuStreamWaitValue32(peer counters >= g) with g = a HOST-side ++call_counter_. A capture freezes g into the graph's
    stream memory-op nodes, so from the 2nd replay on the wait is already satisfied and a late peer's ghost rows are
    read stale. UMAModel(fused_graph=True) on several ranks therefore captures piecewise: the pushes run eagerly
    between the graph segments (nnp/uma_fused/graphed_predict.PiecewiseGraph), with the live counter.
    """

    def __init__(
        self,
        max_feature_dim: int | None = None,
        backend: str = "ipc",
        buffer_growth_factor: float | None = None,
    ) -> None:
        super().__init__(max_feature_dim=max_feature_dim)
        self.exchanger = FeatureExchanger(backend)
        if buffer_growth_factor is not None:
            self.exchanger.set_buffer_growth_factor(float(buffer_growth_factor))
        self.send_buffer = None
        self.grad_recv_buffer = None
        self._wired_flags = None
        self._fabric_verified_key: tuple[int, int] | None = None
        self._fabric_verified_pg = None

    @property
    def buffer_growth_factor(self) -> float:
        return self.exchanger.buffer_growth_factor()

    @property
    def replay_safe(self) -> bool:
        """True when the pushes use the device-side generation counter and halo state (FeatureExchanger *_dev,
        default; DYNAMIS_PUSH_SYNC=host = legacy host counter): a CUDA graph may then contain the pushes and stays
        valid across replays and halo rebuilds (UMAModel then captures the whole call instead of piecewise)."""
        return bool(self.is_ipc_setup and not self._is_single_rank() and self.exchanger.replay_safe())

    def _capture_flags(self) -> None:
        # the drift flag's device->host copy + event must not be frozen into a graph: an eager push (positions, every
        # call) carries it
        if self._wired_flags is not None and not torch.cuda.is_current_stream_capturing():
            self._wired_flags.capture()

    def reset_buffers(self) -> None:
        """Tear down C++ transport buffers and reset setup state."""
        self.exchanger.teardown()
        self.send_buffer = None
        self.grad_recv_buffer = None
        self._wired_flags = None
        self._fabric_verified_key = None
        self._fabric_verified_pg = None
        self.is_ipc_setup = False

    def feature_push_impl(
        self,
        features_to_push: torch.Tensor,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        self._wire_drift_flags(features_to_push.device)
        out = self.exchanger.feature_push_forward(features_to_push)
        self._capture_flags()
        return out

    def feature_push_backward_impl(
        self,
        grad_output: torch.Tensor,
        input_feature_shape: torch.Size,
        partition_info: PartitionMessagePassingInfo,
    ) -> torch.Tensor:
        self._wire_drift_flags(grad_output.device)
        return self.exchanger.feature_push_backward(grad_output)

    def _wire_drift_flags(self, device: torch.device) -> None:
        """Carry the process-wide drift-watchdog flags for ``device`` on this exchanger's
        push handshake, or stop carrying them if they were disabled (see drift_flags)."""
        flags = drift_flags.get(device)
        if flags is self._wired_flags:
            return
        if flags is None:
            self.exchanger.clear_watchdog_flags()
        else:
            self.exchanger.set_watchdog_flags(flags.local, flags.global_)
            flags.n_wired += 1
        self._wired_flags = flags

    def setup_exchanger(
        self,
        feature_dim: int | None = None,
        partition_info: PartitionMessagePassingInfo | None = None,
        device: torch.device | str | None = None,
        *,
        max_feature_dim: int | None = None,
    ) -> None:
        """Initialize the C++ feature exchanger with a single all-gather collective."""
        assert dist.is_initialized(), "Distributed process group is not initialized"

        resolved_max_dim = self._resolve_max_feature_dim(feature_dim, max_feature_dim)

        if self._is_single_rank():
            self.is_ipc_setup = True
            return

        if partition_info is None:
            raise ValueError("partition_info is required for GPUDirectExchanger.setup_exchanger")

        rank = dist.get_rank()
        world_size = dist.get_world_size()

        resolved_device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda", torch.cuda.current_device())
        )
        if resolved_device.type == "cuda" and resolved_device.index is None:
            resolved_device = torch.device("cuda", torch.cuda.current_device())
        device_index = (
            resolved_device.index
            if resolved_device.index is not None
            else torch.cuda.current_device()
        )

        # Ensure every rank agrees on Fabric vs. legacy IPC before exporting handles
        # so a mixed IMEX / non-IMEX allocation fails cleanly instead of mismatching.
        # Checked once per (process_group, world_size, device_index) lifecycle and reset on teardown.
        default_pg = dist.group.WORLD
        fabric_key = (world_size, int(device_index))
        if (
            self._fabric_verified_pg is not default_pg
            or self._fabric_verified_key != fabric_key
        ):
            local_fabric = 1 if FeatureExchanger.supports_fabric_handles(device_index) else 0
            min_fabric = torch.tensor([local_fabric], dtype=torch.int32, device=resolved_device)
            max_fabric = min_fabric.clone()
            dist.all_reduce(min_fabric, op=dist.ReduceOp.MIN)
            dist.all_reduce(max_fabric, op=dist.ReduceOp.MAX)
            if int(min_fabric.item()) != int(max_fabric.item()):
                raise RuntimeError(
                    "Inconsistent CUDA Fabric (MNNVL/IMEX) support across ranks: some ranks "
                    "have IMEX/Fabric active while others do not. Ensure all nodes share an "
                    "IMEX domain, set DYNAMIS_DISABLE_FABRIC=1 for single-node legacy IPC, "
                    "or use PythonNCCLExchanger."
                )
            self._fabric_verified_key = fabric_key
            self._fabric_verified_pg = default_pg

        # Step 1: Allocate 2-slot max_feature_dim buffers and pack local metadata in C++
        local_meta_bytes = self.exchanger.prepare_setup(
            partition_info,
            resolved_max_dim,
            rank,
            world_size,
            device_index,
        )

        # Step 2: Single collective to exchange all handles, sync counters, and CSR offsets
        local_meta_tensor = torch.tensor(
            local_meta_bytes, dtype=torch.uint8, device=resolved_device
        )
        all_meta_tensor = torch.empty(
            (world_size, local_meta_tensor.numel()),
            dtype=torch.uint8,
            device=resolved_device,
        )
        dist.all_gather_into_tensor(all_meta_tensor, local_meta_tensor)

        # Step 3: Open remote handles and build push targets in C++
        self.exchanger.complete_setup(all_meta_tensor.cpu().tolist())
        self.exchanger.clear_watchdog_flags()
        self._wired_flags = None
        self.is_ipc_setup = True


class PaddedGPUDirectExchanger(GPUDirectExchanger):
    """GPUDirectExchanger with a capacity-padded ghost block, for UMAModel(fused_graph=True) on several ranks.

    Row layout of a forward result: [local rows: n_local | real ghosts: n_ghost | pad rows: n_full - n_local - n_ghost].
    n_full = n_local + ceil(n_ghost * HEADROOM) + SLACK is kept while n_local is unchanged and n_ghost fits, so a halo
    rebuild does not change any shape a captured graph segment has baked in (no re-capture); otherwise n_full is
    re-sized and ``generation`` += 1 (part of the graph key). The pushes run eagerly (between the segments), so the
    padding is plain host-driven slicing: pad rows hold a copy of row 0 (UMAModel zeroes their atom types and builds
    the neighbour list on ``real_rows`` only -> no edges, zero gradient); the backward drops the pad rows' gradient.
    Like GPUDirectExchanger, not for a whole-call graph (the push itself is not replay-safe).

    The padding is independent of the transport buffers: GPUDirectExchanger's setup keeps its Fabric / IPC buffers and
    peer mappings across halo rebuilds that fit their capacity (``buffer_growth_factor``); this class only keeps the
    row count of the tensors the graph segments see."""

    padded = True
    HEADROOM = 1.3
    SLACK = 16
    # > 0: every forward push of a call with slot=k < persistent_slots is received straight into its own persistent
    # transport slot and returned as a view of it (no new tensor, no ghost gather). Set before setup_exchanger; the
    # caller must use each slot once per call (one per push) and treat `generation` as part of its graph key (the
    # views move when the transport buffer is re-allocated).
    persistent_slots = 0

    def __init__(
        self,
        max_feature_dim: int | None = None,
        backend: str = "ipc",
        buffer_growth_factor: float | None = None,
    ) -> None:
        super().__init__(max_feature_dim=max_feature_dim, backend=backend, buffer_growth_factor=buffer_growth_factor)
        self._reset_padding()

    def _reset_padding(self) -> None:
        self.generation = getattr(self, "generation", 0)
        self.n_full = None
        self.n_real = None
        self._n_local = None
        self.real_rows = None
        self.pad_rows = None

    def reset_buffers(self) -> None:
        super().reset_buffers()
        self._reset_padding()   # the next setup re-sizes the capacity and bumps `generation`

    def _next_n_full(self, n_local, n_ghost):
        if self.n_full is None or n_local != self._n_local or n_local + n_ghost > self.n_full:
            return n_local + int(math.ceil(n_ghost * self.HEADROOM)) + self.SLACK
        return self.n_full

    def setup_exchanger(self, feature_dim=None, partition_info=None, device=None, *, max_feature_dim=None) -> None:
        slots = self.persistent_slots > 0 and partition_info is not None and not self._is_single_rank()
        if slots:   # every persistent slot must hold n_full rows
            n_full = self._next_n_full(len(partition_info.partition_indices), int(partition_info.recv_offsets[-1]))
            self.exchanger.set_x_layout(2 + self.persistent_slots, n_full)
        alloc0 = self.exchanger.x_alloc_count()
        super().setup_exchanger(feature_dim, partition_info, device, max_feature_dim=max_feature_dim)
        if partition_info is None or self._is_single_rank():
            return
        n_local = len(partition_info.partition_indices)
        n_ghost = int(partition_info.recv_offsets[-1])
        n_full = self._next_n_full(n_local, n_ghost)
        if n_full != self.n_full or slots and self.exchanger.x_alloc_count() != alloc0:
            self.n_full = n_full
            self._n_local = n_local
            self.generation += 1
        self.n_real = n_local + n_ghost
        dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.real_rows = torch.arange(self.n_real, device=dev)
        self.pad_rows = torch.arange(self.n_real, self.n_full, device=dev)

    def feature_push_impl(self, features_to_push, partition_info):
        if self.n_full is not None and self.exchanger.replay_safe():
            # device-sync push: ghost rows and the padding (copies of row 0) up to n_full written on device
            self._wire_drift_flags(features_to_push.device)
            out = self.exchanger.feature_push_forward_dev(features_to_push.contiguous(), self.n_full)
            self._capture_flags()
            return out
        out = super().feature_push_impl(features_to_push, partition_info)
        if self.n_full is None or self.n_full == out.shape[0]:
            return out
        assert out.shape[0] == self.n_real, (out.shape, self.n_real)
        padded = out.new_empty(self.n_full, out.shape[1])
        padded[: self.n_real] = out
        padded[self.n_real:] = out[:1]
        return padded

    def feature_push_slot_impl(self, features_to_push, partition_info, slot):
        if not (0 <= slot < self.persistent_slots and self.n_full is not None and self.exchanger.replay_safe()):
            return None
        self._wire_drift_flags(features_to_push.device)
        out = self.exchanger.feature_push_forward_slot(features_to_push.contiguous(), self.n_full, 2 + slot)
        self._capture_flags()
        return out

    def feature_push_backward_impl(self, grad_output, input_feature_shape, partition_info):
        if self.n_full is not None and self.exchanger.replay_safe() and grad_output.shape[0] == self.n_full:
            self._wire_drift_flags(grad_output.device)
            return self.exchanger.feature_push_backward_dev(grad_output.contiguous())   # pad rows ignored on device
        if self.n_full is not None and grad_output.shape[0] == self.n_full != self.n_real:
            grad_output = grad_output[: self.n_real]
        return super().feature_push_backward_impl(grad_output, input_feature_shape, partition_info)
