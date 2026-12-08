from contextlib import nullcontext

# persistent inductor cache (see compile_cache.py); configured before fairchem's import, which makes inductor
# export its /tmp default
from dynamis_model.compile_cache import configure_compile_cache, set_size_tag

configure_compile_cache()
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
import torch.nn as nn
import numpy as np
from torch.profiler import record_function
from typing import List, Literal

try:
    from fairchem.core import pretrained_mlip
    from fairchem.core.datasets.atomic_data import AtomicData, warn_if_upcasting
    from fairchem.core.common.utils import conditional_grad
    from fairchem.core.common.registry import registry
    from fairchem.core.models.uma.escn_moe import eSCNMDMoeBackbone
    from fairchem.core.models.uma.nn.mole_utils import (
        model_search_and_replace,
        recursive_replace_so2_MOLE,
        replace_MOLE_with_linear,
    )
    from fairchem.core.units.mlip_unit import (
        InferenceSettings,
        guess_inference_settings,
    )
    from fairchem.core.units.mlip_unit.utils import tf32_context_manager
    from fairchem.core.units.mlip_unit.single_atom_patch import (
        single_atom_prediction_from_lookup,
    )
except ImportError as e:
    raise ImportError("fairchem-core must be installed to use UMAModel") from e

from dynamis_model.potential import DynamisModel
from dynamis_model.comm.exchanger import Exchanger, GPUDirectExchanger
from dynamis_model.comm.feature_push import FeaturePushToExchange
from dynamis_state import (
    DynamisState,
    PartitionMessagePassingInfo,
    radius_graph_pbc_cuda,
)

# Shared across every backend; re-exported under the historical private name so
# existing `from dynamis_model.nnp.uma import _EV_PER_A_TO_AMU_A_PER_FS2` keeps
# resolving to the one definition in dynamis_model.units.
from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2
from dynamis_model.nnp.det_ops import DEFAULT_DET_ITEMS

import inspect as _inspect
import os as _os

from fairchem.core.models.uma.escn_md_block import eSCNMD_Block as _eSCNMD_Block

# fairchem compat: Dynamis was written against fairchem-core 2.16 (blocks / edge-degree embedding take
# node_offset = data["gp_node_offset"]); >= 2.2x replaced it with scatter_target (local target index per edge).
_FC_SCATTER_TARGET = "scatter_target" in _inspect.signature(_eSCNMD_Block.forward).parameters

# several-rank call-path trims (DYNAMIS_UMA_OPT="" restores the previous path):
#   skip_last_push     no halo push after the last layer (the energy head reads node_embedding[:num_local] only)
#   type_cache         push the atom types once per halo (they change only with initialize_buffers)
#   direct_force_pull  ghost forces -> owners with one feature_push_backward instead of a dummy push + autograd
#   push_norm          push h = norm_1(x) (+ system embedding) at the start of every layer instead of x after it:
#                      ghost rows are only edge sources, so the receiver needs no x and no norm_1 over ghost rows
#                      (and the blocks carry the owned rows only: no concatenation with stale ghost rows)
#   slot_push          (padded device-sync exchanger) every push of a call is received straight into its own
#                      persistent transport slot and used in place (no new tensor + ghost gather per push)
_UMA_OPT = frozenset(x for x in _os.environ.get(
    "DYNAMIS_UMA_OPT", "skip_last_push,type_cache,direct_force_pull,push_norm,slot_push").split(",") if x)


def _needs_exchange() -> bool:
    """False on a single rank: the exchangers are identities there, and skipping FeaturePushToExchange also keeps its
    device Timer events (Where.Device) out of CUDA-graph captures of the model."""
    return not (dist.is_initialized() and dist.get_world_size() == 1)

_EV_PER_A_TO_AMU_A_PER_FS2 = EV_PER_A_TO_AMU_A_PER_FS2


def _block_local_atomwise(blk, x, n_local, x_edge, edge_index, wigner, wigner_inv_envelope, total_atoms,
                          sys_node_embedding=None, **offset_kw):
    """eSCNMD_Block.forward with the node-side half (edge-message residual, norm_2, FFN, residual) restricted to the
    n_local owned rows. Ghost rows of a block output are never read: the next halo exchange
    pushes x[:n_local] and overwrites every ghost row (also after the last layer). norm_1 and the edge-wise op still
    see all rows (ghosts are edge sources). Ghost rows of the result keep the block input (gradient 0 through them,
    as the exchange's backward gives them none)."""
    x_res = x
    h = blk.norm_1(x)
    if sys_node_embedding is not None:
        h[:, 0, :] = h[:, 0, :] + sys_node_embedding
    m = blk.edge_wise(h, x_edge, edge_index, wigner, wigner_inv_envelope,
                      total_atoms_across_gp_ranks=total_atoms, **offset_kw)
    xl = m[:n_local] + x_res[:n_local]
    xl = xl + blk.atom_wise(blk.norm_2(xl))
    return torch.cat([xl, x_res[n_local:]], 0)


def _block_push_norm(blk, x_local, push, x_edge, edge_index, wigner, wigner_inv_envelope, total_atoms,
                     sys_node_embedding=None, **offset_kw):
    """eSCNMD_Block.forward on the owned rows x_local only (push_norm): the owner computes h = norm_1(x) (+ system
    embedding) for its rows and pushes h; the ghost rows of h_full = push(h) are the only ghost data the block reads
    (edge sources). Same values as _block_local_atomwise (norm_1 and the embedding add are per row)."""
    n = x_local.shape[0]
    h = blk.norm_1(x_local)
    if sys_node_embedding is not None:
        h[:, 0, :] = h[:, 0, :] + sys_node_embedding[:n]
    h_full = push(h)
    m = blk.edge_wise(h_full, x_edge, edge_index, wigner, wigner_inv_envelope,
                      total_atoms_across_gp_ranks=total_atoms, **offset_kw)
    xl = m[:n] + x_local
    return xl + blk.atom_wise(blk.norm_2(xl))


def balance_channels_batched(
    emb: torch.Tensor,
    target: torch.Tensor,
    natoms_global: torch.Tensor,
    batch: torch.Tensor,
    start_idx: int,
    end_idx: int,
    num_local: int,
    target_offset: float = 0.0,
    fixed_order_sum: bool = True,
) -> torch.Tensor:
    out_emb = emb.clone()
    num_systems = len(natoms_global)
    n_channels = end_idx - start_idx

    channels_to_balance_local = emb[:num_local, 0, start_idx:end_idx]

    if num_systems == 1 and fixed_order_sum:
        # plain column sum: fixed reduction order (index_add_ into one row = fp32 atomics in eager AND under inductor
        # -> ~1e-7 run-to-run noise after every block, amplified to ~6e-4 in the forces by the TF32/FP16 roundings
        # downstream)
        system_sums = channels_to_balance_local.sum(0, keepdim=True)
    else:
        system_sums = torch.zeros(
            num_systems, n_channels, device=emb.device, dtype=emb.dtype
        )
        system_sums.index_add_(0, batch[:num_local], channels_to_balance_local)

    if dist.is_initialized() and dist.get_world_size() > 1:
        system_sums = dist_nn.all_reduce(system_sums, op=torch.distributed.ReduceOp.SUM)

    target_sums = (target - target_offset).unsqueeze(1).expand(-1, n_channels)

    corrections = (system_sums - target_sums) / natoms_global.unsqueeze(1)

    channels_to_balance_all = emb[:, 0, start_idx:end_idx]
    if num_systems == 1:
        # single system (every MD call): broadcast instead of corrections[batch]. Same values (batch is all 0); the
        # advanced-indexing backward is a sort-based index_put with N duplicate indices (1.5 ms per call at 16k W=2);
        # the broadcast backward is a plain deterministic row sum.
        out_emb[:, 0, start_idx:end_idx] = channels_to_balance_all - corrections
    else:
        out_emb[:, 0, start_idx:end_idx] = channels_to_balance_all - corrections[batch]

    return out_emb


@registry.register_model("distributed_escnmd_backbone")
class DistributedESCNMDBackbone(eSCNMDMoeBackbone):
    # determinism items of the backbone (det_ops.DET_ITEMS; set per instance by UMAModel via set_det_items)
    _det_gamma0 = "gamma0" in DEFAULT_DET_ITEMS
    _det_pos_diff = "pos_diff" in DEFAULT_DET_ITEMS
    _det_fixed_sums = "fixed_sums" in DEFAULT_DET_ITEMS

    def set_det_items(self, items) -> None:
        """the backbone part of UMAModel's determinism items (plain bools: cheap dynamo guards)"""
        self._det_gamma0 = "gamma0" in items
        self._det_pos_diff = "pos_diff" in items
        self._det_fixed_sums = "fixed_sums" in items

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Initialize exchanger with None, will be updated in initialize_buffers
        self._feature_exchanger: Exchanger | None = None
        self._distributed_state = None
        self.num_local = 0
        self.profiler = None  # CUDAEventProfiler for detailed timing
        self._cached_mole_coefficients = None  # MOLE cache for first-call pattern
        self.differentiable_exchange = (
            False  # Differentiable feature exchange for correct force gradients
        )

    def set_profiler(self, profiler):
        """Set profiler for detailed model timing."""
        self.profiler = profiler

    def _get_rotmat_and_wigner(self, edge_distance_vecs):
        """fairchem draws a RANDOM roll angle gamma per edge on every call (torch.rand in axis_angle_wigner_hybrid /
        init_edge_rot_euler_angles; meant for SO(2) data augmentation in training). The model is exactly invariant to
        gamma, but numerically (TF32 / FP16 GEMMs) every call then sees a different per-edge frame: energies / forces
        change by ~7e-4 rel (forces) from call to call and process to process, for the stock and the fused path.
        Dynamis uses gamma = 0 (det item "gamma0", on by default; free): a deterministic frame, and forces that are
        the exact gradient of ONE energy surface. This deviates from fairchem's inference (random roll per call); with
        _det_gamma0 = False fairchem's method is used."""
        if not self._det_gamma0:
            return super()._get_rotmat_and_wigner(edge_distance_vecs)
        gamma = edge_distance_vecs.new_zeros(edge_distance_vecs.shape[0])
        if self.use_quaternion_wigner:
            from fairchem.core.models.uma.common.quaternion import wigner_d_hybrid as _wh
            with record_function("obtain rotmat wigner quaternion"):
                return _wh.axis_angle_wigner_hybrid(
                    edge_distance_vecs,
                    self.lmax,
                    gamma=gamma,
                    coeffs=self.wigner_data.coeffs,
                    U_blocks=self.wigner_data.U_blocks,
                    custom_kernels=self.wigner_data.custom_kernels,
                )
        from fairchem.core.models.uma.common.rotation import eulers_to_wigner, init_edge_rot_euler_angles
        Jd_buffers = [getattr(self, f"Jd_{l}").type(edge_distance_vecs.dtype) for l in range(self.lmax + 1)]
        _, mbeta, malpha = init_edge_rot_euler_angles(edge_distance_vecs)   # its random roll is discarded
        wigner = eulers_to_wigner((-gamma, mbeta, malpha), 0, self.lmax, Jd_buffers)
        return wigner, torch.transpose(wigner, 1, 2).contiguous()

    def on_predict_check(self, data) -> None:
        """fairchem's merged-MOLE check compares the composition of THIS call's atoms with the one the model was merged
        on. In a domain-decomposed run those are the [local | ghost] atoms of one rank, whose composition changes with
        every halo rebuild / repartition (-> MergeMoleConsistencyError), while the MOLE coefficients Dynamis merges are
        the GLOBAL composition (set_MOLE_coefficients: all_reduce), which MD never changes -> check only on a single
        rank."""
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            return
        return super().on_predict_check(data)

    def set_MOLE_coefficients(self, atomic_numbers_full, batch_full, csd_mixed_emb):
        if self.num_experts == 0:
            return

        # OPTIMIZATION: Cache MOLE coefficients - compute once on first call, reuse forever.
        # In MD simulations with merge_mole=True, composition is static.
        cached = getattr(self, "_cached_mole_coefficients", None)
        if cached is not None:
            self.global_mole_tensors.expert_mixing_coefficients = cached
            return

        # Ensure inputs are on correct device
        if self.use_composition_embedding:
            device = self.composition_embedding.weight.device
            atomic_numbers_full = atomic_numbers_full.to(device)
            batch_full = batch_full.to(device)

        with torch.autocast(device_type=atomic_numbers_full.device.type, enabled=False):
            embeddings = []
            if self.use_composition_embedding:
                # Distributed Logic: Compute Global Mean Composition
                if dist.is_initialized():
                    num_local = self.num_local
                    if num_local is None:
                        num_local = atomic_numbers_full.shape[0]

                    if num_local > atomic_numbers_full.shape[0]:
                        num_local = atomic_numbers_full.shape[0]

                    local_an = atomic_numbers_full[:num_local]
                    local_comp = self.composition_embedding(local_an)
                    local_sum = local_comp.sum(0)
                    local_count = torch.tensor(
                        [num_local], device=device, dtype=local_sum.dtype
                    )

                    # Handle CPU tensors with NCCL backend (which doesn't support CPU all_reduce)
                    is_cpu = local_sum.device.type == "cpu"
                    if is_cpu and dist.get_backend() == "nccl":
                        local_sum_cuda = local_sum.cuda()
                        local_count_cuda = local_count.cuda()

                        local_sum_cuda = dist_nn.all_reduce(local_sum_cuda)
                        dist.all_reduce(local_count_cuda)

                        local_sum = local_sum_cuda.cpu()
                        local_count = local_count_cuda.cpu()
                    else:
                        local_sum = dist_nn.all_reduce(local_sum)
                        dist.all_reduce(local_count)

                    # Match eSCNMDMoeBackbone behavior for include_self
                    # Default version 1.0 uses include_self=True
                    if np.isclose(self.model_version, 1.0).item():
                        local_count = (
                            local_count + 1.0
                        )  # Denominator adds 1 (implicit 0-vector self)
                        # Numerator adds 0 (self value) -> no change

                    global_mean = local_sum / local_count

                    # Assume 1 system for MD inference usually
                    # If multiple systems, this logic needs batch-awareness?
                    # For now, replicate to match csd_mixed_emb shape [B, C]
                    # But index_reduce reduces to unique batch indices.
                    # In MD inference, batch is usually all 0s.
                    composition = global_mean.unsqueeze(0)

                else:
                    # Fallback to local calculation (Serial or Single Rank)
                    composition_by_atom = self.composition_embedding(
                        atomic_numbers_full
                    )
                    composition = composition_by_atom.new_zeros(
                        csd_mixed_emb.shape[0],
                        self.sphere_channels,
                    ).index_reduce_(
                        0,
                        batch_full,
                        composition_by_atom,
                        reduce="mean",
                        include_self=np.isclose(self.model_version, 1.0).item(),
                    )
                embeddings.append(composition.unsqueeze(0))
            embeddings.append(csd_mixed_emb[None])

            expert_mixing_coefficients_before_norm = self.routing_mlp(
                torch.vstack(embeddings)
                .transpose(0, 1)
                .reshape(csd_mixed_emb.shape[0], -1)
            )
            coefficients = self.mole_expert_coefficient_norm(
                self.mole_dropout(expert_mixing_coefficients_before_norm)
            )

            # Store in cache
            self._cached_mole_coefficients = coefficients

            self.global_mole_tensors.expert_mixing_coefficients = coefficients

    def balance_channels(
        self,
        x_message_prime: torch.Tensor,
        charge: torch.Tensor,
        spin: torch.Tensor,
        natoms: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.charge_channel_end > self.charge_channel_start:
            x_message_prime = balance_channels_batched(
                emb=x_message_prime,
                target=charge,
                natoms_global=natoms,
                batch=batch,
                start_idx=self.charge_channel_start,
                end_idx=self.charge_channel_end,
                num_local=self.num_local,
                target_offset=0.0,
                fixed_order_sum=self._det_fixed_sums,
            )
        if self.spin_channel_end > self.spin_channel_start:
            x_message_prime = balance_channels_batched(
                emb=x_message_prime,
                target=spin,
                natoms_global=natoms,
                batch=batch,
                start_idx=self.spin_channel_start,
                end_idx=self.spin_channel_end,
                num_local=self.num_local,
                target_offset=1.0,
                fixed_order_sum=self._det_fixed_sums,
            )
        return x_message_prime

    def forward(self, data_dict):
        if getattr(self, "_lean", None) is not None:   # fused path without torch.compile (uma_fused/lean_backbone)
            from dynamis_model.nnp.uma_fused.lean_backbone import lean_forward
            return lean_forward(self, data_dict)
        # Pre-computation (same as original)
        data_dict["atomic_numbers"] = data_dict["atomic_numbers"].long()
        data_dict["atomic_numbers_full"] = data_dict["atomic_numbers"]
        data_dict["batch_full"] = data_dict["batch"]

        csd_mixed_emb = self.csd_embedding(
            charge=data_dict["charge"],
            spin=data_dict["spin"],
            dataset=data_dict.get("dataset", default=None),
        )

        num_local = None
        if "num_local" in data_dict:
            num_local = data_dict["num_local"]
            if isinstance(num_local, torch.Tensor) and num_local.numel() == 1:
                num_local = num_local.item()
        self.num_local = num_local

        self.set_MOLE_coefficients(
            atomic_numbers_full=data_dict["atomic_numbers_full"],
            batch_full=data_dict["batch_full"],
            csd_mixed_emb=csd_mixed_emb,
        )
        if not self.regress_config.direct_forces:
            if self.regress_config.forces or self.regress_config.stress:
                data_dict["pos"].requires_grad_(True)
            if self.regress_config.stress:
                data_dict["cell"].requires_grad_(True)

        if self.profiler:
            self.profiler.start("generate_graph")
        with record_function("generate_graph"):
            graph_dict = self._generate_graph(data_dict)
            if (self._det_pos_diff and not self.otf_graph and len(data_dict["natoms"]) == 1
                    and graph_dict["edge_index"] is data_dict["edge_index"]):
                # same edge vectors as fairchem's external-graph branch, but through dynamis::pos_diff, whose backward
                # (the forces) is a deterministic sorted accumulation instead of inductor's fp32 atomic scatter;
                # fairchem's own vec is then dead code (eliminated under compile)
                from dynamis_model.nnp.det_ops import pos_diff
                ei = data_dict["edge_index"]
                shifts = data_dict["cell_offsets"].to(data_dict["cell"].dtype) @ data_dict["cell"].squeeze(0)
                vec = pos_diff(data_dict["pos"], ei[0], ei[1]) + shifts
                graph_dict["edge_distance_vec"] = vec
                graph_dict["edge_distance"] = torch.linalg.norm(vec, dim=-1, keepdim=False)
        if self.profiler:
            self.profiler.stop("generate_graph")

        # DYNAMIS OPTIMIZATION: Filter redundant edges early
        # Keep reference to original edges for MOLE stats
        original_edge_index = graph_dict["edge_index"]

        # Filter if num_local is valid
        filtered_to_local = "edges_local_only" in data_dict   # UMAModel.__call__ already dropped ghost-target edges
        if (
            not filtered_to_local
            and num_local is not None
            and isinstance(num_local, int)
            and num_local < data_dict["pos"].shape[0]
        ):
            self.num_local = num_local

            mask = graph_dict["edge_index"][1] < num_local

            # Apply filter to all edge tensors
            graph_dict["edge_index"] = graph_dict["edge_index"][:, mask]

            if "edge_distance" in graph_dict:
                graph_dict["edge_distance"] = graph_dict["edge_distance"][mask]

            if "edge_distance_vec" in graph_dict:
                graph_dict["edge_distance_vec"] = graph_dict["edge_distance_vec"][mask]

            if "cell_offsets" in graph_dict:
                graph_dict["cell_offsets"] = graph_dict["cell_offsets"][mask]
            filtered_to_local = True

        if graph_dict["edge_index"].numel() == 0:
            raise ValueError(f"No edges found. Check cutoff {self.cutoff}.")

        if self.profiler:
            self.profiler.start("wigner")
        with record_function("obtain wigner"):
            wigner, wigner_inv = self._get_rotmat_and_wigner(
                graph_dict["edge_distance_vec"],
            )
            coefficient_index = (
                self.coefficient_index if self.mmax != self.lmax else None
            )
            wigner, wigner_inv = self.backend.prepare_wigner(
                wigner,
                wigner_inv,
                self.mappingReduced,
                coefficient_index,
            )
        if self.profiler:
            self.profiler.stop("wigner")

        if self.profiler:
            self.profiler.start("atom_embedding")
        with record_function("atom embedding"):
            x_message = torch.zeros(
                data_dict["atomic_numbers"].shape[0],
                self.sph_feature_size,
                self.sphere_channels,
                device=data_dict["pos"].device,
                dtype=data_dict["pos"].dtype,
            )
            x_message[:, 0, :] = self.sphere_embedding(data_dict["atomic_numbers"])
        if self.profiler:
            self.profiler.stop("atom_embedding")

        sys_node_embedding = csd_mixed_emb[data_dict["batch"]]
        x_message[:, 0, :] = x_message[:, 0, :] + sys_node_embedding

        self.set_MOLE_sizes(
            nsystems=csd_mixed_emb.shape[0],
            batch_full=data_dict["batch_full"],
            edge_index=original_edge_index,
        )
        self.log_MOLE_stats()

        if self.profiler:
            self.profiler.start("edge_embedding")
        with record_function("edge embedding"):
            dist_scaled = graph_dict["edge_distance"] / self.cutoff
            edge_envelope = self.envelope(dist_scaled).reshape(-1, 1)
            # The umas_fast_gpu backend packs wigner_inv into 2D [E, 35]; the others keep
            # it 3D [E, L, L]. A [E, 1, 1] envelope would broadcast the 2D case to [E, E, 35].
            if wigner_inv.ndim == 3:
                edge_envelope = edge_envelope.unsqueeze(-1)
            edge_distance_embedding = self.distance_expansion(
                graph_dict["edge_distance"]
            )
            source_embedding = self.source_embedding(
                data_dict["atomic_numbers_full"][graph_dict["edge_index"][0]]
            )
            target_embedding = self.target_embedding(
                data_dict["atomic_numbers_full"][graph_dict["edge_index"][1]]
            )
            x_edge = torch.cat(
                (edge_distance_embedding, source_embedding, target_embedding), dim=1
            )

            # Exchange before edge_degree_embedding?
            # edge_degree_embedding uses neighbors. If neighbors are ghosts, we need their features.
            # But x_message is just initialized from atomic numbers.
            # Atomic numbers of ghosts are already known (exchanged in structural halo).
            # So x_message for ghosts is locally computable at this stage!
            # No exchange needed yet.

            wigner_inv_envelope = wigner_inv * edge_envelope

            if _FC_SCATTER_TARGET:  # fairchem >= 2.2x: (x, x_edge, scatter_target, wigner_inv_env)
                x_message = self.edge_degree_embedding(
                    x_message,
                    x_edge,
                    graph_dict["edge_index"][1],
                    wigner_inv_envelope,
                )
            else:
                x_message = self.edge_degree_embedding(
                    x_message,
                    x_edge,
                    graph_dict["edge_index"],
                    wigner_inv_envelope,
                    data_dict["gp_node_offset"],
                )
            push_norm = (
                "push_norm" in _UMA_OPT
                and self._feature_exchanger is not None
                and _needs_exchange()
                and isinstance(self.num_local, int)
                and 0 < self.num_local < x_message.shape[0]
                and not getattr(self, "enable_overlap", False)
            )
            # persistent receive slots: one per push of the call (padded device-sync exchanger, see slot_push)
            slot_of = (lambda k: k) if "slot_push" in _UMA_OPT else (lambda k: None)
            if push_norm:
                x_message = x_message[: self.num_local]   # ghost rows come as norm_1 output at every layer
            elif self._feature_exchanger is not None and _needs_exchange():
                x_message = self._feature_exchanger.push(
                    x_message[: self.num_local], self._distributed_state, slot=slot_of(0)
                )
        if self.profiler:
            self.profiler.stop("edge_embedding")

        # Update spherical node embeddings (Message Passing Layers)
        # Prepare local_edge_index for efficient message passing
        # We only need to aggregate messages INTO local atoms.
        # Edges where destination (edge_index[1]) is a ghost atom can be skipped.

        effective_num_local = (
            self.num_local if self.num_local > 0 else data_dict["pos"].shape[0]
        )

        # Every target is already local when the edges were filtered above or num_local covers all atoms: the
        # mask would be all True -> skip the boolean indexing (nonzero = a host sync per call, and not CUDA-graph
        # capturable). Exactly the same result.
        all_targets_local = filtered_to_local or (
            isinstance(self.num_local, int)
            and self.num_local >= data_dict["pos"].shape[0]
        )
        if all_targets_local:
            local_dest_mask = None
            local_edge_index = graph_dict["edge_index"]
        else:
            local_dest_mask = graph_dict["edge_index"][1] < effective_num_local
            local_edge_index = graph_dict["edge_index"][:, local_dest_mask]

        # === OVERLAP OPTIMIZATION (Area 3) ===
        # Check config flag first to avoid any overhead when disabled
        use_overlap = getattr(self, "enable_overlap", False)

        with record_function("layer_radial_emb"):
            x_edge_per_layer = self.backend.get_layer_radial_emb(x_edge, self)

        if use_overlap:
            # Only compute overlap-related tensors when enabled
            _could_use_overlap = (
                hasattr(self, "interior_mask")
                and self.interior_mask is not None
                and self.interior_mask.numel() > 0
                and dist.get_world_size() > 1
            )

            if not _could_use_overlap:
                use_overlap = False
            else:
                if local_dest_mask is None:
                    local_dest_mask = torch.ones(
                        graph_dict["edge_index"].shape[1],
                        dtype=torch.bool,
                        device=graph_dict["edge_index"].device,
                    )
                # Filter x_edge for overlap path
                local_x_edge_per_layer = [
                    x_edge_per_layer[i][local_dest_mask] for i in range(self.num_layers)
                ]

                # Build masks for interior edges (dst is interior atom)
                # and boundary edges (dst is boundary atom)
                interior_atom_mask = self.interior_mask.to(local_edge_index.device)

                # Edge goes to interior atom if dst is marked as interior
                interior_edge_mask = interior_atom_mask[local_edge_index[1]]
                boundary_edge_mask = ~interior_edge_mask

                # Pre-filter edges for interior and boundary
                interior_edge_index = local_edge_index[:, interior_edge_mask]
                boundary_edge_index = local_edge_index[:, boundary_edge_mask]

                # === Area 3 Fix: Pre-compute Wigner filtered tensors ONCE (not per-layer) ===
                def _filter_wigner_once(wigner_dict, mask, full_mask):
                    """Filter wigner dict by edge mask, relative to local_dest_mask"""
                    if wigner_dict is None:
                        return None
                    if isinstance(wigner_dict, dict):
                        filtered = {}
                        for k, v in wigner_dict.items():
                            if (
                                isinstance(v, torch.Tensor)
                                and v.shape[0] == graph_dict["edge_index"].shape[1]
                            ):
                                filtered[k] = v[full_mask][mask]
                            else:
                                filtered[k] = v
                        return filtered
                    elif isinstance(wigner_dict, torch.Tensor):
                        return wigner_dict[full_mask][mask]
                    return wigner_dict

                # Log overlap stats once (skip under torch.compile to avoid dynamo errors)
                if (
                    not hasattr(self, "_logged_overlap_stats")
                    and not torch.compiler.is_compiling()
                ):
                    interior_count = interior_atom_mask.sum().item()
                    total_local = self.num_local
                    interior_edges = interior_edge_index.shape[1]
                    boundary_edges = boundary_edge_index.shape[1]
                    if self.exchanger.rank == 0:
                        print(
                            f"Overlap enabled: {interior_count}/{total_local} interior atoms ({100*interior_count/total_local:.1f}%)"
                        )
                        print(
                            f"  Interior edges: {interior_edges}, Boundary edges: {boundary_edges}"
                        )
                    self._logged_overlap_stats = True

        # Compute correct local count for exchange calls
        _local_count_for_exchange = self.num_local

        # Update spherical node embeddings (Message Passing Layers)
        for i in range(self.num_layers):
            # === Wigner filtering: first iteration only (results reused) ===
            if i == 0 and local_dest_mask is None:
                local_wigner = wigner
                local_wigner_inv_envelope = wigner_inv_envelope
                local_x_edge_per_layer = x_edge_per_layer
            elif i == 0:
                with record_function("wigner_filter"):
                    local_wigner = wigner
                    if isinstance(wigner, dict):
                        local_wigner = {}
                        for k, v in wigner.items():
                            if (
                                isinstance(v, torch.Tensor)
                                and v.shape[0] == graph_dict["edge_index"].shape[1]
                            ):
                                local_wigner[k] = v[local_dest_mask]
                            else:
                                local_wigner[k] = v
                    elif isinstance(wigner, torch.Tensor):
                        local_wigner = wigner[local_dest_mask]

                    local_wigner_inv = wigner_inv
                    if wigner_inv is not None:
                        if isinstance(wigner_inv, dict):
                            assert False, "wigner_inv should be torch.Tensor"
                            local_wigner_inv = {}
                            for k, v in wigner_inv.items():
                                if (
                                    isinstance(v, torch.Tensor)
                                    and v.shape[0] == graph_dict["edge_index"].shape[1]
                                ):
                                    local_wigner_inv[k] = v[local_dest_mask]
                                else:
                                    local_wigner_inv[k] = v
                        elif isinstance(wigner_inv, torch.Tensor):
                            local_wigner_inv = wigner_inv[local_dest_mask]

                    local_edge_envelope = (
                        edge_envelope[local_dest_mask]
                        if edge_envelope is not None
                        else None
                    )
                    local_wigner_inv_envelope = local_wigner_inv * local_edge_envelope
                    local_x_edge_per_layer = [
                        x_edge_per_layer[i][local_dest_mask]
                        for i in range(self.num_layers)
                    ]

            # Now run the block with updated ghost features
            if self.profiler:
                self.profiler.start(f"mp_block_{i}")
            with record_function(f"message passing {i}"):
                if _FC_SCATTER_TARGET:
                    offset_kw = dict(scatter_target=local_edge_index[1])
                else:
                    offset_kw = dict(node_offset=data_dict["gp_node_offset"])
                local_rows = (
                    self._feature_exchanger is not None
                    and _needs_exchange()
                    and isinstance(self.num_local, int)
                    and 0 < self.num_local < x_message.shape[0]
                )
                if push_norm:
                    x_message = _block_push_norm(
                        self.blocks[i],
                        x_message,
                        lambda h, _i=i: self._feature_exchanger.push(h, self._distributed_state, slot=slot_of(_i)),
                        local_x_edge_per_layer[i],
                        local_edge_index,
                        local_wigner,
                        local_wigner_inv_envelope,
                        data_dict["atomic_numbers_full"].shape[0],
                        sys_node_embedding=sys_node_embedding,
                        **offset_kw,
                    )
                elif local_rows:   # node-side work on owned rows only (ghost rows are overwritten by the exchange)
                    x_message = _block_local_atomwise(
                        self.blocks[i],
                        x_message,
                        self.num_local,
                        local_x_edge_per_layer[i],
                        local_edge_index,
                        local_wigner,
                        local_wigner_inv_envelope,
                        data_dict["atomic_numbers_full"].shape[0],
                        sys_node_embedding=sys_node_embedding,
                        **offset_kw,
                    )
                else:
                    x_message = self.blocks[i](
                        x_message,
                        local_x_edge_per_layer[i],
                        local_edge_index,
                        local_wigner,
                        local_wigner_inv_envelope,
                        total_atoms_across_gp_ranks=data_dict["atomic_numbers_full"].shape[
                            0
                        ],
                        sys_node_embedding=sys_node_embedding,
                        **offset_kw,
                    )
                x_message = self.balance_channels(
                    x_message,
                    charge=data_dict["charge"],
                    spin=data_dict["spin"],
                    natoms=data_dict["num_global"],
                    batch=data_dict["batch"],
                )
            if self.profiler:
                self.profiler.stop(f"mp_block_{i}")

            # === Feature exchange ===
            if self.profiler:
                self.profiler.start(f"feature_exchange_{i}")
            # after the last layer the ghost rows are never read (energy head: node_embedding[:num_local]; the final
            # norm is per row) -> no push, and no backward push either
            last = i == self.num_layers - 1 and "skip_last_push" in _UMA_OPT
            if self._feature_exchanger is not None and _needs_exchange() and not last and not push_norm:
                x_message = self._feature_exchanger.push(
                    x_message[:_local_count_for_exchange], self._distributed_state, slot=slot_of(i + 1)
                )
            if self.profiler:
                self.profiler.stop(f"feature_exchange_{i}")
        # Final layer norm
        x_message = self.norm(x_message)

        out = {
            "node_embedding": x_message,
            "batch": data_dict["batch"],
        }
        return out

    def merge_MOLE_model(self, data):
        if (
            self.num_experts == 0
        ):  # NOTE: if composition changes after the first time this is called, the model will give bad outputs
            return self

        # Extract num_local for distributed composition calculation
        if "num_local" in data:
            nl = data["num_local"]
            if isinstance(nl, torch.Tensor):
                self.num_local = int(nl.item())
            else:
                self.num_local = int(nl)

        csd_mixed_emb = self.csd_embedding(
            charge=data["charge"],
            spin=data["spin"],
            dataset=data.get("dataset", default=None),
        )
        self.set_MOLE_coefficients(
            atomic_numbers_full=data["atomic_numbers"],
            batch_full=data["batch"],
            csd_mixed_emb=csd_mixed_emb,
        )

        if self.mole_type != "so2":
            raise ValueError("Only mole_type=so2 supported for merging")

        model_search_and_replace(
            self, recursive_replace_so2_MOLE, replace_MOLE_with_linear
        )

        # drop moe parameters from merged model
        self.routing_mlp = None
        self.composition_embedding = None
        self.num_experts = 0

        # create a new non moe model and load weights into there
        # CRITICAL: Use DistributedESCNMDBackbone to preserve our custom class logic!
        # We must disable experts in the new instance so it matches the merged (dense) weights.
        new_kwargs = self.parent_kwargs.copy()
        new_kwargs["num_experts"] = 0
        new_kwargs["use_composition_embedding"] = (
            False  # Merged model doesn't use this routing embedding
        )

        new_model = DistributedESCNMDBackbone(**new_kwargs)
        new_model.load_state_dict(self.state_dict())

        # Preserve distributed components
        new_model._feature_exchanger = self._feature_exchanger
        new_model._distributed_state = self._distributed_state
        new_model.enable_overlap = getattr(self, "enable_overlap", False)
        new_model.differentiable_exchange = getattr(
            self, "differentiable_exchange", False
        )
        new_model.interior_mask = getattr(self, "interior_mask", None)
        if hasattr(self, "num_local"):
            new_model.num_local = self.num_local

        new_model.eval()
        return new_model


class FP64EnergyBlock(nn.Module):
    """The per-atom energy MLP (fairchem MLP_EFS_Head.energy_block: Linear-SiLU-Linear-SiLU-Linear, [N,128] -> [N,1])
    evaluated in FP64, returned in the input dtype. Under TF32 (forced by the fused path, and by fairchem's turbo
    settings) this head alone biases the energy by ~-6.8e-5 eV/atom (-1.09 eV at 16k atoms, vs an FP32 reference);
    in FP64 the matmuls are DGEMMs, which TF32 never touches: robust to the global allow_tf32 /
    float32_matmul_precision state, to torch.compile (precision baked at compile time) and to CUDA-graph capture.
    Weights stay the wrapped module's fp32 parameters (cast per call: 3 tiny casts, no state; works with the later
    model.to(dtype) and the in-place MOLE merge of the Sequential's layers). The backward (forces) runs in FP64
    through the same ops."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        y = x.to(torch.float64)
        for m in self.inner:
            if isinstance(m, nn.Linear):
                y = torch.nn.functional.linear(
                    y, m.weight.to(torch.float64), None if m.bias is None else m.bias.to(torch.float64))
            elif any(True for _ in m.parameters()) or any(True for _ in m.buffers()):
                # e.g. an unmerged MOLE layer (merge_mole=False): fp64 copies of its tensors for this call
                pb = {n: t.to(torch.float64) if t.is_floating_point() else t
                      for n, t in list(m.named_parameters()) + list(m.named_buffers())}
                y = torch.func.functional_call(m, pb, (y,))
            else:
                y = m(y)   # SiLU
        return y.to(x.dtype)


def _install_fp64_energy_head(head) -> bool:
    eb = getattr(head, "energy_block", None)
    if isinstance(eb, FP64EnergyBlock) or not isinstance(eb, nn.Sequential):
        return False
    # the Linears are still MOLE layers here (UMA checkpoints); the MOLE merge (first predict) replaces them IN PLACE
    # inside this Sequential -> wrap the Sequential itself, dispatch per layer type at call time
    head.energy_block = FP64EnergyBlock(eb)
    return True


class MaskedHeadWrapper(nn.Module):
    def __init__(self, original_head):
        super().__init__()
        self.original_head = original_head

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "original_head":
                raise
            return getattr(self.original_head, name)

    @conditional_grad(torch.enable_grad())
    def forward(
        self, data: AtomicData, emb: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        prefix = getattr(self.original_head, "prefix", None)
        energy_key = f"{prefix}_energy" if prefix else "energy"
        forces_key = f"{prefix}_forces" if prefix else "forces"

        # 2. Fix ONLY the output scalar energy for distributed parity
        if "num_local" in data:
            outputs = {}
            num_local = int(data["num_local"])

            # Re-extract the L=0 scalar embedding directly (shape: [N, C])
            # emb["node_embedding"] is [N, (lmax+1)^2, C]. Index 0 is exactly L=0.
            scalar_embedding = emb["node_embedding"][:num_local, 0, :]

            # Recompute the per-atom energies manually using the head's block
            node_energies = self.original_head.energy_block(scalar_embedding).view(-1)
            # Sum ONLY the local atoms
            local_energy = node_energies.sum().view(1)

            # Apply mean reduction if the underlying model is configured for it
            if getattr(self.original_head, "reduce", "sum") == "mean":
                local_energy = local_energy / num_local

            # Safely overwrite the returned energy scalar in the outputs dictionary
            outputs[energy_key] = local_energy

            if data.pos.requires_grad:
                # Calculate gradient of masked energy w.r.t all positions (local + ghost)
                correct_forces = (
                    -1
                    * torch.autograd.grad(
                        local_energy,
                        data.pos,
                        # create_graph=self.training, # Retain graph if training
                        # retain_graph=True
                    )[0]
                )
                outputs[forces_key] = correct_forces
        else:
            outputs = self.original_head(data, emb)
            outputs[energy_key] = outputs[energy_key]
            if forces_key in outputs:
                outputs[forces_key] = outputs[forces_key]
        return outputs


def _default_exchanger(graph_mode: bool, pad_halo: bool, multi_rank: bool):
    """Default halo exchanger: GPUDirectExchanger (CUDA IPC / Fabric). With fused_graph on several ranks and pad_halo,
    PaddedGPUDirectExchanger: its capacity-padded ghost block keeps the row count, so a halo rebuild that fits re-uses
    the captured graph segments instead of re-capturing."""
    if graph_mode and multi_rank and pad_halo:
        from dynamis_model.comm.exchanger import PaddedGPUDirectExchanger

        return PaddedGPUDirectExchanger
    return GPUDirectExchanger


def _node_headroom(exchanger) -> float | None:
    """Node-capacity headroom of the fused edge blocks (None = edge_block's default). With the padded halo the ghost
    capacity regrows in long runs (N_full +10 %): keep the fused op's node capacity ahead of it, else N > N_cap
    re-allocates the op mid-run (~15 s kernel re-compile). Padded multi-GPU graph mode only: at W = 1 (constant N)
    the bigger node buffers cost ~0.4 ms at 16k. DYNAMIS_UMA_CAP_N_HEADROOM (edge_block) wins if set."""
    from dynamis_model.comm.exchanger import PaddedGPUDirectExchanger

    if isinstance(exchanger, PaddedGPUDirectExchanger) and "DYNAMIS_UMA_CAP_N_HEADROOM" not in _os.environ:
        from dynamis_model.nnp.uma_fused import edge_block

        return max(edge_block.CAP_N_HEADROOM, 1.5)
    return None


class _PrevalidatedAtomicData(AtomicData):
    """AtomicData built by UMAModel.__call__ from tensors that are consistent by construction: no per-call
    validate() (host syncs). Used on the fused_graph path only; everything else is fairchem's AtomicData."""

    def validate(self):
        pass


class UMAModel(DynamisModel):
    def __init__(
        self,
        model_name: str,
        dataset: str,
        global_rank: int = None,
        inference_settings: InferenceSettings | str = "default",  # "turbo",
        overrides: dict | None = None,
        device: str | torch.device | None = None,
        exchanger: Exchanger | type[Exchanger] | None = None,
        deterministic: bool = False,
        fused: bool = False,
        fused_graph: bool = False,
        skin: float = 0.0,
        graph_edge_pad: float = 1.01,
        pad_halo: bool = True,
        fp16_parts: str = "all,wig32",
        energy_head_fp64: bool = True,
    ):
        """deterministic: debug option. True -> bitwise reproducible energies and forces on one rank (call to call
        and process to process; fixed order for every fp32 scatter, fixed inductor reduction configs), at ~+16 %
        time and ~+12 % peak memory. False (default): only the free items (det_ops.DEFAULT_DET_ITEMS: fixed Wigner
        frame gamma = 0, fixed-order single-system sums); forces then vary from call to call within the TF32 noise
        (see docs/uma_stock_changes.md).

        Options of the fused path (docs/uma_fused/README.md, "Switches"):

        fused: fused UMA-s edge blocks (dynamis_model.nnp.uma_fused: FP16 operands / fp32 accumulation, CUDA-graph
            capacity mode) + fairchem kernel patches; forces TF32 settings.
        fused_graph: (with fused) capture the predict (forward + forces) as CUDA graph(s)
            (dynamis_fused.graphed_uma_call): one whole-call graph on a single rank; on several ranks one graph per
            segment between the halo pushes, which run eagerly in between (graphed_predict.PiecewiseGraph; any
            exchanger). Call release_graphs() (or Simulator.close()) on every rank before
            destroy_process_group(): on several ranks the graphs hold captured NCCL collectives.
        skin: (fused_graph, one rank) Verlet skin in A of the reused neighbour list; 0 = rebuild every call.
        graph_edge_pad: (fused_graph) edge capacity of the graph = graph_edge_pad * E.
        pad_halo: (fused_graph, several ranks, default exchanger) PaddedGPUDirectExchanger with a capacity-padded
            ghost block, halo rebuilds that fit keep the captured segments (False: GPUDirectExchanger, every halo
            rebuild re-captures).
        fp16_parts: (fused) FP16 GEMMs outside the edge op + exact Wigner, see fp16_patches.py; "off" = none.
        energy_head_fp64: per-atom energy MLP in FP64 (both paths).
        """
        from dynamis_model.nnp import det_ops

        self.deterministic = bool(deterministic)
        self._det_items = frozenset(det_ops.ALL_DET_ITEMS if self.deterministic else det_ops.DEFAULT_DET_ITEMS)
        configure_compile_cache()   # no-op if done at import
        self.fused = bool(fused)
        self._fused_applied = False
        self.fused_graph = bool(fused_graph) and self.fused
        self._graphed = None
        self.skin = float(skin)
        self.graph_edge_pad = float(graph_edge_pad)
        self.fp16_parts = fp16_parts
        if self.fused:
            # the fused path keeps bitwise repeatable calls / graph replays: its edge kernels have no atomics; add the
            # two items that remove the remaining fp32 atomics of its non-fused parts (force scatter of the edge
            # vectors, gate expansion). The backend item stays opt-in (deterministic=True): the fused path replaces
            # the backend's node scatters it would make deterministic.
            self._det_items = self._det_items | det_ops.FUSED_DET_ITEMS
        if isinstance(device, torch.device):
            self.device = (
                device.type
            )  # make sure this is a str because fairchem needs str (with no ordinal)
        else:
            self.device = device
        self.global_rank = global_rank
        self.dataset = dataset
        inference_settings = guess_inference_settings(inference_settings)
        if self.fused:
            from dynamis_model.nnp.uma_fused.dynamis_fused import fused_inference_settings

            inference_settings = fused_inference_settings(inference_settings)
        if overrides is None:
            overrides = {"backbone": {"model": "distributed_escnmd_backbone"}}
        elif "backbone" not in overrides:
            overrides["backbone"] = {"model": "distributed_escnmd_backbone"}
        else:
            overrides["backbone"]["model"] = "distributed_escnmd_backbone"
        # fairchem 2.22's Triton edge kernels use int32 row offsets -> illegal address at E > 932k edges (one GPU,
        # >= ~26k CH4/O2 atoms): load an int64 copy of the kernels (no cost; upstream bug)
        from dynamis_model.nnp.fairchem_int64 import patch_fairchem_triton_int64

        patch_fairchem_triton_int64()
        self.predictor = pretrained_mlip.get_predict_unit(
            model_name, inference_settings, overrides, self.device
        )
        self.main_model = self.predictor.model.module
        self._set_backbone_det_items(self.main_model.backbone)
        self.main_model.output_heads["energyandforcehead"].head = MaskedHeadWrapper(
            self.main_model.output_heads["energyandforcehead"].head
        )
        # energy head out of TF32 (both the stock and the fused path run the head through
        # MaskedHeadWrapper.original_head.energy_block)
        self.head_fp64 = False
        if energy_head_fp64:
            self.head_fp64 = _install_fp64_energy_head(
                self.main_model.output_heads["energyandforcehead"].head.original_head)

        self.num_layers = self.main_model.backbone.num_layers
        self.max_feature_dim = max(
            3,
            int(
                self.main_model.backbone.sph_feature_size
                * self.main_model.backbone.sphere_channels
            ),
        )
        # fairchem caps each target's neighbours (max_neighbors, degeneracy-tolerant);
        # rebuild the same graph instead of the full radius graph.
        self.max_num_neighbors = int(self.main_model.backbone.max_neighbors)
        self.enforce_max_strictly = bool(
            self.main_model.backbone.enforce_max_neighbors_strictly
        )

        # `exchanger` may be None (default: GPUDirectExchanger; PaddedGPUDirectExchanger for fused_graph on several
        # ranks, see _default_exchanger), an Exchanger subclass or an instance.
        # The padded default needs the world size: if the process group is not initialised yet, the choice is made
        # by the first initialize_buffers (always after init_process_group, before any setup).
        self._pad_halo_pending = False
        if exchanger is None:
            multi_rank = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
            self.exchanger: Exchanger = _default_exchanger(self.fused_graph, pad_halo, multi_rank)(
                max_feature_dim=self.max_feature_dim
            )
            self._pad_halo_pending = (
                self.fused_graph and pad_halo and not (dist.is_available() and dist.is_initialized())
            )
        elif isinstance(exchanger, type):
            self.exchanger = exchanger(max_feature_dim=self.max_feature_dim)
        else:
            self.exchanger = exchanger
        self.main_model.backbone._feature_exchanger = self.exchanger
        # bumped by every initialize_buffers (a repartition / halo rebuild replaces the exchanger's index tensors and
        # push targets, and may re-allocate its buffers, all baked into a whole-call CUDA graph) -> part of the graph key
        self._buffers_epoch = 0
        # bumped by EVERY initialize_buffers (also a padded halo rebuild that keeps all shapes): identity of the ghost
        # set / row order, for state derived from it (skin candidates, cached ghost atom types). Collective: all ranks
        # bump it at the same call, so decisions keyed on it are taken by all ranks alike.
        self._halo_epoch = 0
        self._types_cache = None   # (halo epoch, pushed atom types)
        self._skin_nl = None    # SkinNeighborList (skin > 0)
        self._skin_tok = None

    def _set_backbone_det_items(self, bb) -> None:
        inner = getattr(bb, "_orig_mod", bb)
        if isinstance(inner, DistributedESCNMDBackbone):
            inner.set_det_items(self._det_items)

    def _compile_context(self):
        """deterministic + compile: reduction configs by a fixed rule, not by timing (compiled forces equal from
        process to process), scoped to this model's calls (they compile and recompile inside predict)"""
        if "inductor" in self._det_items and self.predictor.inference_settings.compile:
            from dynamis_model.nnp.det_ops import fixed_inductor_reduction_configs_patch

            return fixed_inductor_reduction_configs_patch()
        return nullcontext()

    @property
    def position_exchanger(self) -> Exchanger:
        return self.exchanger

    @property
    def atom_type_exchanger(self) -> Exchanger:
        return self.exchanger

    def initialize_buffers(
        self,
        partition_info: PartitionMessagePassingInfo,
        device: Literal["cuda", "cpu"] | None = None,
    ) -> None:
        device = device or self.device
        if self._pad_halo_pending:
            self._pad_halo_pending = False
            if dist.get_world_size() > 1:
                self.exchanger = _default_exchanger(True, True, True)(max_feature_dim=self.max_feature_dim)
        if ("slot_push" in _UMA_OPT and getattr(self.exchanger, "padded", False)
                and _os.environ.get("DYNAMIS_PUSH_SYNC") != "host" and _os.environ.get("DYNAMIS_UMA_PIECEWISE") != "1"):
            # (slots need the device-sync push inside one whole-call graph; otherwise keep the two-slot buffer)
            # one persistent receive slot per push of a call: num_layers (push_norm: one per layer; else the
            # embedding push + one after every layer but the last), + 1 if the last layer pushes too
            self.exchanger.persistent_slots = self.main_model.backbone.num_layers + (
                0 if {"push_norm", "skip_last_push"} & _UMA_OPT else 1)
        self.exchanger.setup_exchanger(
            feature_dim=self.max_feature_dim,
            partition_info=partition_info,
            device=device,
        )
        self.main_model.backbone._feature_exchanger = self.exchanger
        # collective (initialize_buffers runs on every rank from Simulator.setup / sync_and_repartition /
        # rebuild_halo) -> every rank re-captures its whole-call graph at the next call
        # Padded exchangers: only a capacity re-allocation (their `generation`, also in the graph key)
        # changes what a graph baked in; a halo rebuild that fits only rewrites index content in place -> no bump.
        if not getattr(self.exchanger, "padded", False):
            self._buffers_epoch += 1
        self._halo_epoch += 1

    def release_graphs(self) -> None:
        """Drop the CUDA graph(s) of the call (and their private memory pool) before process teardown.

        Call on every rank before dist.barrier() / destroy_process_group() (Simulator end, driver exit): on several
        ranks the graphs hold captured NCCL kernels (balance_channels all_reduces)."""
        g, self._graphed = self._graphed, None
        if g is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            g.graph = g.out = g.static = g.inputs = None
            del g
            import gc
            gc.collect()
            torch.cuda.synchronize()

    def predict(
        self, data: AtomicData, undo_element_references: bool = True
    ) -> dict[str, torch.tensor]:
        with self._compile_context():
            return self._predict(data, undo_element_references)

    def _predict(self, data: AtomicData, undo_element_references: bool) -> dict[str, torch.tensor]:
        if not self.predictor.lazy_model_intialized:
            self.predictor._lazy_init(data)
            # fairchem's prepare_for_inference binds eSCNMDMoeBackbone.on_predict_check onto the merged backbone
            # INSTANCE (shadowing the class override) -> re-bind Dynamis' distributed-aware check
            import types

            bb = self.predictor.model.module.backbone
            inner = getattr(bb, "_orig_mod", bb)
            if isinstance(inner, DistributedESCNMDBackbone):
                inner.on_predict_check = types.MethodType(DistributedESCNMDBackbone.on_predict_check, inner)
                if inner is not bb:
                    bb.on_predict_check = inner.on_predict_check
            # after _lazy_init (the MOLE merge replaced the backbone), before its first (compiled) call
            self._set_backbone_det_items(bb)
            # deterministic: no fp32 atomics left in the forward or backward (per-instance patches, see det_ops)
            from dynamis_model.nnp.det_ops import patch_execution_backend, patch_gate_activations

            if "gate" in self._det_items:
                patch_gate_activations(bb)
            if "backend" in self._det_items:
                patch_execution_backend(bb)
        if self.fused and not self._fused_applied:
            # after _lazy_init: the MOLE merge replaced the backbone; before its first (compiled) call
            from dynamis_model.nnp.uma_fused.dynamis_fused import enable_fused

            enable_fused(self.predictor.model.module.backbone, fp16_parts=self.fp16_parts,
                         n_headroom=_node_headroom(self.exchanger))
            if not self.predictor.inference_settings.compile:
                # no torch.compile: the lean forward (explicit per-layer autograd Functions, Triton node kernels)
                from dynamis_model.nnp.uma_fused.lean_backbone import enable_lean
                enable_lean(self.predictor.model.module.backbone)
            self._fused_applied = True

        # Handle single-atom systems (natoms==1 and pbc all False)
        # Skip this check if the model natively supports single atoms
        if not self.predictor.model.module.supports_single_atoms:
            single_atom_result = single_atom_prediction_from_lookup(
                data=data,
                atom_refs=self.predictor.atom_refs,
                tasks=self.predictor.tasks,
                device=self.device,
            )
            if single_atom_result is not None:
                return single_atom_result

        # Regular model prediction path
        # this needs to be .clone() to avoid issues with graph parallel modifying this data with MOLE
        data_device = data.to(self.device).clone()

        dtype = self.predictor.inference_settings.base_precision_dtype
        if not self.predictor._warned_upcast:
            self.predictor._warned_upcast = warn_if_upcasting(
                data_device.pos.dtype, dtype
            )
        for key, val in data_device:
            if torch.is_tensor(val) and val.is_floating_point():
                data_device[key] = val.to(dtype)

        # Model handles any per-prediction checks (e.g., MOLE consistency)
        self.predictor.model.module.on_predict_check(data_device)

        return self._run_inference(data_device, undo_element_references)

    def _run_inference(self, data: AtomicData, undo_refs: bool) -> dict:
        """
        Execute model inference.
        """
        inference_context = (
            torch.no_grad()
            if self.predictor.model.module.backbone.regress_config.direct_forces
            else nullcontext()
        )
        if not self.predictor.inference_settings.tf32:
            tf32_context = nullcontext()
        elif "tf32" in _inspect.signature(tf32_context_manager).parameters:
            tf32_context = tf32_context_manager(True)  # fairchem >= 2.2x
        else:
            tf32_context = tf32_context_manager()

        # compile-cache entries keyed by the node count (see compile_cache.set_size_tag)
        set_size_tag(data.pos.shape[0])
        with inference_context, tf32_context:
            output = self.predictor.model(data)
            return self._process_outputs(data, output, undo_refs)

    def _process_outputs(self, data: AtomicData, output: dict, undo_refs: bool) -> dict:
        """
        Denormalize and post-process model outputs.
        """
        pred_output = {}
        for task_name, task in self.predictor.model.module.tasks.items():
            if task_name not in output:
                continue

            if self.global_rank == 0:
                pred_output[task_name] = task.normalizer.denorm(
                    output[task_name][task.property]
                )
            else:
                pred_output[task_name] = (
                    task.normalizer.rmsd * output[task_name][task.property]
                )
            if self.predictor.assert_on_nans:
                assert torch.isfinite(
                    pred_output[task_name]
                ).all(), f"NaNs/Infs found in prediction for task {task_name}.{task.property}"
            if undo_refs and task.element_references is not None:
                er = task.element_references
                if ("fixed_sums" in self._det_items and len(data.natoms) == 1
                        and isinstance(getattr(er, "element_references", None), torch.Tensor)):
                    # single system: plain fixed-order sum (fairchem's scatter_reduce into one row = fp64 atomics,
                    # ~5e-10 eV run-to-run energy noise). Same refs (all rows incl. ghosts).
                    with torch.autocast(er.element_references.device.type, enabled=False):
                        refs = er.element_references[data["atomic_numbers_full"]].sum().view(1)
                    pred_output[task_name] = pred_output[task_name] + refs
                else:
                    pred_output[task_name] = er.undo_refs(data, pred_output[task_name])
                ghost_z = data["atomic_numbers_full"][data["num_local"] :]
                ghost_refs_energy = task.element_references.element_references[
                    ghost_z
                ].sum()
                pred_output[task_name] = pred_output[task_name] - ghost_refs_energy
        return pred_output

    def __call__(
        self,
        distributed_state: DynamisState,
        charge: torch.Tensor | None = None,
        spin: torch.Tensor | None = None,
        device: Literal["cuda", "cpu"] | None = None,
    ):
        if self.main_model.training:  # module.train(False) walks ~1300 modules: ~2 ms host time per call
            self.main_model.eval()
        device = device or self.device
        self.main_model.backbone._distributed_state = distributed_state

        local_mol_info = distributed_state.local_molecular_info
        global_mol_info = distributed_state.global_molecular_info
        sim_config = distributed_state.sim_config
        if self.global_rank is None:
            self.global_rank = distributed_state.dist_env.global_rank

        # one rank: the exchanger is an identity (Exchanger.feature_push_forward returns its input) -> skip the 2
        # autograd pushes and the dummy-backward force pull (~0.6-1 ms host per call)
        w1 = self.fused_graph and distributed_state.dist_env.world_size == 1
        if w1:
            positions = local_mol_info.atom_positions
            atom_types = local_mol_info.atom_types.reshape(-1).long()
        else:
            positions = self.exchanger.push(
                local_mol_info.atom_positions, distributed_state
            )

            tc = self._types_cache
            if "type_cache" in _UMA_OPT and tc is not None and tc[0] == self._halo_epoch:
                atom_types = tc[1]   # same decision on every rank (halo epoch is collective): pushes stay paired
            else:
                atom_types = self.exchanger.push(
                    local_mol_info.atom_types, distributed_state
                ).long()
                self._types_cache = (self._halo_epoch, atom_types)

        num_global = global_mol_info.num_atoms
        num_atoms = positions.shape[0]
        num_local = local_mol_info.num_atoms
        pbc = sim_config.pbc.unsqueeze(0)
        cell = sim_config.cell.unsqueeze(0)
        # capacity-padded ghost block (PaddedGPUDirectExchanger): neighbour list on the REAL rows only, remapped to the
        # padded layout; pad ghost rows get Z = 0 (element reference -1.4e-16 eV: the ghost-ref subtraction is
        # unchanged to fp precision) and are no edge endpoint -> inert, zero gradient
        pex = self.position_exchanger
        real_rows = getattr(pex, "real_rows", None) if getattr(pex, "padded", False) else None
        if real_rows is not None and real_rows.numel() == num_atoms:
            real_rows = None      # no pad rows right now
        if real_rows is not None:
            atom_types = atom_types.index_fill(0, pex.pad_rows, 0)
        use_skin = self.fused_graph and self.skin > 0
        fast_out = None
        if use_skin:
            # Verlet skin list: the candidate list (cutoff + skin) is rebuilt only when an atom (owned or ghost) moved
            # > skin / 2 or the halo changed; per call a device-only compaction into a fixed-capacity padded list (one
            # 3-scalar host read per call instead of radius graph + ghost-target filter + pad_edges + topology pack).
            # Several ranks: candidates on the real rows (owned + real ghosts, a prefix of the padded layout), owned
            # targets only.
            if self._skin_nl is None:
                from dynamis_model.nnp.uma_fused.dynamis_fused import SkinNeighborList

                self._skin_nl = SkinNeighborList(sim_config.cutoff, self.skin, self.graph_edge_pad)
            n_rows = num_atoms if real_rows is None else int(real_rows.numel())
            # collective state only (every rank takes the fast-path attempt at the same calls, see fast_call)
            tok = (self._halo_epoch, self._buffers_epoch, num_atoms, num_local)
            if self._graphed is not None and self._skin_tok == tok:
                # prep graph + 1 sync (+ 1 agreement collective on several ranks) + replay
                fast_out = self._skin_nl.fast_call(positions, cell, self._graphed, pbc, atom_types, token=tok)
            if fast_out is None:
                edge_index, cell_offsets, skin_cap, _ = self._skin_nl(
                    positions, cell, pbc, atom_types, n_rows=n_rows, n_tgt=num_local, token=tok)
                self._skin_tok = tok   # fast path allowed from the next call on (same halo / atom counts)
        if fast_out is not None:
            energy = fast_out["energy"] * _EV_PER_A_TO_AMU_A_PER_FS2
            forces = fast_out["forces"] * _EV_PER_A_TO_AMU_A_PER_FS2
        else:
            if not use_skin:
                with torch.no_grad():
                    pos_g = positions if real_rows is None else positions.index_select(0, real_rows)
                    edge_index, cell_offsets, _ = radius_graph_pbc_cuda(
                        data=type(
                            "Data",
                            (object,),
                            {
                                "pos": pos_g,
                                "cell": cell,  # [1, 3, 3]
                                "natoms": [pos_g.shape[0]],
                                "pbc": pbc,
                            },
                        )(),
                        radius=sim_config.cutoff,
                        max_num_neighbors_threshold=self.max_num_neighbors,
                        enforce_max_neighbors_strictly=self.enforce_max_strictly,
                    )
                    if real_rows is not None:
                        edge_index = real_rows[edge_index]   # local rows map to themselves -> target grouping kept
            # the lean path (fused, no torch.compile) reads edges of owned targets only, with or without a graph
            lean = self.fused and not self.predictor.inference_settings.compile
            prefiltered = (self.fused_graph or lean) and num_local < num_atoms
            if prefiltered and not use_skin:
                # drop ghost-target edges here (eager, outside any CUDA graph) instead of the backbone's boolean mask
                # (nonzero = host sync, not capturable); the backbone then skips its filter ("edges_local_only")
                keep = edge_index[1] < num_local
                edge_index, cell_offsets = edge_index[:, keep], cell_offsets[keep]
            if self.fused:
                # new neighbour list every call: one GPU re-pack of the fused blocks' topology per predict
                from dynamis_model.nnp.uma_fused.dynamis_fused import new_topology

                new_topology()

            datasets = self.dataset
            num_systems = 1   # one system (no host sync for batch.max() per call)
            if charge is None:
                charge = torch.zeros(num_systems, dtype=torch.long, device=device)
            if spin is None:
                spin = torch.ones(num_systems, dtype=torch.long, device=device)

            # fused_graph: AtomicData.validate() = 3 host syncs + ~0.3 ms of asserts per call; the tensors built here
            # are consistent by construction (the graph re-checks shapes / keys at capture) -> the subclass without it
            data_cls = _PrevalidatedAtomicData if self.fused_graph else AtomicData
            data = data_cls(
                positions,
                atom_types,
                cell,
                pbc,
                torch.tensor([num_atoms], dtype=torch.long, device=device),
                edge_index,
                cell_offsets,   # fairchem convention: vec = pos[e0] - pos[e1] + off @ cell (radius_graph_pbc_cuda uses the same)
                torch.tensor([edge_index.shape[1]], dtype=torch.long, device=device),
                charge,
                spin,
                torch.zeros(num_atoms, dtype=torch.long, device=device),  # fixed
                torch.zeros(num_atoms, dtype=torch.long, device=device),  # tags
                # batch=batch_full,
                dataset=datasets,
            )
            data["num_local"] = num_local
            if prefiltered:
                data["edges_local_only"] = 1
            data["num_global"] = torch.tensor([num_global], device=device)
            data.to(device)

            if not getattr(self, "_moved_to_device", False):
                # once: walking every module's _apply per call cost ~4 ms of host time at 2k atoms
                self.predictor.move_to_device()
                self._moved_to_device = True
            if self.fused_graph:
                if self._graphed is None:
                    from dynamis_model.nnp.uma_fused.dynamis_fused import graphed_uma_call

                    # several ranks: graph segments between the halo pushes, the pushes eager (their host-side state,
                    # e.g. GPUDirectExchanger's generation counter, stays live; a whole-call capture would freeze it).
                    # Drivers must call release_graphs() before destroy_process_group() (captured NCCL collectives).
                    # A replay-safe exchanger (device-side push state, GPUDirectExchanger default) is captured
                    # inside one whole-call graph instead (DYNAMIS_UMA_PIECEWISE=1 forces the segments).
                    multi_rank = distributed_state.dist_env.world_size > 1
                    piecewise = multi_rank and (_os.environ.get("DYNAMIS_UMA_PIECEWISE") == "1"
                                                or not getattr(self.exchanger, "replay_safe", False))
                    if piecewise and not self.predictor.inference_settings.compile:
                        raise RuntimeError("the lean (compile=False) fused path pushes inside its layer Functions: "
                                           "it needs a replay-safe exchanger (one whole-call graph), not piecewise")
                    self._graphed = graphed_uma_call(self, pad=self.graph_edge_pad, piecewise=piecewise)
                self._graphed.prepadded = skin_cap if use_skin else None
                out = self._graphed(data)   # graph-owned outputs: the products below are fresh tensors
                energy = out["energy"] * _EV_PER_A_TO_AMU_A_PER_FS2
                forces = out["forces"] * _EV_PER_A_TO_AMU_A_PER_FS2
            else:
                pred = self.predict(data)
                energy = pred[f"{datasets}_energy"] * _EV_PER_A_TO_AMU_A_PER_FS2
                forces = pred[f"{datasets}_forces"] * _EV_PER_A_TO_AMU_A_PER_FS2

        if w1:
            return energy.detach(), forces.detach()
        if "direct_force_pull" in _UMA_OPT:
            # = the backward of a push of the owned rows: ghost-row forces summed into their owners (one
            # gather + push + index_add, no autograd graph / dummy tensor / engine thread)
            local_forces = self.exchanger.feature_push_backward(
                forces.detach().float().contiguous(), torch.Size([num_local, 3]),
                distributed_state.local_partition_info)
            return energy.detach(), local_forces.detach()
        dummy_local = torch.zeros((num_local, 3), device=device, requires_grad=True)
        dummy_full = self.exchanger.push(dummy_local, distributed_state)
        dummy_full.backward(forces)
        local_forces = dummy_local.grad
        return energy.detach(), local_forces.detach()
