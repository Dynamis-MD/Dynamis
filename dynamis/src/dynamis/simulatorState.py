from dynamis_state import (
    DynamisState,
    DistEnvironment,
    SimulationConfig,
    PartitionMessagePassingInfo,
    MolecularInfo,
    SFCPartitioner,
    SimpleSpatialPartitioner,
    KDTreePartitioner,
    Timer,
    TimerClass,
    Where,
)
from dynamis_state.dynamis_state_impl import (
    radius_graph_pbc_counts_ex,
    radius_graph_pbc_ex,
    write_drift_flag,
)
import torch
import torch.distributed as dist
from typing import Union, Literal, Optional

# Bits of the per-rank drift word (see SimState.write_local_drift_flag).
DRIFT_TRIP = 1  # rebuild the halo before the next step
DRIFT_BREACH = 2  # this step's graph was built past the displacement guarantee.
# Debug only: never expected with the bit-0 rule; kept as a cheap
# check for future debugging (e.g. a new integrator or a larger dt).

ABSTRACT_PARTITIONERS = Union[
    SFCPartitioner, SimpleSpatialPartitioner, KDTreePartitioner
]


def partial_edge_weights(
    positions: torch.Tensor, sim_config: SimulationConfig, rank: int, world_size: int
) -> torch.Tensor:
    """Per-atom edge counts at the model cutoff contributed by the targets in slice
    ``rank`` of ``world_size``; summed over all slices they equal the weights of the
    partitioners' auto-weighted overload: dst degree, plus src degree when the graph
    is truncated per target (a model then does work on both edge ends). With k = 0
    no edges are written at all."""
    pos = positions.to(torch.float32)
    n = pos.shape[0]
    device = pos.device
    cell = sim_config.cell.to(device=device, dtype=torch.float32)
    pbc = sim_config.pbc.to(device)
    cutoff = float(sim_config.cutoff)
    k = int(sim_config.max_num_neighbors)

    counts = torch.zeros(n, dtype=torch.long, device=device)
    targets = torch.arange(n * rank // world_size, n * (rank + 1) // world_size, device=device)
    if targets.numel() == 0:
        return counts
    if k > 0:
        edge_index = radius_graph_pbc_ex(
            pos, cell, pbc, cutoff, k, bool(sim_config.enforce_max_strictly), targets, None
        )[0]
        ones = torch.ones_like(edge_index[1])
        counts.scatter_add_(0, edge_index[1], ones)
        counts.scatter_add_(0, edge_index[0], ones)
    else:
        deg = radius_graph_pbc_counts_ex(pos, cell, pbc, cutoff, targets, 0, False)
        counts[targets] = deg.to(torch.long)
    return counts


class SimState:
    def __init__(
        self,
        molecular_system: MolecularInfo,
        partitioner: ABSTRACT_PARTITIONERS,
        simulation_config: SimulationConfig,
        distributed_environment: DistEnvironment,
        device: Optional[torch.device] = None,
        edge_weighted_partition: bool = True,
    ):

        self.device = device
        self.edge_weighted_partition = bool(edge_weighted_partition)

        # Initialize distributed environment and set device
        self.dist_env_obj = distributed_environment
        self.initialize_distributed_and_device()

        simulation_config.cell = simulation_config.cell.to(self.device)
        simulation_config.pbc = simulation_config.pbc.to(self.device)

        self.partitioner = partitioner

        partition_info = self._run_partition(
            partitioner, molecular_system, self.dist_env_obj, simulation_config
        )
        partitioner.build_halo_maps(
            partition_info, molecular_system, self.dist_env_obj, simulation_config
        )
        self.partition_info = partition_info

        self.global_molecular_info = molecular_system

        self._state = DynamisState()
        self._state.dist_env = self.dist_env_obj
        self._state.sim_config = simulation_config
        self._state.global_molecular_info = molecular_system
        self._state.local_partition_info = partition_info
        self._state.local_molecular_info = self.setup_mass_and_forces(
            partition_info=partition_info,
            molecular_system=molecular_system,
        )

        # Drift-watchdog reference: this rank's local positions at the last
        # repartition. The local atom set and its order stay fixed until the next
        # repartition (the integrator writes in place; nothing reorders), so drift is
        # an elementwise difference against this snapshot.
        self._gather_layout = None  # see _make_gather_layout
        self._ref_positions: Optional[torch.Tensor] = None
        self._prev_velocities: Optional[torch.Tensor] = None
        self.snapshot_reference_positions()

    def _run_partition(
        self,
        partitioner: ABSTRACT_PARTITIONERS,
        molecular_system: MolecularInfo,
        dist_env: DistEnvironment,
        sim_config: SimulationConfig,
    ) -> PartitionMessagePassingInfo:
        """Partition by per-atom edge count when enabled and supported, else by atom count.

        SimpleSpatialPartitioner and CPU-only runs always use atom counts.
        """
        inner = getattr(partitioner, "_inner", partitioner)
        use_edge_weights = (
            self.edge_weighted_partition
            and not isinstance(inner, SimpleSpatialPartitioner)
            and molecular_system.atom_positions.is_cuda
            and float(sim_config.cutoff) > 0.0
        )
        if not use_edge_weights:
            return partitioner.partition(molecular_system, dist_env)
        # A view of the system with weights: the shared MolecularInfo stays unweighted.
        weighted = MolecularInfo()
        weighted.num_atoms = molecular_system.num_atoms
        weighted.atom_vertex_numbers = molecular_system.atom_vertex_numbers
        weighted.atom_types = molecular_system.atom_types
        weighted.atom_positions = molecular_system.atom_positions
        weighted.atom_velocities = molecular_system.atom_velocities
        weighted.edge_counts = self._edge_weights(molecular_system, sim_config)
        return partitioner.partition(weighted, dist_env)

    def _edge_weights(
        self, molecular_system: MolecularInfo, sim_config: SimulationConfig
    ) -> torch.Tensor:
        # Each rank counts a 1/W slice of the targets and the counts are summed, so
        # no rank builds the global graph.
        reduce = self.world_size > 1 and dist.is_available() and dist.is_initialized()
        w, r = (self.world_size, self.global_rank) if reduce else (1, 0)
        t = Timer()
        t.start("edge_weights", TimerClass.Compute, Where.Device)
        counts = partial_edge_weights(molecular_system.atom_positions, sim_config, r, w)
        if reduce:
            dist.all_reduce(counts)
        t.stop()
        return counts

    def setup_mass_and_forces(self, partition_info, molecular_system):
        local_molecular_info = MolecularInfo()
        local_molecular_info.atom_positions = molecular_system.atom_positions[
            partition_info.partition_indices
        ]
        local_molecular_info.atom_velocities = molecular_system.atom_velocities[
            partition_info.partition_indices
        ]
        local_molecular_info.atom_types = molecular_system.atom_types[
            partition_info.partition_indices
        ]
        num_local_atoms = local_molecular_info.atom_positions.shape[0]
        local_molecular_info.num_atoms = num_local_atoms

        return local_molecular_info

    def initialize_distributed_and_device(self):
        local_rank = self.dist_env_obj.local_rank
        global_rank = self.dist_env_obj.global_rank
        world_size = self.dist_env_obj.world_size
        num_nodes = self.dist_env_obj.num_nodes
        gpus_per_node = self.dist_env_obj.gpus_per_node
        num_gpus = torch.cuda.device_count()

        device = (
            torch.device(f"cuda:{local_rank}" if num_gpus > 0 else "cpu")
            if self.device is None
            else self.device
        )

        self.device = device

        self.local_rank = local_rank
        self.global_rank = global_rank
        self.world_size = world_size
        self.num_nodes = num_nodes
        self.gpus_per_node = gpus_per_node
        self.is_distributed = world_size > 1

    @property
    def pos(self) -> torch.Tensor:
        return self._state.local_molecular_info.atom_positions

    @property
    def vel(self) -> torch.Tensor:
        return self._state.local_molecular_info.atom_velocities

    @property
    def sim_config(self) -> SimulationConfig:
        return self._state.sim_config

    @property
    def dist_env(self) -> DistEnvironment:
        return self._state.dist_env

    @property
    def local_state(self) -> MolecularInfo:
        return self._state.local_molecular_info

    @property
    def local_partition_info(self) -> PartitionMessagePassingInfo:
        return self._state.local_partition_info

    def sync_and_repartition(
        self,
        paritioner: Optional[ABSTRACT_PARTITIONERS] = None,
        comm_backend: Union[Literal["nccl"], Literal["gloo"]] = "nccl",
        carry: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Gather the current positions and velocities, repartition, rebuild the halo.

        ``carry`` ([num_local, C], optional) is a per-atom tensor in the current local
        order, e.g. the integrator's forces at the current positions; it is returned
        in the new local order, so it need not be recomputed."""
        dist_env = self.dist_env
        partition_info = self._state.local_partition_info
        local = self._state.local_molecular_info
        global_mol_info = self._state.global_molecular_info
        cols = [local.atom_positions.detach(), local.atom_velocities.detach()]
        if carry is not None:
            cols.append(carry.detach().to(cols[0].dtype))
        local_rows = torch.cat(cols, dim=1)  # [num_local, 6 (+ C)]

        if self.world_size == 1:
            full = local_rows.new_empty((global_mol_info.atom_positions.shape[0], local_rows.shape[1]))
            full[partition_info.partition_indices] = local_rows
        else:
            # Padded tensor all-gather (no pickling): ownership gives every row's place.
            if self._gather_layout is None:
                self._gather_layout = self._make_gather_layout(partition_info)
            counts, m, order, rows = self._gather_layout
            com_device = self.device if comm_backend == "nccl" else torch.device("cpu")
            buf = local_rows.new_zeros((m, local_rows.shape[1]), device=com_device)
            buf[: counts[self.global_rank]] = local_rows
            parts = [torch.empty_like(buf) for _ in range(self.world_size)]
            dist.all_gather(parts, buf)
            gathered = torch.cat(parts).to(self.device)
            full = local_rows.new_empty((order.shape[0], local_rows.shape[1]))
            full[order] = gathered[rows]
        global_mol_info.atom_positions = full[:, 0:3].contiguous()
        global_mol_info.atom_velocities = full[:, 3:6].contiguous()

        self.partitioner = paritioner if paritioner is not None else self.partitioner
        # Re-partition on the updated positions and rebuild halo maps.
        new_partition_info = self._run_partition(
            self.partitioner, global_mol_info, dist_env, self.sim_config
        )
        self.partitioner.build_halo_maps(
            new_partition_info, global_mol_info, dist_env, self.sim_config
        )

        self._state.local_partition_info = new_partition_info
        self._state.global_molecular_info = global_mol_info
        self._gather_layout = None
        self.partition_info = new_partition_info

        self._state.local_molecular_info = self.setup_mass_and_forces(
            partition_info=new_partition_info, molecular_system=global_mol_info
        )
        self.snapshot_reference_positions()
        if carry is None:
            return None
        return full[new_partition_info.partition_indices, 6:].to(carry.dtype)

    def sync_positions_and_rebuild_halo(self) -> None:
        """Halo-only rebuild: refresh the ghost lists without repartitioning.

        Ownership, the local atom set and its order, and velocities are unchanged. Only
        the positions are all-gathered (one tensor collective, no pickling), and
        build_halo_maps() is re-run on the existing partition (it depends only on
        partition_id and the global positions). Load balance is left to the scheduled
        sync_and_repartition(). Afterwards global_molecular_info holds current positions
        but the velocities of the last full sync (nothing reads them in between; the
        next full sync overwrites both)."""
        info = self._state.local_partition_info
        global_mol_info = self._state.global_molecular_info
        local_positions = self._state.local_molecular_info.atom_positions.detach()

        if self.world_size == 1:
            global_mol_info.atom_positions[info.partition_indices] = local_positions
        else:
            if self._gather_layout is None:
                self._gather_layout = self._make_gather_layout(info)
            counts, m, order, rows = self._gather_layout
            buf = local_positions.new_zeros((m, 3))
            buf[: counts[self.global_rank]] = local_positions
            gathered = local_positions.new_empty((self.world_size * m, 3))
            dist.all_gather_into_tensor(gathered, buf)
            full = local_positions.new_empty(
                (global_mol_info.atom_positions.shape[0], 3)
            )
            full[order] = gathered[rows]
            global_mol_info.atom_positions = full

        self.partitioner.build_halo_maps(
            info, global_mol_info, self.dist_env, self.sim_config
        )
        self.snapshot_reference_positions()

    def _make_gather_layout(self, info: PartitionMessagePassingInfo):
        """Where every rank's atoms land in the padded all-gather of the halo-only
        rebuild. Depends only on ownership, so it is computed once per partition."""
        owner = info.partition_id
        # Every rank's atoms in ascending global-ID order: one stable sort, one sync.
        order = torch.argsort(owner, stable=True)
        counts = torch.bincount(owner, minlength=self.world_size).tolist()
        starts = [0]
        for c in counts:
            starts.append(starts[-1] + c)
        # Local arrays follow partition_indices; build_halo_maps indexes local atoms
        # in ascending-ID order. Both must agree for the send lists to be right.
        r = self.global_rank
        assert torch.equal(
            order[starts[r] : starts[r + 1]], info.partition_indices
        ), "partition_indices is not in ascending global-ID order"
        m = max(counts)
        rows = torch.cat(
            [
                torch.arange(q * m, q * m + c, device=order.device)
                for q, c in enumerate(counts)
            ]
        )
        return counts, m, order, rows

    def snapshot_reference_positions(self) -> None:
        """Latch the current local positions as the drift reference (the positions the
        halo maps were just built from). Must be a clone: the integrator updates
        atom_positions in place. Also restarts the velocity history of the one-step
        bound in write_local_drift_flag."""
        info = self._state.local_molecular_info
        self._ref_positions = info.atom_positions.detach().clone()
        self._prev_velocities = info.atom_velocities.detach().clone()

    def write_local_drift_flag(
        self, flag: torch.Tensor, threshold: float, dt: float
    ) -> None:
        """Write this rank's 2-bit drift word into ``flag`` (int32 [1]); device-only.

        Called on the positions the model is about to push, i.e. the positions this
        step's graph is built on. With d_i = |x_i - x_i^ref| (L2, since the last halo
        build) and the next step's motion bounded per atom by
        dt * (|v_i| + |v_i - v_i^prev|) (velocity plus its change over the last call,
        standing in for the force update):

          bit 0 (DRIFT_TRIP):   max_i d_i + dt * (|v_i| + |v_i - v_i^prev|) >= threshold
                                -> the next step's graph could exceed it: rebuild first
          bit 1 (DRIFT_BREACH): max_i d_i > threshold
                                -> THIS step's graph is built past the guarantee

        With threshold = skin / 2, no edge can be missing while no rank sets bit 1.
        Positions are never wrapped (not by the integrator, the models or the exchanger),
        so the raw difference is the true displacement: no minimum-image fold."""
        info = self._state.local_molecular_info
        cur = info.atom_positions.detach()
        ref = self._ref_positions
        if ref is None or ref.shape != cur.shape:
            flag.fill_(DRIFT_TRIP)  # the local set changed under us: force a rebuild
            return
        if cur.shape[0] == 0:
            flag.zero_()
            return
        vel = info.atom_velocities.detach()
        prev = self._prev_velocities
        if all(
            t.is_cuda and t.dtype == torch.float32 and t.is_contiguous()
            for t in (cur, ref, vel, prev)
        ):
            write_drift_flag(cur, ref, vel, prev, flag, threshold, dt)
            return
        disp = (cur - ref).norm(dim=1)
        reach = disp + dt * (
            vel.norm(dim=1) + (vel - self._prev_velocities).norm(dim=1)
        )
        word = (reach.max() >= threshold).to(torch.int32) * DRIFT_TRIP
        word += (disp.max() > threshold).to(torch.int32) * DRIFT_BREACH
        flag.copy_(word)
        self._prev_velocities.copy_(vel)
