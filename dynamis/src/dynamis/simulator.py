from dynamis_state import (
    SimpleSpatialPartitioner,
    KDTreePartitioner,
    SFCPartitioner,
    SFCCurveType,
    DistEnvironment,
    MolecularInfo,
    SimulationConfig,
    sample_maxwell_boltzmann,
    TrajectoryReader,
    TrajectoryWriter,
    TorchDistEnv,
    Timer,
    TimingRegistry,
    TimerClass,
    Where,
    Level,
)
from dynamis_state.io import is_pathlike
from dynamis_model import DynamisModel
from dynamis_model.comm import drift_flags
from dynamis.simulatorState import SimState, DRIFT_TRIP, DRIFT_BREACH
from dynamis_integrator import (
    Euler,
    Verlet,
    Langevin,
    DynamisIntegrator,
    AVALIABLE_INTEGRATORS,
)
from dynamis.speed_balance import SpeedBalanceConfig, SpeedBalancer
from typing import List, Union, Literal, Optional
from dataclasses import dataclass
import logging
import os
import torch
import torch.distributed as dist
import uuid
import warnings

POSSIBLE_INTEGRATOR_TYPES = Union[Euler, Verlet, Langevin]

POSSIBLE_PARTITIONERS_TYPES = Union[
    SimpleSpatialPartitioner, KDTreePartitioner, SFCPartitioner
]

VALID_PARTITION_ALGORITHMS = ["simple", "kdtree", "sfc_morton", "sfc_hilbert"]


# Typing check if integrator is one of the available integrators
def check_integrator(integrator):
    if type(integrator) not in [Euler, Verlet, Langevin]:
        raise ValueError(
            f"Integrator {integrator} is not available. Choose from {AVALIABLE_INTEGRATORS}."
        )


@dataclass(kw_only=True)
class SimulatorConfig:
    # Physical parameters
    timestep_fs: float = 0.5  # Integration timestep in femtoseconds
    total_steps: int = 1000  # Total number of MD steps to run
    initial_temperature_K: float  # Kelvin; velocities are sampled at it if all zero
    velocity_seed: int = 0  # Seed for that sampling, shared by all ranks

    # Spatial decomposition
    side_length_angstrom: float = (
        10.0  # Initial side length of spatial partitioning cells (Å)
    )
    cutoff_angstrom: float = 6.0  # NNP neighbour cutoff radius (Å)
    ghost_buffer_angstrom: float = 0.5  # Extra radius for ghost atom selection (Å)
    # Valid values: "sfc_morton" | "sfc_hilbert" | "kdtree" | "simple"
    partition_algorithm: Literal["sfc_morton", "sfc_hilbert", "kdtree", "simple"] = (
        "sfc_morton"
    )

    edge_weighted_partition: bool = True

    # Repartitioning
    rebalance_interval: int = 100  # Repartition every N steps (0 = never)
    enable_drift_watchdog: bool = (
        True  # Also repartition when any atom has drifted too far
    )
    drift_threshold_angstrom: Optional[float] = (
        None  # None -> ghost_buffer_angstrom / 2
    )
    # Speed-aware dynamic load balancing at every repartition (dynamis/speed_balance.py): None = off.
    # Needs an SFC partitioner and a model whose exchanger counts waits on the GPU (device-sync pushes).
    speed_balance: Optional[SpeedBalanceConfig] = None

    # Output
    output_dir: str = "./results"
    traj_file: str = (
        "trajectory.traj"  # Single shared output file (relative to output_dir)
    )
    traj_interval: int = (
        100  # Enqueue a trajectory snapshot every N steps (0 = disabled)
    )
    log_interval: int = 10  # Log energy/timing every N steps
    writer_buffer_size: int = 10  # Max snapshots held in memory before submit() blocks

    # Distributed backend
    backend: str = "nccl"  # PyTorch distributed backend ("nccl" | "gloo")
    """
    Args:
        timestep_fs (float): Integration timestep in femtoseconds.
        total_steps (int): Total number of MD steps to run.
        initial_temperature_K (float): Required. Temperature in Kelvin to sample
            Maxwell-Boltzmann velocities at when the input's velocities are all
            zero (or missing). Non-zero input velocities are kept.
            0.0 keeps a zero-velocity start.
        velocity_seed (int): Seed for that sampling. Every rank samples the whole
            system from it, so all ranks agree regardless of world size.
        cutoff_angstrom (float): NNP neighbour cutoff radius in Ångstroms.
        ghost_buffer_angstrom (float): Extra radius for ghost atom selection in Ångstroms.
        partition_algorithm (str): Algorithm for spatial partitioning ("sfc_morton", "sfc_hilbert", "kdtree", "simple").
            "simple": index-order split, cheapest, good only for pre-sorted structures.
            "sfc_morton" / "sfc_hilbert": space-filling curve (recommended).
            "kdtree": recursive KD-tree bisection, best for anisotropic geometries.
        edge_weighted_partition (bool): Whether to weight partitions by edge count instead of atom count.
            When True, partition by dst-edge count (balanced GNN compute). When False, partition by atom count.
        rebalance_interval (int): Number of steps between repartitioning (0 = never).
        enable_drift_watchdog (bool): Keep the halo maps valid between rebuilds. Ghost
            lists are built at cutoff + ghost_buffer; no edge can be missing while every
            atom has moved at most ghost_buffer / 2 since the build. Each step, on the
            positions the model is about to push, every rank checks its atoms and the
            result is OR-ed over ranks on the IPC push handshake (no extra collective;
            models without IPC pushes fall back to a 1-element all_reduce per step).
            The ghost lists are rebuilt before the next step if some atom could exceed
            the threshold during it (per-atom bound: displacement + dt * velocity
            terms): positions are all-gathered and the halo maps rebuilt, keeping the
            partition (rebalancing stays on rebalance_interval). A step whose graph was
            already built past the threshold is recorded in drift_breach_steps with a
            warning. Not used at W = 1, which has no ghosts.
        drift_threshold_angstrom (Optional[float]): Displacement guarantee in Ångstroms.
            None (default) = ghost_buffer_angstrom / 2, the largest value for which the
            guarantee implies a complete graph.
        output_dir (str): Directory to save output files.
        traj_file (str): Name of the trajectory file relative to output_dir.
            A single shared file is output by default (relative path "trajectory.traj").
        traj_interval (int): Number of steps between trajectory snapshots (0 = disabled).
        log_interval (int): Number of steps between logging energy/timing information.
        writer_buffer_size (int): Maximum number of snapshots held in memory before submit() blocks.
        backend (str): PyTorch distributed backend to use ("nccl" or "gloo").
    """


def _initialize_velocities(
    molecular_info: MolecularInfo, temperature_K: float, seed: int
) -> None:
    """Samples Maxwell-Boltzmann velocities in place unless the input carries
    non-zero ones, which win over the configured temperature."""
    if molecular_info.atom_velocities.any():
        return
    molecular_info.atom_velocities = sample_maxwell_boltzmann(
        molecular_info.atom_types, temperature_K, seed
    )


class Simulator:
    def __init__(
        self,
        model: DynamisModel,
        integrator: POSSIBLE_INTEGRATOR_TYPES,
        dist_environment: DistEnvironment,
        config: SimulatorConfig,
        device,
    ):
        self.model = model
        check_integrator(integrator)
        self.integrator: DynamisIntegrator = integrator
        self.config = config
        self.dist_environment = dist_environment
        self.device = device

        run_uuid = uuid.uuid4()
        # shared by the timing registry and the trajectory writer (built in setup())
        self.run_uuid = run_uuid
        # None until setup(); a simulator driven through initialize_simulator_state()
        # (e.g. the tests) writes no trajectory.
        self.writer: Optional[TrajectoryWriter] = None

        # Drift watchdog: flags live in the process-wide registry so the model's
        # exchangers carry them without the model knowing (see drift_flags.py).
        # W = 1 has no ghosts, so its graph is always complete: nothing to watch.
        self._drift_flags: Optional[drift_flags.DriftFlags] = (
            drift_flags.enable(device)
            if config.enable_drift_watchdog and dist_environment.world_size > 1
            else None
        )
        self._drift_mode: Optional[str] = None  # "local" | "piggyback" | "all_reduce"
        self._drift_threshold: float = (
            config.ghost_buffer_angstrom / 2
            if config.drift_threshold_angstrom is None
            else config.drift_threshold_angstrom
        )
        self._drift_dt: float = config.timestep_fs
        self._steps_done = 0
        self.speed_balancer: Optional[SpeedBalancer] = None
        if config.speed_balance is not None and dist_environment.world_size > 1:
            if not config.partition_algorithm.startswith("sfc"):
                raise ValueError("speed_balance needs an SFC partitioner (rank capacities), got "
                                 f"partition_algorithm={config.partition_algorithm!r}")
            if config.rebalance_interval <= config.speed_balance.skip_steps:
                raise ValueError("speed_balance measures the steps between two repartitions: rebalance_interval "
                                 f"({config.rebalance_interval}) must exceed skip_steps "
                                 f"({config.speed_balance.skip_steps})")
            from dynamis_model.comm import wait_timer

            wait_timer.enable(device)  # time NCCL collectives too; before any CUDA-graph capture
            self.speed_balancer = SpeedBalancer(config.speed_balance, dist_environment.world_size, device)
        self.drift_rebuild_steps: List[int] = (
            []
        )  # steps preceded by a halo-only rebuild
        self.drift_breach_steps: List[int] = (
            []
        )  # steps whose graph exceeded the guarantee
        device_id = torch.cuda.current_device() if torch.cuda.is_available() else -1
        TimingRegistry.instance().init(
            dist_environment.global_rank,
            dist_environment.local_rank,
            dist_environment.world_size,
            run_uuid.bytes,
            device_id,
            config.output_dir,
        )
        Timer.set_level(Level.Basic)
        self.timer = Timer()

    def _get_partitioner(self) -> POSSIBLE_PARTITIONERS_TYPES:
        partition_algorithm = self.config.partition_algorithm
        if partition_algorithm not in VALID_PARTITION_ALGORITHMS:
            raise ValueError(
                f"Partition algorithm {partition_algorithm} is not valid. Choose from {VALID_PARTITION_ALGORITHMS}."
            )
        if partition_algorithm == "simple":
            return SimpleSpatialPartitioner()
        elif partition_algorithm == "kdtree":
            return KDTreePartitioner()
        elif partition_algorithm == "sfc_morton":
            return SFCPartitioner(curve_type=SFCCurveType.Morton)
        elif partition_algorithm == "sfc_hilbert":
            return SFCPartitioner(curve_type=SFCCurveType.Hilbert)
        else:
            raise ValueError(
                f"Partition algorithm {partition_algorithm} is not recognized."
            )

    def _get_dist_environment(self) -> DistEnvironment:
        return self.dist_environment

    def _get_simulation_config(self) -> SimulationConfig:
        sim_config = SimulationConfig()

        sim_config.cutoff = self.config.cutoff_angstrom
        sim_config.ghost_cutoff_buffer = self.config.ghost_buffer_angstrom
        sim_config.cell = torch.eye(3) * self.config.side_length_angstrom
        sim_config.pbc = torch.tensor([True, True, True], dtype=torch.bool)
        sim_config.max_num_neighbors = int(getattr(self.model, "max_num_neighbors", 0))
        sim_config.enforce_max_strictly = bool(
            getattr(self.model, "enforce_max_strictly", False)
        )

        return sim_config

    def initialize_simulator_state(
        self, molecular_system: MolecularInfo, device: Optional[torch.device] = None
    ) -> None:
        if device is None:
            device = self.device
        self.state = SimState(
            molecular_system=molecular_system,
            partitioner=self._get_partitioner(),
            simulation_config=self._get_simulation_config(),
            distributed_environment=self._get_dist_environment(),
            device=device,
            edge_weighted_partition=self.config.edge_weighted_partition,
        )
        self._reset_drift_flags()  # SimState latched fresh reference positions
        # Once the state is initialized, we can initialize the model buffers based on the local partition info

        self.model.initialize_buffers(self.state.partition_info, device=device)

    def setup(self, system_input: Union[str, MolecularInfo]) -> None:
        # (0) Initialize distributed if not already done.
        # Single-GPU / single-process runs skip init_process_group entirely —
        # torchrun sets RANK; SLURM sets SLURM_PROCID. If neither is present we
        # are running standalone and treat this as a world_size=1 job.
        torch_dist_env = TorchDistEnv()
        dist_env = torch_dist_env.dist_env

        sim_config = self._get_simulation_config()

        # (1) initialize from system
        if is_pathlike(system_input):
            assert os.path.exists(system_input), f"{system_input} could not be found"
            molecular_info, cell, pbc = TrajectoryReader.read(system_input)
        else:
            # in-memory MolecularInfo: no file, so no cell/pbc to read —
            # default to no box/no periodicity.
            molecular_info = system_input
            cell, pbc = torch.zeros(3, 3), torch.zeros(3, dtype=torch.uint8)

        _initialize_velocities(
            molecular_info,
            self.config.initial_temperature_K,
            self.config.velocity_seed,
        )

        # TODO figure out what author should be
        self.writer: TrajectoryWriter = TrajectoryWriter(
            dist_env.global_rank,
            self.run_uuid.bytes,
            "Dynamis-v0.0.0-alpha",
            self.config.output_dir,
            self.config.traj_file,
            molecular_info,
            cell,
            pbc,
            self.config.timestep_fs,
            self.config.traj_interval,
        )

        global_mol_info = molecular_info

        # put tensors on device
        global_mol_info.atom_vertex_numbers = global_mol_info.atom_vertex_numbers.to(
            device=self.device
        )
        global_mol_info.atom_types = global_mol_info.atom_types.to(device=self.device)
        global_mol_info.atom_positions = global_mol_info.atom_positions.to(
            device=self.device
        )
        global_mol_info.atom_velocities = global_mol_info.atom_velocities.to(
            device=self.device
        )

        # (2) initialize simulator state from the global system and partition it.
        self.initialize_simulator_state(global_mol_info, device=self.device)

        # (3) Repartition if needed and update writer atom-count metadata.
        self.sync_and_repartition(device=self.device)

    def sync_and_repartition(self, device: Optional[torch.device] = None) -> None:
        self.state.sync_and_repartition()
        # TODO: ADD appropriate barriers/synchronization if needed here
        self.model.initialize_buffers(
            self.state.local_partition_info, device=device if device else self.device
        )
        if self.writer is not None:
            self.writer.update_atom_counts(
                self.state.local_partition_info.atom_counts.to(torch.uint32)
            )
        self.integrator.reset()
        self._reset_drift_flags()  # state.sync_and_repartition() re-latched the reference

    def rebuild_halo(self, device: Optional[torch.device] = None) -> None:
        """Refresh the ghost lists on the current positions, keeping the partition.
        Called when the drift watchdog trips; load balancing stays on the
        rebalance_interval schedule (sync_and_repartition). The local atoms, their
        order and velocities are unchanged, so the integrator's cached forces stay
        valid and are kept."""
        self.state.sync_positions_and_rebuild_halo()
        self.model.initialize_buffers(
            self.state.local_partition_info, device=device if device else self.device
        )
        self._reset_drift_flags()

    def _set_state(self, state: SimState):
        self.state = state

    def step(self, step_size: Optional[float] = None):
        if self._drift_flags is None:
            out = self.integrator.step(self.state._state, self.model, step_size)
        else:
            # Every integrator calls the model at exactly the positions the graph is
            # then built on (Verlet/Langevin after halfstep1, Euler before its update),
            # so the drift word is written there and rides on this step's own pushes.
            self._drift_dt = (
                step_size
                if step_size is not None
                else getattr(self.integrator, "dt", self.config.timestep_fs)
            )
            out = self.integrator.step(
                self.state._state, self._model_with_drift_flag, step_size
            )
        self._steps_done += 1
        return out

    def _model_with_drift_flag(self, dist_state, *args, **kwargs):
        self.update_drift_flag()
        return self.model(dist_state, *args, **kwargs)

    def should_write_traj(self, step: int) -> bool:
        if self.config.traj_interval == 0:
            return False
        if step % self.config.traj_interval == 0:
            return True
        return False

    def should_rebalance(self, step: int) -> bool:
        if self.config.rebalance_interval == 0:
            return False
        if step % self.config.rebalance_interval == 0:
            return True
        return False

    def _reset_drift_flags(self) -> None:
        if self._drift_flags is not None:
            self._drift_flags.clear()

    def update_drift_flag(self) -> None:
        """Write this rank's drift word from the current positions and velocities
        (device-only). step() calls it right before the model pushes; it is exposed for
        callers that drive the model themselves."""
        if self._drift_flags is not None:
            self.state.write_local_drift_flag(
                self._drift_flags.local, self._drift_threshold, self._drift_dt
            )
            self._drift_flags.arm()

    def _global_drift_word(self) -> int:
        """OR over all ranks of the drift words written during the last step."""
        flags = self._drift_flags
        if self._drift_mode is None:
            self._drift_mode = self._select_drift_mode()
        if self._drift_mode == "local":
            return int(flags.local.item())
        if self._drift_mode == "all_reduce":
            # NCCL has no bitwise OR: MAX over one element per bit
            w = flags.local
            bits = torch.cat([w & DRIFT_TRIP, (w & DRIFT_BREACH) >> 1])
            dist.all_reduce(bits, op=dist.ReduceOp.MAX)
            b = bits.tolist()
            return b[0] * DRIFT_TRIP + b[1] * DRIFT_BREACH
        return flags.read_global()

    def drift_watchdog_tripped(self) -> bool:
        """Call between steps, after at least one step. True on every rank, or on none,
        if the halo must be rebuilt before the next step: on the positions the last step
        pushed, some atom on some rank could pass the threshold during the next step.
        Also records the last step in drift_breach_steps if its graph was built with
        some atom already past the threshold (should never happen)."""
        if self._drift_flags is None:
            return False
        word = self._global_drift_word()
        if word & DRIFT_BREACH:
            step = self._steps_done - 1
            if not self.drift_breach_steps:
                warnings.warn(
                    f"drift watchdog: the graph of step {step} was built with an atom more "
                    f"than {self._drift_threshold:.3f} A from its halo-build position; edges "
                    "may be missing. Further breaches are recorded in drift_breach_steps.",
                    RuntimeWarning,
                )
            self.drift_breach_steps.append(step)
        return bool(word & DRIFT_TRIP)

    def _select_drift_mode(self) -> str:
        if self.dist_environment.world_size == 1:
            return "local"
        # Piggyback only if every rank's exchangers carried the flags on the steps so
        # far (a model without IPC pushes never wires them). Agreed on collectively,
        # once, so that no rank ends up in a different mode.
        wired = torch.tensor(
            [1 if self._drift_flags.n_wired > 0 else 0],
            dtype=torch.int32,
            device=self._drift_flags.local.device,
        )
        dist.all_reduce(wired, op=dist.ReduceOp.MIN)
        return "piggyback" if wired.item() else "all_reduce"

    def run(self) -> None:
        total_done = 0
        try:
            while total_done < self.config.total_steps:
                Timer.set_step(total_done)
                # Read the last step's drift word before repartitioning, which clears
                # it: a breach on that step must still be recorded.
                tripped = total_done > 0 and self.drift_watchdog_tripped()
                rebalance = self.should_rebalance(total_done)
                if rebalance:
                    if self.speed_balancer is not None:
                        self.update_rank_capacity(total_done)
                    self.timer.start("repartition", TimerClass.Other)
                    self.sync_and_repartition()
                    self.timer.stop()
                if self.speed_balancer is not None:
                    self.speed_balancer.begin_step(self._wait_exchanger(), self.config.rebalance_interval)
                # Where.Both: step() launches async CUDA work, so a host-only timer misses it.
                self.timer.start("iteration", TimerClass.Total, Where.Both)
                if tripped and not rebalance:  # a repartition already rebuilt the halo
                    self.drift_rebuild_steps.append(total_done)
                    self.rebuild_halo()
                energy = self.step(self.config.timestep_fs)
                self.timer.stop()
                if self.writer is not None and self.should_write_traj(total_done):
                    self.state.local_state.atom_vertex_numbers = (
                        self.state.local_partition_info.partition_indices
                    )
                    self.writer.submit(total_done, self.state.local_state)
                total_done += 1
            if self.writer is not None:
                self.writer.flush()
        finally:
            # Runs even on exception/interrupt so timing data isn't lost.
            TimingRegistry.instance().close()

    def _wait_exchanger(self):
        """the model's exchanger if it counts waits on the GPU (device-sync pushes), else None"""
        ex = getattr(self.model, "exchanger", None)
        return ex if hasattr(ex, "copy_wait_stats") and getattr(ex, "replay_safe", False) else None

    def update_rank_capacity(self, step: int) -> Optional[List[float]]:
        """Speed-aware load balancing, called before a repartition: gather every rank's load of the window that
        ends here and let the SpeedBalancer set the partitioner's rank capacities (every rank decides from the
        same values). Returns the new capacities, or None if unchanged."""
        sb, W = self.speed_balancer, self.dist_environment.world_size
        exchanger = self._wait_exchanger()
        if exchanger is None:  # the same on every rank (same model and settings)
            if self.dist_environment.global_rank == 0:
                logging.getLogger(__name__).warning(
                    "speed_balance is off: the model has no exchanger that counts waits on the GPU "
                    "(device-sync halo push)")
            self.speed_balancer = None
            return None
        active = sb.active  # the same on every rank
        mine = sb.end_window(exchanger)
        if not active:
            return None
        row = torch.tensor([0.0, 0.0, 0.0, 0.0] if mine is None else [1.0, *mine],
                           dtype=torch.float64, device=self.device)
        rows = [torch.empty_like(row) for _ in range(W)]
        dist.all_gather(rows, row)
        g = torch.stack(rows).cpu().tolist()  # [W, 4]: measured, load s, steps, mean step time s
        if min(r[0] for r in g) == 0.0:
            return None
        part = self.state.partitioner
        new = sb.decide([r[1] for r in g], g[0][2], g[0][3], list(part.rank_capacity()), step)
        if new is not None:
            part.set_rank_capacity(new)
        return new

    def close(self) -> None:
        """Release model resources that must not outlive the process group (call on every rank before
        dist.destroy_process_group()): e.g. UMAModel's CUDA graphs, which on several ranks hold captured NCCL
        collectives (destroy_process_group hangs while they are alive). The simulator stays usable; the next
        step re-captures."""
        release = getattr(self.model, "release_graphs", None)
        if release is not None:
            release()
