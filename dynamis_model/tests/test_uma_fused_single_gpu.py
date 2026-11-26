"""1-GPU check of UMAModel(fused=True): energy / forces vs the stock model and a short NVE run.

Needs uma-s-1p2, an sm_100 GPU (fused kernels) and the CH4 2k structure
($DYNAMIS_DATA_DIR/ch4_2k_splited.xyz, default experiments/exp_datasets/baselines); skipped otherwise.
    pytest dynamis_model/tests/test_uma_fused_single_gpu.py -s
"""
import os
import socket

import pytest
import torch

DATA = os.environ.get(
    "DYNAMIS_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "../../experiments/exp_datasets/baselines"),
)
XYZ = os.path.join(DATA, "ch4_2k_splited.xyz")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10
    or not os.path.exists(XYZ),
    reason="needs an sm_100 GPU and the CH4 2k structure",
)


def _port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _settings():
    from fairchem.core.units.mlip_unit import InferenceSettings

    return InferenceSettings(tf32=True, merge_mole=True, compile=True,
                             activation_checkpointing=False, external_graph_gen=True)


def test_uma_fused_matches_stock_and_conserves_energy():
    from ase.io import read
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U
    from dynamis_state import ATOMIC_MASSES, TorchDistEnv

    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1,
                       init_method=f"tcp://127.0.0.1:{_port()}")
    try:
        stock = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=_settings())
        fused = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=_settings(),
                         fused=True, fused_graph=True)
        L = float(read(XYZ).cell.array[0, 0])
        cfg = SimulatorConfig(timestep_fs=0.5, total_steps=0, initial_temperature_K=298.0, side_length_angstrom=L, cutoff_angstrom=6.0,
                              rebalance_interval=0, traj_interval=0, log_interval=0,
                              output_dir=os.environ.get("TMPDIR", "/tmp") + "/uma_fused_test",
                              enable_drift_watchdog=False)
        sim = Simulator(fused, Verlet(dt=0.5), tde.dist_env, cfg, tde.device)
        sim.setup(XYZ)
        st = sim.state._state
        mi = st.local_molecular_info
        m = ATOMIC_MASSES.to(mi.atom_positions.device)[mi.atom_types.reshape(-1).long()].double()
        g = torch.Generator(device="cpu").manual_seed(0)
        v = torch.randn(m.shape[0], 3, generator=g, dtype=torch.float64).to(m.device)
        v *= (8.617333e-5 * 298 * U / m[:, None]).sqrt()
        mi.atom_velocities.copy_((v - (m[:, None] * v).sum(0) / m.sum()).to(mi.atom_velocities.dtype))

        es, fs = stock(st)
        ef, ff = fused(st)
        es, fs, ef, ff = (t.double() / U for t in (es, fs, ef, ff))
        assert abs(ef - es).item() / abs(es).item() < 1e-6
        assert ((ff - fs).norm() / fs.norm()).item() < 3e-3   # measured 8e-4 (stock run-to-run 6e-4)

        def etot(epot):
            return epot.double().item() / U + (0.5 * (m[:, None] * mi.atom_velocities.double() ** 2).sum() / U).item()

        e = [etot(sim.step(0.5)[0]) for _ in range(30)]
        assert max(e) - min(e) < 1.0, e      # measured ~0.1 eV over 30 steps
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
