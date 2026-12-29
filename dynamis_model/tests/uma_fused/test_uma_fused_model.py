"""UMAModel(fused=True, fused_graph=True) (the default fused path: cap mode + whole-call CUDA graph; with the compiled
backbone and with the lean one, compile=False) vs the stock model on the CH4 2k structure: energy / forces within
tolerance on three configurations (the neighbour list changes
between them), bitwise-repeatable calls, and the first configuration reproduced bitwise after the list changed twice.

Needs uma-s-1p2 (HF cache), an sm_100 GPU and experiments/exp_datasets/baselines/ch4_2k_splited.xyz
($DYNAMIS_DATA_DIR overrides the directory); skipped otherwise.
"""
import os
import socket

import pytest
import torch

DATA = os.environ.get(
    "DYNAMIS_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "../../../experiments/exp_datasets/baselines"),
)
XYZ = os.path.join(DATA, "ch4_2k_splited.xyz")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0) or not os.path.exists(XYZ),
    reason="needs an sm_100 GPU and the CH4 2k structure",
)


def _port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.mark.parametrize("compile_fused", [True, False], ids=["compiled", "lean"])
def test_fused_vs_stock_topology_changes_and_repeatability(compile_fused):
    """compile_fused=False: the lean path (uma_fused/lean_backbone: explicit per-layer Functions, no torch.compile)"""
    import dataclasses

    from ase.io import read
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U
    from dynamis_state import TorchDistEnv
    from fairchem.core.units.mlip_unit import InferenceSettings

    settings = InferenceSettings(tf32=True, merge_mole=True, compile=True, activation_checkpointing=False,
                                 external_graph_gen=True)
    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{_port()}")
    try:
        stock = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings)
        fused = UMAModel("uma-s-1p2", dataset="omol", device="cuda",
                         inference_settings=dataclasses.replace(settings, compile=compile_fused),
                         fused=True, fused_graph=True)
        L = float(read(XYZ).cell.array[0, 0])
        cfg = SimulatorConfig(timestep_fs=0.5, total_steps=0, initial_temperature_K=298.0, side_length_angstrom=L, cutoff_angstrom=6.0,
                              rebalance_interval=0, traj_interval=0, log_interval=0,
                              output_dir=os.environ.get("TMPDIR", "/tmp") + "/uma_fused_model_test",
                              enable_drift_watchdog=False)
        sim = Simulator(fused, Verlet(dt=0.5), tde.dist_env, cfg, tde.device)
        sim.setup(XYZ)
        st = sim.state._state
        pos = st.local_molecular_info.atom_positions
        p0 = pos.clone()
        g = torch.Generator(device="cpu").manual_seed(0)

        def call(model):
            e, f = model(st)
            return e.detach().double().clone() / U, f.detach().double().clone() / U

        first = None
        for k in range(3):
            if k:   # displace every atom by up to 0.1 A: the neighbour list (edge count) changes
                pos.copy_(torch.remainder(p0 + (torch.rand(p0.shape, generator=g, dtype=torch.float64) - 0.5).to(pos) * 0.2, L))
            es, fs = call(stock)
            ef, ff = call(fused)
            ef2, ff2 = call(fused)
            assert torch.equal(ef, ef2) and torch.equal(ff, ff2), "fused call not bitwise repeatable"
            assert abs(ef - es).item() / abs(es).item() < 1e-6, (k, ef.item(), es.item())
            rel = ((ff - fs).norm() / fs.norm()).item()
            assert rel < 3e-3, (k, rel)     # measured ~8e-4 (stock run-to-run ~6e-4)
            if first is None:
                first = (ef, ff)
        pos.copy_(p0)
        ef, ff = call(fused)
        assert torch.equal(ef, first[0]) and torch.equal(ff, first[1]), "config 0 not reproduced after re-packs"
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
