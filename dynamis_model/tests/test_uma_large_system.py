""">= 32k-atom UMA (stock path) on one GPU: int64 row offsets in fairchem's Triton kernels.

test_fairchem_triton_int64_patch: needs fairchem-core with the umas_fast_gpu Triton kernels (no GPU work).
test_fused_32k_single_gpu: the stock test below with the fused path + whole-call CUDA graph (int64 row offsets in the CuTe K0r / K1
kernels, shared CUDA-graph pool; ~3 min, ~100 GB, sm_100).
test_stock_32k_single_gpu: opt-in (DYNAMIS_TEST_LARGE=1; large GPU memory) and
$DYNAMIS_DATA_DIR/ch4_32k_splited.xyz (E ~ 1.1M edges > the 932k int32 limit); crashed with an illegal address before.
"""
import os
import re
import socket

import pytest
import torch

DATA = os.environ.get(
    "DYNAMIS_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "../../experiments/exp_datasets/baselines"),
)
XYZ32 = os.path.join(DATA, "ch4_32k_splited.xyz")


def test_fairchem_triton_int64_patch():
    K = pytest.importorskip("fairchem.core.models.uma.triton.kernels")
    import fairchem.core.models.uma.triton.custom_ops as CO
    import fairchem.core.models.uma.triton.fused_wigner as FW

    from dynamis_model.nnp import fairchem_int64 as FP

    FP.patch_fairchem_triton_int64()
    assert FP.patch_fairchem_triton_int64() == 0          # idempotent
    if not re.search(r"=\s*tl\.program_id\(0\)\s*$", open(K.__file__).read(), re.M):
        pytest.skip("this fairchem version has no int32 program_id row offsets")
    rebound = [getattr(m, n) for m in (CO, FW) for n, obj in list(vars(m).items())
               if hasattr(K, n) and obj is not getattr(K, n)]
    assert rebound, "no fairchem Triton kernel was rebound to the int64 copy"
    assert any("tl.program_id(0).to(tl.int64)" in getattr(k, "src", "") for k in rebound)


def _port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.mark.skipif(
    os.environ.get("DYNAMIS_TEST_LARGE", "0") != "1"
    or not torch.cuda.is_available()
    or not os.path.exists(XYZ32),
    reason="opt-in (DYNAMIS_TEST_LARGE=1); needs a GPU and ch4_32k_splited.xyz",
)
def test_stock_32k_single_gpu():
    from ase.io import read
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_state import TorchDistEnv
    from fairchem.core.units.mlip_unit import InferenceSettings

    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{_port()}")
    try:
        settings = InferenceSettings(tf32=True, merge_mole=True, compile=True, activation_checkpointing=False,
                                     external_graph_gen=True)
        model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings,
                         deterministic=True)
        L = float(read(XYZ32).cell.array[0, 0])
        cfg = SimulatorConfig(timestep_fs=0.5, total_steps=0, initial_temperature_K=298.0, side_length_angstrom=L,
                              cutoff_angstrom=6.0, rebalance_interval=0, traj_interval=0, log_interval=0,
                              output_dir=os.environ.get("TMPDIR", "/tmp") + "/uma_large_test",
                              enable_drift_watchdog=False)
        sim = Simulator(model, Verlet(dt=0.5), tde.dist_env, cfg, tde.device)
        sim.setup(XYZ32)
        st = sim.state._state
        e1, f1 = model(st)
        e2, f2 = model(st)                      # deterministic=True: bitwise run-to-run
        torch.cuda.synchronize()
        assert torch.isfinite(f1).all() and torch.isfinite(e1).all()
        assert f1.shape[0] == st.local_molecular_info.num_atoms
        assert torch.equal(f1, f2) and torch.equal(e1, e2)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


@pytest.mark.skipif(
    os.environ.get("DYNAMIS_TEST_LARGE", "0") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10
    or not os.path.exists(XYZ32),
    reason="opt-in (DYNAMIS_TEST_LARGE=1); needs an sm_100 GPU and ch4_32k_splited.xyz",
)
def test_fused_32k_single_gpu():
    from ase.io import read
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_state import TorchDistEnv
    from fairchem.core.units.mlip_unit import InferenceSettings

    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{_port()}")
    try:
        settings = InferenceSettings(tf32=True, merge_mole=True, compile=True, activation_checkpointing=False,
                                     external_graph_gen=True)
        model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings,
                         fused=True, fused_graph=True)
        L = float(read(XYZ32).cell.array[0, 0])
        cfg = SimulatorConfig(timestep_fs=0.5, total_steps=0, initial_temperature_K=298.0, side_length_angstrom=L,
                              cutoff_angstrom=6.0, rebalance_interval=0, traj_interval=0, log_interval=0,
                              output_dir=os.environ.get("TMPDIR", "/tmp") + "/uma_large_test",
                              enable_drift_watchdog=False)
        sim = Simulator(model, Verlet(dt=0.5), tde.dist_env, cfg, tde.device)
        sim.setup(XYZ32)
        st = sim.state._state
        e1, f1 = model(st)
        e2, f2 = model(st)                      # graph replay
        torch.cuda.synchronize()
        assert torch.isfinite(f1).all() and torch.isfinite(e1).all()
        assert f1.shape[0] == st.local_molecular_info.num_atoms
        assert torch.equal(f1, f2) and torch.equal(e1, e2)
        model.release_graphs()
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
