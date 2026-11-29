"""UMAModel(deterministic=...) on CH4 2k (eager TF32, world size 1, umas_fast_gpu backend).

* default (deterministic=False): only the free determinism items (det_ops.DEFAULT_DET_ITEMS) are on; fairchem's
  backend object and GateActivations are left as they are. Forces from call to call agree within the TF32 noise
  (measured spread, see docs/uma_stock_changes.md).
* deterministic=True: every item on; two calls are bitwise equal, and the forces agree with the default path within
  the same noise.
Skipped without CUDA or without the CH4 2k structure ($DYNAMIS_DATA_DIR).
    pytest dynamis_model/tests/test_uma_deterministic.py -s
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
# relative force difference (||dF|| / ||F||) allowed between two calls of the default model / between the default and
# the deterministic model: 10x the measured spread of the default (TF32 noise, ~5e-4 at 2k and 16k compiled; see
# docs/uma_stock_changes.md); the TF32-vs-FP32 difference is ~1.5e-3
F_REL_TOL = 5e-3


def _port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _sim(deterministic, tde, L):
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from fairchem.core.units.mlip_unit import InferenceSettings

    settings = InferenceSettings(tf32=True, merge_mole=True, compile=False, activation_checkpointing=False,
                                 external_graph_gen=True)
    model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings,
                     deterministic=deterministic)
    cfg = SimulatorConfig(timestep_fs=0.5, total_steps=0, initial_temperature_K=298.0, side_length_angstrom=L,
                          cutoff_angstrom=6.0, rebalance_interval=0, traj_interval=0, log_interval=0,
                          output_dir=os.environ.get("TMPDIR", "/tmp") + "/uma_det_test", enable_drift_watchdog=False)
    sim = Simulator(model, Verlet(dt=0.5), tde.dist_env, cfg, tde.device)
    sim.setup(XYZ)
    st = sim.state._state
    order = torch.argsort(sim.state.local_partition_info.partition_indices[: st.local_molecular_info.num_atoms].long())
    return model, st, order


def _forces(model, st, order):
    e, f = model(st)
    return e.double().sum().item(), f[: st.local_molecular_info.num_atoms][order].double()


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not os.path.exists(XYZ), reason="needs the CH4 2k structure ($DYNAMIS_DATA_DIR)")
def test_uma_deterministic_flag():
    from ase.io import read
    from dynamis_model.nnp import det_ops
    from dynamis_model.nnp.uma import DistributedESCNMDBackbone
    from dynamis_state import TorchDistEnv
    from fairchem.core.models.uma.nn.execution_backends import UMASFastGPUBackend

    L = float(read(XYZ).cell.array[0, 0])
    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{_port()}")
    try:
        def backbone(m):
            bb = m.predictor.model.module.backbone
            return getattr(bb, "_orig_mod", bb)

        # ---- default: free items only, fairchem's backend / gates untouched
        m0, st0, o0 = _sim(False, tde, L)
        assert not m0.deterministic and m0._det_items == det_ops.DEFAULT_DET_ITEMS
        e0a, f0a = _forces(m0, st0, o0)
        e0b, f0b = _forces(m0, st0, o0)
        bb0 = backbone(m0)
        assert isinstance(bb0, DistributedESCNMDBackbone)
        assert bb0._det_gamma0 and bb0._det_fixed_sums and not bb0._det_pos_diff
        assert all(type(m.backend) is UMASFastGPUBackend for m in bb0.modules() if "backend" in m.__dict__)
        assert not any(getattr(m, "_det_runs", None) for m in bb0.modules())
        print(f"\n[default] call-to-call dE {e0b - e0a:+.3e}, F rel {_rel(f0b, f0a):.2e}, "
              f"max |dF| {(f0b - f0a).abs().max().item():.2e}")
        assert _rel(f0b, f0a) < F_REL_TOL

        # ---- deterministic: every item, bitwise call to call, within the noise of the default path
        m1, st1, o1 = _sim(True, tde, L)
        assert m1.deterministic and m1._det_items == det_ops.ALL_DET_ITEMS
        e1a, f1a = _forces(m1, st1, o1)
        e1b, f1b = _forces(m1, st1, o1)
        bb1 = backbone(m1)
        assert bb1._det_gamma0 and bb1._det_fixed_sums and bb1._det_pos_diff
        assert all(type(m.backend) is not UMASFastGPUBackend for m in bb1.modules() if "backend" in m.__dict__)
        assert all(m._det_runs for m in bb1.modules() if type(m).__name__ == "GateActivation")
        assert e1a == e1b and torch.equal(f1a, f1b)
        print(f"[deterministic vs default] dE {e1a - e0a:+.3e}, F rel {_rel(f1a, f0a):.2e}")
        assert _rel(f1a, f0a) < F_REL_TOL
        assert abs(e1a - e0a) < 1e-6 * abs(e0a)
        # the default model was not changed by building the deterministic one (patches are per instance)
        assert all(type(m.backend) is UMASFastGPUBackend for m in bb0.modules() if "backend" in m.__dict__)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
