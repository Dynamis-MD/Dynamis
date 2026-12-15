"""UMAModel(fused=True, fused_graph=True) on dense systems: targets with more than 128 neighbours (issue #187).

Synthetic carbon structures (dense_carbon.py: 1728 atoms, up to 273 neighbours inside the 6 A cutoff) against the
stock model, at the tolerances of test_uma_fused_model.py:
  * A (all atoms <= 128 neighbours) -> A2 (26 atoms above 128, edge count +0.4 %): the whole-call graph is replayed
    on the re-packed list, no re-capture and no re-allocation; -> A again: reproduced bitwise;
  * B, C (most / all atoms above 128, up to 273): larger edge capacity (re-capture), same accuracy.

Needs uma-s-1p2 (HF cache) and an sm_100 GPU; skipped otherwise.
"""
import os
import socket

import numpy as np
import pytest
import torch

import dense_carbon

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0),
    reason="needs an sm_100 GPU",
)


def _port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def test_structures_have_the_degrees_the_tests_rely_on():
    deg = {k: dense_carbon.degrees(p) for k, p in dense_carbon.configs().items()}
    assert deg["A"].max() <= 110
    assert deg["A2"].max() > 140 and 0 < (deg["A2"] > 128).sum() < 100
    assert 0 < deg["A2"].sum() - deg["A"].sum() < 0.008 * deg["A"].sum()       # inside the 1 % graph edge padding
    assert deg["B"].max() > 200 and deg["B"].min() < 128
    assert deg["C"].min() > 128 and 250 < deg["C"].max() <= 300                # below UMA's max_neighbors = 300


def test_dense_fused_vs_stock_and_degree_growth_without_recapture(tmp_path):
    from dynamis import Simulator, SimulatorConfig
    from dynamis_integrator import Verlet
    from dynamis_model.nnp import UMAModel
    from dynamis_model.nnp.uma_fused import edge_block
    from dynamis_model.units import EV_PER_A_TO_AMU_A_PER_FS2 as U
    from dynamis_state import TorchDistEnv
    from fairchem.core.units.mlip_unit import InferenceSettings

    cfgs = dense_carbon.configs()
    deg = {k: dense_carbon.degrees(p) for k, p in cfgs.items()}
    xyz = str(tmp_path / "dense_carbon_A.xyz")
    dense_carbon.write_xyz(xyz, cfgs["A"])
    settings = InferenceSettings(tf32=True, merge_mole=True, compile=True, activation_checkpointing=False,
                                 external_graph_gen=True)
    tde = TorchDistEnv(is_distributed=True, rank=0, world_size=1, init_method=f"tcp://127.0.0.1:{_port()}")
    try:
        stock = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings)
        fused = UMAModel("uma-s-1p2", dataset="omol", device="cuda", inference_settings=settings,
                         fused=True, fused_graph=True)
        assert stock.max_num_neighbors >= 300
        cfg = SimulatorConfig(timestep_fs=0.5, total_steps=0, initial_temperature_K=298.0,
                              side_length_angstrom=dense_carbon.SIDE, cutoff_angstrom=dense_carbon.CUTOFF,
                              rebalance_interval=0, traj_interval=0, log_interval=0,
                              output_dir=str(tmp_path / "out"), enable_drift_watchdog=False)
        sim = Simulator(fused, Verlet(dt=0.5), tde.dist_env, cfg, tde.device)
        sim.setup(xyz)
        st = sim.state._state
        pos = st.local_molecular_info.atom_positions
        vid = sim.state.local_partition_info.partition_indices[: pos.shape[0]].long().cpu().numpy()
        dev = torch.device("cuda", torch.cuda.current_device())

        def call(model):
            e, f = model(st)
            return e.detach().double().clone() / U, f.detach().double().clone() / U

        def state():   # (graph captures, fused-op capacity generation, largest packed degree, targets above 128)
            cs = edge_block._CAP[dev]
            c = cs["topo"].d["counts"].tolist()
            return fused._graphed.ncapture, cs["gen"], c[4], c[6]

        res, log = {}, {}
        for step, name in enumerate(("A", "A2", "A", "B", "C")):
            pos.copy_(torch.as_tensor(cfgs[name][vid]).to(pos))
            es, fs = call(stock)
            ef, ff = call(fused)
            ncap, gen, dmax, nover = state()
            ef2, ff2 = call(fused)
            assert torch.equal(ef, ef2) and torch.equal(ff, ff2), f"{name}: fused call not bitwise repeatable"
            de = abs(ef - es).item() / abs(es).item()
            rel = ((ff - fs).norm() / fs.norm()).item()
            print(f"{name}: neighbours {deg[name].min()}..{deg[name].max()} ({(deg[name] > 128).sum()} atoms > 128), "
                  f"packed max degree {dmax} ({nover} targets > 128), E {int(deg[name].sum())}, captures {ncap}, "
                  f"op generation {gen}; energy {ef.item():.4f} eV (stock {es.item():.4f}, rel {de:.2e}), "
                  f"forces rel {rel:.2e}, |F| max {fs.abs().max().item():.2f} eV/A")
            assert bool(torch.isfinite(ff).all()) and de < 1e-6 and rel < 3e-3, (name, de, rel)
            # the packed list holds the padding self-loops as well (at most a few per atom); fp32 ties at the cutoff
            assert deg[name].max() - 2 <= dmax <= deg[name].max() + 8
            if step == 0:
                assert dmax <= 128 and nover == 0
            elif name == "A2":     # atoms pushed above 128 neighbours: same graph, same buffers
                assert dmax > 128 and nover >= (deg[name] > 128).sum()
                assert (ncap, gen) == log["A"][:2], "re-capture / re-allocation for a list that fits the capacity"
            elif name == "A":      # and back: bitwise the first result
                assert (ncap, gen) == log["A"][:2]
                assert torch.equal(ef, res["A"][0]) and torch.equal(ff, res["A"][1]), "A not reproduced bitwise"
            else:
                assert dmax > 200
            res[name], log[name] = (ef, ff), (ncap, gen)
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
