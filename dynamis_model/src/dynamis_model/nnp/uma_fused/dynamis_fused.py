"""Dynamis integration of the fused UMA-s edge blocks (docs/uma_fused/README.md).

    model = UMAModel("uma-s-1p2", dataset="omol", device="cuda", fused=True)

UMAModel calls, in this order:
  * ``fused_inference_settings(settings)`` in __init__ (TF32, merged MOLE, no activation checkpointing),
  * ``enable_fused(backbone)`` once, in predict() right after fairchem's _lazy_init (the MOLE merge builds a new
    backbone instance) and before the first (compiled) forward,
  * ``new_topology()`` in every __call__ right after it rebuilds the neighbour list (radius_graph_pbc_cuda).

What enable_fused patches (per instance, in place; works on fairchem's eSCNMDBackbone and Dynamis'
DistributedESCNMDBackbone):
  * blocks[i].edge_wise.forward -> edge_block.FusedEdgeBlock (radial fc3 folded into the op) in CUDA-graph
    capacity mode (GPU tile packing into fixed-capacity buffers, one cute.compile + one graph capture per capacity, no recompile / recapture when the neighbour list changes within capacity);
  * the unified radial MLP returns the last hidden h [E, 128] instead of the radial [E, 1536] (fold);
  * EdgeDegreeEmbedding -> fused Triton scatter, RMS-norm SH -> broadcast form, SpectralAtomwise gate -> 2-D GEMM;
  * FP16 GEMMs outside the edge op + exact fp32 l=2 Wigner (fp16_patches, ``fp16_parts``).
Contract of the replaced edge-wise forward: x [N, 9, 128] fp32 (N may include ghost rows), edge_index [2, E] with
edge_index[1] = LOCAL row of x of the target, edges grouped by target (contiguous segments, any segment order);
returns [N, 9, 128] with zero rows for nodes that are no edge's target. scatter_target / node_offset / gp_ctx are
ignored (Dynamis' backbone passes edges already filtered to local targets).
"""
import dataclasses
import logging

import torch

log = logging.getLogger(__name__)

_EPOCH = [0]


def fused_inference_settings(settings):
    """the settings the fused path is validated with: TF32, merged MOLE, no activation checkpointing,
    external_graph_gen=True (the backbone uses the neighbour list built by UMAModel.__call__, which is grouped by
    target as the fused packer requires, instead of regenerating its own); compile kept as given"""
    return dataclasses.replace(settings, tf32=True, merge_mole=True, activation_checkpointing=False,
                               external_graph_gen=True)


def new_topology():
    """declare a new neighbour list (call after every rebuild of edge_index): the fused blocks re-pack their tile
    topology once (GPU, no host sync) and share it across the layers of the predict"""
    from dynamis_model.nnp.uma_fused.edge_block import set_topology_epoch
    _EPOCH[0] += 1
    set_topology_epoch(_EPOCH[0])
    return _EPOCH[0]


def enable_fused(backbone, *, fp16_parts="all,wig32", n_headroom=None):
    """patch a (merged) UMA-s backbone in place; returns the list of fused block objects.
    n_headroom: node-capacity headroom of the fused blocks (None = edge_block.CAP_N_HEADROOM)."""
    from dynamis_model.nnp.uma_fused.edge_block import FusedEdgeBlock
    from dynamis_model.nnp.uma_fused.fairchem_patches import (
        patch_edge_degree_embedding, patch_rms_norm_sh, patch_spectral_atomwise, patch_unified_radial_hidden)
    from dynamis_model.nnp.uma_fused.reference import EdgeBlockWeights

    if getattr(backbone, "_dynamis_fused", None) is not None:
        return backbone._dynamis_fused
    dev = next(backbone.parameters()).device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (10, 0):
        raise RuntimeError("the fused UMA-s path needs an sm_100 (B200 / GB200) GPU; use UMAModel(fused=False)")
    assert backbone.lmax == 2 and backbone.mmax == 2 and backbone.sphere_channels == 128, "UMA-s only"
    assert patch_edge_degree_embedding(backbone.edge_degree_embedding), "EDE patch needs UMASFastGPUBackend"
    # the fused EDE and edge op read wigner / wigner_inv_env as [E, 9, 9] (fairchem 2.22's UMASFastGPUBackend);
    # backends that pack wigner_inv into 2D [E, 35] (newer fairchem, see the envelope reshape in uma.py) are not supported
    eye = torch.eye(9, device=dev)[None]
    _, wi = backbone.backend.prepare_wigner(eye, eye, backbone.mappingReduced, None)
    if wi.dim() != 3 or tuple(wi.shape[1:]) != (9, 9):
        raise RuntimeError(f"the fused UMA-s path needs wigner_inv as [E, 9, 9]; this fairchem backend gives "
                           f"{tuple(wi.shape)}. Use UMAModel(fused=False)")
    n_ok = sum(patch_rms_norm_sh(m) for m in [backbone.norm] + [b.norm_1 for b in backbone.blocks]
               + [b.norm_2 for b in backbone.blocks])
    assert n_ok == 1 + 2 * len(backbone.blocks), n_ok
    um = backbone._unified_radial_mlp
    assert patch_unified_radial_hidden(um)
    blocks = []
    for i, blk in enumerate(backbone.blocks):
        ew = blk.edge_wise
        fb = FusedEdgeBlock(EdgeBlockWeights.from_edgewise(ew), um.fc3_weight[i], um.fc3_bias[i], dev,
                            n_headroom=n_headroom)

        def fwd(x, x_edge, edge_index, wigner, wigner_inv_envelope, *a, _fb=fb, **k):
            # x_edge = this layer's radial MLP last hidden h (radial fold); see module docstring
            return _fb.op(x, edge_index, wigner, wigner_inv_envelope, x_edge)
        ew.forward = fwd
        assert patch_spectral_atomwise(blk.atom_wise)
        blocks.append(fb)
    from dynamis_model.nnp.uma_fused.fp16_patches import apply_all
    log.info("fp16 patches: %s", apply_all(backbone, fp16_parts))
    backbone._dynamis_fused = blocks
    return blocks


# ------------------------------------------------------------------------------------------------ whole-call graph
class _UMAAdaptor:
    """the MLIPPredictUnit-like surface GraphedPredict needs, backed by Dynamis' UMAModel (its own _run_inference:
    Dynamis backbone + MaskedHeadWrapper energy/forces + ghost element references)"""

    def __init__(self, uma):
        self.uma = uma

    @property
    def device(self):
        return self.uma.device

    @property
    def inference_settings(self):
        return self.uma.predictor.inference_settings

    @property
    def model(self):
        return self.uma.predictor.model

    @property
    def lazy_model_intialized(self):
        return self.uma.predictor.lazy_model_intialized and self.uma._fused_applied

    def predict(self, data):
        return self.uma.predict(data)

    def _run_inference(self, data, undo_refs):
        return self.uma._run_inference(data, undo_refs)


def graphed_uma_call(uma, pad=1.01, piecewise=False):
    """GraphedPredict over UMAModel's inference: one CUDA graph for the compiled forward + fused op +
    autograd forces + denorm; edges padded to E_cap = pad * E with zero-contribution self-loops, so a new neighbour
    list (every Dynamis step) is an in-place GPU re-pack + replay, re-capture only when E > E_cap or N changes.
    piecewise (several ranks): CUDA-graph segments between the halo pushes (forward and backward), the pushes eager
    (graphed_predict.PiecewiseGraph), so any exchanger works, also one that is not replay-safe inside a graph.
    Returns a callable data -> {"energy": [1], "forces": [N, 3]} (graph-owned static tensors)."""
    from dynamis_model.nnp.uma_fused.graphed_predict import GraphedPredict, fast_clone
    from fairchem.core.units.mlip_unit.predict import _prepare_inference_gradients

    assert uma.predictor.inference_settings.compile, (
        "fused_graph needs the compiled model: eager fairchem copies host tensors (dataset embedding lookup) "
        "inside the forward, which a CUDA-graph capture rejects")

    class GraphedUMACall(GraphedPredict):
        def _make_key(self, data, E_eff, N_eff):
            # baked into the graph besides the shapes: the python-int num_local slicing (MaskedHeadWrapper, balance
            # channels, ghost element refs) and the exchanger buffers / index tensors, which initialize_buffers
            # replaces (index tensors) or may re-allocate (buffers) on every repartition / halo rebuild
            # (UMAModel._buffers_epoch)
            return super()._make_key(data, E_eff, N_eff) + (
                int(data["num_local"]), uma._buffers_epoch,
                tuple(getattr(e, "generation", 0) for e in [uma.exchanger]))

        def _pad_nodes(self, data, N_nodes):
            # padding self-loops only on owned rows (every edge target is < num_local after the ghost-target filter):
            # never open target segments on halo-ghost rows
            nl = int(data["num_local"])
            return nl if 0 < nl < N_nodes else N_nodes

        def _body(self, static):
            p = self.pred
            d = fast_clone(static)
            _prepare_inference_gradients(p.model.module.backbone, d)
            preds = p._run_inference(d, True)
            ds = p.uma.dataset
            return {"energy": preds[f"{ds}_energy"], "forces": preds[f"{ds}_forces"]}

    agree = None
    import torch.distributed as dist
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        # the graphs hold balance_channels all_reduces and the predict has halo pushes: a rank that re-captures
        # executes one eager predict (or capture + replay) while its peers replay -> all ranks must re-capture at the
        # same call (else a peer replays against a capturing rank: NCCL / halo-exchange mismatch or a hang)
        # CPU tensor -> gloo when the default group has a CPU backend (TorchDistEnv: "cuda:nccl,cpu:gloo"), else a
        # 1-int NCCL all_reduce (+ .item(); __call__ host-syncs before this point anyway)
        dev = "cpu" if "gloo" in str(dist.get_backend()) else torch.device("cuda", torch.cuda.current_device())

        def agree(need):
            t = torch.tensor([1 if need else 0], dtype=torch.int32, device=dev)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            return bool(t.item())

    return GraphedUMACall(_UMAAdaptor(uma), pad=pad, agree=agree, piecewise=piecewise)


# ------------------------------------------------------------------------------------------------ skin neighbour list
class SkinNeighborList:
    """Verlet (skin) neighbour list for the fused graph path (UMAModel(skin=...)), one or several ranks.

    Several ranks (domain decomposition): the candidates are built on the first n_rows rows (owned atoms + real halo
    ghosts; the capacity-padded ghost block's pad rows follow them and are never an edge endpoint) and keep only edges
    whose target is an owned row (< n_tgt), i.e. the backbone's ghost-target filter is applied once per build instead
    of every call; the padding self-loops go on owned rows only (GraphedUMACall._pad_nodes). The ghost set and its row
    order are fixed between halo rebuilds and the ghost rows' positions are this call's pushed positions, so the
    candidates stay valid until some row (owned or ghost) moved > skin / 2 or the halo changed (caller: ``token``).
    Each rank decides its rebuilds alone (no collective): its list only has to be right for its own targets.

    A candidate list with radius cutoff + skin is built with radius_graph_pbc_cuda only when some atom moved more than
    skin / 2 since the last build (minimum-image displacement) or the cell / atom count changed. Every call:
      * one small device reduction (max displacement, number of candidates inside the cutoff, cell changed) and ONE
        host read of 3 scalars (the only sync of the call),
      * a device-only compaction of the candidates inside the cutoff into a fixed-capacity list of E_cap edges,
        grouped by target in node order (each node: its kept edges in candidate order, then its padding self-loops);
        the E_cap - E padding edges are self-loops t -> t shifted by PAD_CELLS cells (envelope 0: exact zero
        contribution, same as graphed_predict.pad_edges), spread evenly over the nodes.
    Atoms wrapped into the box between builds are handled: the integer lattice shift of each atom since the build
    corrects the candidate cell offsets (vec = pos[s] - pos[t] + off @ cell stays the true pair vector).
    Dropped candidates (d >= cutoff) contribute exactly zero in the model (polynomial envelope = 0 beyond the cutoff),
    so the result equals the exact radius-cutoff list up to the edge order inside the tiles.
    Candidates live in fixed-capacity buffers (Ec_cap = 1.1 * Ec; dummy entries 0 -> 0 shifted by PAD_CELLS are never
    kept), so the per-call work has fixed shapes: `fast_call` replays it as a small CUDA graph ("prep graph": measure +
    compaction straight into the whole-call graph's static edge buffers + fused-op tile re-pack + one pinned D2H of
    the flags), then ONE sync, then the whole-call graph replay. Any rebuild / overflow -> the eager path.
    Returns (edge_index [2, E_cap], cell_offsets [E_cap, 3], E_cap, E); E_cap grows (pad * E) when E > E_cap
    (-> the caller's graph re-captures) and is re-fitted (may shrink; graphed_predict.ECAP_REFIT) when the row count
    of pos or the target count changes (a repartition: the caller re-captures anyway)."""

    EC_HEADROOM = 1.10

    def __init__(self, cutoff, skin, pad=1.01):
        from dynamis_model.nnp.uma_fused.graphed_predict import PAD_CELLS
        self.cutoff, self.skin, self.pad, self.pad_cells = float(cutoff), float(skin), float(pad), PAD_CELLS
        self.cand = None
        self.N = self.n_rows = self.n_tgt = None   # rows of pos / candidate rows / target (padding) rows
        self.token = None                          # caller's halo token of the current candidates
        self.E_cap = None
        self.E = None                              # edges inside the cutoff at the last call (diagnostics)
        self.Ec_cap = 0
        self.prep = None
        self.types0 = None
        self.stats = dict(calls=0, builds=0, grows=0, fast=0, fast_fallback=0, prep_captures=0)

    def _build(self, pos, cell, pbc):
        from dynamis_state import radius_graph_pbc_cuda
        nr, nt = self.n_rows, self.n_tgt
        pr = pos if nr == pos.shape[0] else pos[:nr]
        with torch.no_grad():
            ei, off, _ = radius_graph_pbc_cuda(
                data=type("Data", (object,), {"pos": pr, "cell": cell, "natoms": [nr], "pbc": pbc})(),
                radius=self.cutoff + self.skin, max_num_neighbors_threshold=0, enforce_max_neighbors_strictly=False)
            if nt < nr:
                # owned targets only (the list is grouped by target: a target filter keeps the grouping)
                keep = ei[1] < nt
                ei, off = ei[:, keep], off[keep]
        N, Ec = pos.shape[0], ei.shape[1]
        dev = pos.device
        if self.cand is None or Ec > self.Ec_cap or N != self.N:
            self.Ec_cap = int(Ec * self.EC_HEADROOM) + 1
            self.cand = torch.zeros(2, self.Ec_cap, dtype=ei.dtype, device=dev)
            self.cand_off = torch.full((self.Ec_cap, 3), self.pad_cells, dtype=off.dtype, device=dev)
            self.first = torch.arange(self.Ec_cap, device=dev)
            self.pos0 = torch.empty_like(pos)
            self.cell0 = torch.empty_like(cell[0])
            self.cinv = torch.empty_like(cell[0])
            self.prep = None                       # new buffer addresses
        self.cand.zero_()
        self.cand[:, :Ec] = ei
        self.cand_off.fill_(self.pad_cells)
        self.cand_off[:Ec] = off
        t = ei[1]
        e = torch.arange(Ec, device=dev)
        first = torch.ones(Ec, dtype=torch.bool, device=dev)
        first[1:] = t[1:] != t[:-1]
        self.first.copy_(torch.arange(self.Ec_cap, device=dev))
        self.first[:Ec] = torch.cummax(torch.where(first, e, 0), 0)[0]   # first candidate of the target segment
        self.pos0.copy_(pos)
        self.cell0.copy_(cell[0])
        self.cinv.copy_(torch.linalg.inv(self.cell0.double()).to(pos.dtype))
        self.N = N
        self.stats["builds"] += 1

    def _measure_dev(self, pos, cell):
        s, t = self.cand
        disp = pos - self.pos0
        frac = disp @ self.cinv
        n = torch.round(frac)                         # integer lattice shift of each atom since the build (wraps)
        true = (frac - n) @ self.cell0
        dmax2 = (true * true).sum(1).max()
        off = self.cand_off - n[s] + n[t]
        vec = pos[s] - pos[t] + off @ self.cell0
        keep = (vec * vec).sum(1) < self.cutoff * self.cutoff
        cnt = keep.sum()
        chg = (cell[0] != self.cell0).any()
        return torch.stack([dmax2.double(), cnt.double(), chg.double()]), keep, off

    def __call__(self, pos, cell, pbc, types=None, n_rows=None, n_tgt=None, token=None):
        """n_rows: candidate rows (default all), n_tgt: owned target rows (default n_rows), token: the caller's halo
        identity (a change forces a rebuild: new ghost set / row order)."""
        self.stats["calls"] += 1
        self.types0 = None if types is None else types.detach().clone()   # atom types the eager call loads
        pos = pos.detach()
        nr = pos.shape[0] if n_rows is None else int(n_rows)
        nt = nr if n_tgt is None else int(n_tgt)
        with torch.no_grad():
            # new row count / owned count (a repartition): the caller's graph re-captures anyway (its key holds both).
            # Not n_rows alone: a halo rebuild that fits the padded ghost block changes only the real rows (no
            # re-capture unless E_cap changes)
            resized = self.cand is None or pos.shape[0] != self.N or nt != self.n_tgt
            if resized or (nr, nt) != (self.n_rows, self.n_tgt) or token != self.token:
                self.n_rows, self.n_tgt, self.token = nr, nt, token
                self._build(pos, cell, pbc)
            f, keep, off = self._measure_dev(pos, cell)
            h = f.tolist()                            # the one host sync per call
            if h[0] > (0.5 * self.skin) ** 2 or h[2]:
                self._build(pos, cell, pbc)
                f, keep, off = self._measure_dev(pos, cell)
                h = f.tolist()
            E = int(h[1])
            from dynamis_model.nnp.uma_fused.graphed_predict import ECAP_REFIT, ECAP_REFIT_PAD
            E_refit = int(E * max(self.pad, ECAP_REFIT_PAD)) + 1
            if self.E_cap is None or E > self.E_cap:
                self.E_cap = int(E * self.pad) + 1
                self.stats["grows"] += 1
                self.prep = None
            elif resized and E_refit < self.E_cap and ECAP_REFIT:
                # re-fit at a repartition (no extra re-capture): else a rank that got fewer edges keeps computing up
                # to its historical maximum E_cap (padding self-loops are real work in every kernel)
                self.E_cap = E_refit
                self.stats["shrinks"] = self.stats.get("shrinks", 0) + 1
                self.prep = None
            self.E = E
            return self._compact(keep, off, self.n_tgt) + (self.E_cap, E)

    def _compact(self, keep, off, N, out_ei=None, out_off=None):
        """N: the target rows (every kept edge's target is < N); padding self-loops go on [0, N)"""
        s, t = self.cand
        dev = keep.device
        E_cap = self.E_cap
        k = keep.long()
        deg = torch.zeros(N, dtype=torch.long, device=dev).index_add_(0, t, k)
        P = E_cap - deg.sum()                                       # device scalar, >= 0 (checked by the caller)
        nodes = torch.arange(N, device=dev)
        pad = torch.div(P, N, rounding_mode="floor") + (nodes < torch.remainder(P, N)).long()
        seg = deg + pad
        end = torch.cumsum(seg, 0)
        start = end - seg
        ck = torch.cumsum(k, 0) - k
        r = ck - ck[self.first]                                     # rank among the kept edges of the same target
        dst = torch.where(keep, start[t] + r, E_cap).clamp_(max=E_cap)   # dropped (or E > E_cap) -> dump slot
        j = torch.arange(E_cap, device=dev)
        node_j = torch.searchsorted(end, j, right=True).clamp_(max=N - 1)   # node owning output slot j (padding)
        oe = torch.empty(2, E_cap + 1, dtype=self.cand.dtype, device=dev)
        oe[:, :E_cap] = node_j
        oe[:, dst] = self.cand
        oo = torch.full((E_cap + 1, 3), self.pad_cells, dtype=off.dtype, device=dev)
        oo[dst] = off
        if out_ei is None:
            return oe[:, :E_cap].contiguous(), oo[:E_cap]
        out_ei.copy_(oe[:, :E_cap])
        out_off.copy_(oo[:E_cap])
        return out_ei, out_off

    # ------------------------------------------------------------------ fast path: prep graph + whole-call replay
    def _prep_key(self, gp):
        from dynamis_model.nnp.uma_fused import edge_block
        cs = next(iter(edge_block._CAP.values()), None)
        return (gp.ncapture, id(gp.graph), id(cs), cs and cs["gen"], self.E_cap, self.Ec_cap, id(self.cand))

    def fast_call(self, pos, cell, gp, pbc=None, types=None, token=None):
        """whole-call result dict (graph-owned) or None (-> caller runs the eager path). Requires a previous eager
        call that left gp with a graph at E_cap == self.E_cap.
        Several ranks (gp.agree set): the graph segments hold collectives (balance_channels) and the halo pushes run
        between them, so every rank must take the same branch: all ranks call fast_call at the same calls (the caller's
        condition depends on collective state only) and agree on replay vs. eager fallback with one collective."""
        from dynamis_model.nnp.uma_fused import edge_block
        ok = not (self.cand is None or gp.graph is None or gp.key is None or gp.E_cap != self.E_cap
                  or pos.shape[0] != self.N or len(edge_block._CAP) != 1 or token != self.token)
        if ok:
            sp = gp.inputs["pos"]
            ok = sp.shape == pos.shape and sp.dtype == pos.dtype
        if ok:
            ok = self._fast_prep(pos, cell, gp, pbc, types)
        if gp.agree is not None:
            ok = not gp.agree(not ok)
        if not ok:
            self.stats["fast_fallback"] += 1
            return None
        gp.graph.replay()
        self.stats["calls"] += 1
        self.stats["fast"] += 1
        return gp.out

    def _fast_prep(self, pos, cell, gp, pbc, types):
        """prep graph (measure + compaction into gp's static edge buffers + tile re-pack) and its one sync;
        True if gp's graph may be replayed on the result"""
        key = self._prep_key(gp)
        if self.prep is None or self.prep[0] != key:
            self._capture_prep(gp, cell, key)
        _, g, hf, hc, scell = self.prep
        thr = (0.5 * self.skin) ** 2
        with torch.no_grad():
            gp.inputs["pos"].copy_(pos)
            scell.copy_(cell)
            g.replay()
            torch.cuda.current_stream().synchronize()          # the one sync: flags of this call's list
        if hf[0] > thr and pbc is not None and not hf[2]:
            # skin exceeded: rebuild the candidates in place (same buffers -> same prep graph) and replay prep again.
            # The whole-call graph's other static inputs (atomic numbers, ...) are not refreshed on this path: if the
            # atoms were re-ordered (repartition) -> eager path
            if types is None or self.types0 is None or not torch.equal(types, self.types0):
                return False
            self._build(pos, cell, pbc)
            if self.prep is None:                          # candidate capacity outgrown -> eager path re-captures
                return False
            with torch.no_grad():
                g.replay()
                torch.cuda.current_stream().synchronize()
            self.stats["fast_rebuilds"] = self.stats.get("fast_rebuilds", 0) + 1
        self.E = int(hf[1])
        return not (hf[0] > thr or hf[2] or hf[1] > self.E_cap or hc[2] or hc[3])

    def _capture_prep(self, gp, cell, key):
        from dynamis_model.nnp.uma_fused import edge_block
        cs = next(iter(edge_block._CAP.values()))
        topo = cs["topo"]
        sp, sei, soff = gp.inputs["pos"], gp.inputs["edge_index"], gp.inputs["cell_offsets"]
        scell = cell.detach().clone()
        hf = torch.zeros(3, dtype=torch.float64, pin_memory=True)
        hc = torch.zeros(4, dtype=torch.int32, pin_memory=True)

        def body():
            f, keep, off = self._measure_dev(sp, scell)
            self._compact(keep, off, self.n_tgt, sei, soff)
            topo.update(sei)
            hf.copy_(f, non_blocking=True)
            hc.copy_(topo.d["counts"], non_blocking=True)

        with torch.no_grad():
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                body()                                   # warm-up (allocator, lazy inits)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
        self.prep = (key, g, hf, hc, scell)
        self.stats["prep_captures"] += 1
