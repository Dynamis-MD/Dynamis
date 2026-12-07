"""CUDA graph(s) of a predict (energy + autograd forces); used through dynamis_fused.graphed_uma_call.

A manual capture of ``pred._run_inference`` (compiled model forward, the fused edge op in cap mode recording its
kernels directly, autograd backward for the forces, denorm / element-reference undo), with static input buffers. Per
call: copy the input tensors into the static buffers, replay, return the static outputs (overwritten by the next
call: clone if you keep them). One rank: one CUDA graph for the whole predict. Several ranks (``piecewise``): one
graph per segment between the halo pushes, the pushes run eagerly in between (``PiecewiseGraph``).

Edges are padded to a capacity E_cap = pad * E (pad_edges), so the key (N, E_cap, tensor keys / dtypes) does not
change with the neighbour list: a new list is re-packed in place and the same graph replayed; re-capture only when
E > E_cap or the atom count changes. Between re-captures the capacity only grows; when the atom count changes (a
repartition: re-capture anyway) it is re-fitted to the current E and may shrink (ECAP_REFIT). The first call after a key change runs the ungraphed path as warm-up (its
result is returned) and captures; later calls replay.
Requirements: single system (len(natoms) == 1), merge_mole fixed composition (checked by fairchem at capture only),
everything inside the model capturable (no host syncs) — true for uma-s + fused op in cap mode with an epoch set.
"""
import os
import time

import torch

from fairchem.core.units.mlip_unit.predict import _prepare_inference_gradients

# Padded edge capacities (here, SkinNeighborList, the fused op's edge_block._CAP) are re-fitted to the current edge
# count when the caller re-captures anyway (new atom count: a repartition), so a rank that was given fewer edges
# does not keep computing up to its historical maximum (padding edges are real work in every kernel). The re-fit
# keeps ECAP_REFIT_PAD headroom (> the 1 % grow pad: fewer grow re-captures right after a repartition).
# DYNAMIS_UMA_ECAP_REFIT=0: capacities only grow (old behaviour).
ECAP_REFIT = os.environ.get("DYNAMIS_UMA_ECAP_REFIT", "1") != "0"
ECAP_REFIT_PAD = float(os.environ.get("DYNAMIS_UMA_ECAP_REFIT_PAD", "1.03"))
# Large systems: drop the old whole-call graph and capture into a fresh pool before a re-capture's warm-up (the warm-up
# runs outside the pool, so the old pool, ~94 GB at 64k atoms, would sit idle beside it -> OOM). 0: old behaviour.
RECAPTURE_FRESH_POOL = os.environ.get("DYNAMIS_UMA_RECAPTURE_FRESH_POOL", "1") != "0"


_TOKEN = [0]


def fast_clone(data):
    """AtomicData.clone() without validate() (which syncs ~10 times: natoms.sum().item(), batch.max(), ...):
    same tensor clones, fresh key set; the batch statistics dicts are shared (read-only in predict)."""
    d = object.__new__(type(data))
    for k, v in data.__dict__.items():
        if torch.is_tensor(v):
            v = v.clone()
        elif k == "__keys__":
            v = set(v)
        object.__setattr__(d, k, v)
    return d


EDGE_KEYS = ("edge_index", "cell_offsets", "nedges")
PAD_CELLS = 8.0   # padding edges: self-loops shifted by (8, 8, 8) cells -> far beyond the cutoff (checked at capture)


def pad_edges(ei, off, N, E_cap):
    """Pad an edge list grouped by target (one contiguous segment per target node, any segment order) to E_cap
    edges without host sync. The P = E_cap - E padding edges are self-loops t -> t with cell offset (8, 8, 8),
    spread evenly over the nodes [0, N); each node's padding edges follow its own segment (edge-less nodes: new
    segments at the end), so the list stays grouped by target and every real edge keeps its relative order. A padding
    edge has distance >> cutoff, i.e. envelope 0 (torch.where) -> wigner_inv_envelope 0, Gaussian radial basis 0: it
    adds exact zeros to every message and its gradient w.r.t. the positions is exactly 0 (src == tgt, constant shift)."""
    E = ei.shape[1]
    P = E_cap - E
    assert P >= 0
    dev = ei.device
    tgt = ei[1]
    e = torch.arange(E, device=dev)
    nodes = torch.arange(N, device=dev)
    pad = (P // N) + (nodes < (P % N)).long()
    deg = torch.zeros(N, dtype=torch.long, device=dev).index_add_(0, tgt, torch.ones_like(tgt))
    is_last = torch.ones(E, dtype=torch.bool, device=dev)
    is_last[:-1] = tgt[1:] != tgt[:-1]
    after = is_last.long() * pad[tgt]
    pr = e + (torch.cumsum(after, 0) - after)                 # new position of real edge e
    last = torch.full((N,), -1, dtype=torch.long, device=dev).scatter_reduce_(0, tgt, e, "amax")
    has = deg > 0
    pad0 = torch.where(has, 0, pad)                             # padding of edge-less nodes -> end of the list
    end0 = E + (pad * has.long()).sum() + (torch.cumsum(pad0, 0) - pad0)
    start = torch.where(has, pr[last.clamp(min=0)] + 1, end0)
    cum = torch.cumsum(pad, 0)
    j = torch.arange(P, device=dev)
    pn = torch.searchsorted(cum, j, right=True)                 # node of padding edge j
    pp = start[pn] + (j - (cum[pn] - pad[pn]))
    out_ei = torch.empty(2, E_cap, dtype=ei.dtype, device=dev)
    out_ei[:, pr] = ei
    out_ei[:, pp] = pn.to(ei.dtype).expand(2, P)
    out_off = torch.empty(E_cap, off.shape[1], dtype=off.dtype, device=dev)
    out_off[pr] = off
    out_off[pp] = PAD_CELLS
    return dict(edge_index=out_ei, cell_offsets=out_off,
                nedges=torch.full((1,), E_cap, dtype=torch.long, device=dev))


class PiecewiseGraph:
    """A predict captured as a sequence of CUDA graphs with eager steps between them (several ranks).

    While ``capture(body)`` runs, every halo push (FeaturePushToExchange forward AND backward, via
    comm.graph_break.run_eager) is a graph break: the open segment is ended and replayed at once (so the capture
    pass computes real values), the push runs eagerly on the real data, and the next segment begins on the same
    stream and private pool. ``replay()`` = segment 0, push 0, segment 1, ... in capture order (one pool shared by all
    segments is valid for this fixed replay order). The pushes thus run with their live host-side state
    (GPUDirectExchanger's ++call_counter_ generation and peer waits), so an exchanger that is not replay-safe inside
    a graph is correct; the graphs hold only shapes and addresses (and the balance_channels NCCL all_reduces). A
    push's input is a pool tensor of the previous segment and its result is copied into the tensor the capture pass
    returned (kept alive here, read by the next segment). UMA-s: 5 forward + 5 backward pushes -> 11 segments.

    Capture mode "relaxed": the backward segments are begun / ended on the autograd engine's device thread, the
    first and the forward ones on the caller's thread. The default ("global") and "thread_local" modes refuse a
    capture_end from another thread than capture_begin (cudaErrorStreamCaptureWrongThread). Relaxed mode does not
    flag unsafe CUDA calls (e.g. a cudaMalloc) made by OTHER threads during a segment; nothing else runs on the GPU
    during a Dynamis predict."""

    def __init__(self, pool):
        self.pool = pool
        self.graphs, self.steps = [], []
        self._cur = None

    def _begin(self):
        g = torch.cuda.CUDAGraph()
        g.capture_begin(pool=self.pool, capture_error_mode="relaxed")   # cross-thread segments: class docstring
        self._cur = g

    def _end(self):
        g, self._cur = self._cur, None
        g.capture_end()
        self.graphs.append(g)
        g.replay()

    def eager(self, fn, x):
        self._end()
        out = fn(x)
        self.steps.append((fn, x, out))
        self._begin()
        return out

    def capture(self, body):
        from dynamis_model.comm.graph_break import graph_break_handler
        with graph_break_handler(self.eager):
            self._begin()
            try:
                out = body()
            finally:
                if self._cur is not None:
                    if torch.cuda.is_current_stream_capturing():
                        self._end()
                    else:
                        self._cur = None
        return out

    def replay(self):
        steps = self.steps
        for i, g in enumerate(self.graphs):
            g.replay()
            if i < len(steps):
                fn, x, out = steps[i]
                r = fn(x)
                if r.data_ptr() != out.data_ptr():
                    out.copy_(r)

    @property
    def nsegments(self):
        return len(self.graphs)


def _with_edges(data, edges):
    d = fast_clone(data)
    for k, v in edges.items():
        object.__setattr__(d, k, v)
    return d


def _update_topology(edge_index, N, shrink=False):
    """Rebuild the fused op's GPU topology (all devices) from edge_index NOW, regardless of the epoch cache (the padded
    list is not what the caller's epoch refers to). Returns True if a capacity re-allocation happened.
    shrink (at a re-capture only): an oversized capacity is re-allocated to fit (edge_block.CAP_SHRINK)."""
    from dynamis_model.nnp.uma_fused import edge_block
    gens = {d: c["gen"] for d, c in edge_block._CAP.items()}
    for d, cs in list(edge_block._CAP.items()):
        cs["ep"], cs["ei"] = object(), None     # force the rebuild
        cs = edge_block._cap_topology(d, edge_index, N, shrink=shrink)
        # immediate capacity check (one host sync per new neighbour list, ~0.3-0.5 ms at 2k W=2): the op's lazy check
        # would raise OverflowError one call LATER, after a replay on an overflowed tile list (fatal in MD).
        # On overflow: re-allocate now (fresh tile-count measurement) -> the caller re-captures.
        try:
            edge_block._cap_check(cs)
        except OverflowError:
            cs["E_cap"] = -1                    # force _cap_topology's re-allocation branch
            cs["ep"], cs["ei"] = object(), None
            edge_block._cap_check(edge_block._cap_topology(d, edge_index, N))
    return {d: c["gen"] for d, c in edge_block._CAP.items()} != gens


def _epoch():
    from dynamis_model.nnp.uma_fused.edge_block import _TOPO_EPOCH
    return _TOPO_EPOCH[0]


class GraphedPredict:
    """pad: edge headroom (E_cap = pad * E). Re-capture when E > E_cap (the capacity then grows with the same
    headroom) or the atom count changes (the capacity is then re-fitted, ECAP_REFIT). Subclasses define ``_body`` (the captured predict). piecewise: capture a
    PiecewiseGraph (graph breaks at the halo pushes) instead of one CUDA graph."""

    def __init__(self, pred, pad, agree=None, warmup_first=2, warmup_recapture=1, piecewise=False):
        # agree: optional callable(bool) -> bool, called once per __call__ with this rank's "must re-capture" flag; it
        # must return the OR over all ranks (a collective). Multi-rank graphs that contain collectives / halo-exchange
        # barriers must re-capture on every rank at the same call; each rank then executes exactly one predict.
        self.agree = agree
        self.cap_stream = None
        self.pad, self.E_cap, self._pad_ep = pad, None, object()
        self._realloc = False
        self.prepadded = None    # set by the caller when data already holds a padded list of E_cap edges (skin list)
        self._last_N = None
        self.pred = pred
        self.piecewise = piecewise
        self.key = None
        self.graph = None
        self.warmup_first, self.warmup_recapture = warmup_first, warmup_recapture
        self.pool = torch.cuda.graph_pool_handle()
        self.ncapture = 0
        self.static = None

    # same host prep as MLIPPredictUnit.predict (minus the single-atom shortcut)
    def _prep(self, data):
        p = self.pred
        dd = data.to(p.device).clone()
        dtype = p.inference_settings.base_precision_dtype
        for k, v in dd:
            if torch.is_tensor(v) and v.is_floating_point():
                dd[k] = v.to(dtype)
        p.model.module.on_predict_check(dd)          # MOLE composition check
        _prepare_inference_gradients(p.model.module.backbone, dd)
        return dd

    def _body(self, static):
        """the captured part: per-call clone (as predict does) + inference; returns a dict of output tensors"""
        raise NotImplementedError

    def _pad_nodes(self, data, N_nodes):
        """node range [0, n) that receives the padding self-loops (default: all nodes). Subclasses restrict it to
        nodes that already are edge targets (domain decomposition: the owned atoms): a padding loop on an edge-less
        node opens a new target segment, i.e. a tile slot (<= 7 nodes per tile) -> hundreds of extra tiles when the
        padding spills onto halo ghosts (tile-capacity overflow in MD)."""
        return N_nodes

    def _make_key(self, data, E_eff, N_eff):
        return (N_eff, E_eff, tuple(data.dataset),
                tuple(sorted((k, v.dtype, () if k in EDGE_KEYS else tuple(v.shape[1:]))
                             for k, v in data if torch.is_tensor(v))))

    def __call__(self, data):
        assert len(data.natoms) == 1, "GraphedPredict: single system only"
        N, E = data.pos.shape[0], data.edge_index.shape[1]
        if E == 0:   # (pad_edges would fail with an opaque IndexError) typically non-finite positions from a NaN step
            raise RuntimeError(f"GraphedPredict: empty neighbour list (N = {N}, E = 0): non-finite positions (a "
                               "previous NaN energy / forces) or a cutoff below every pair distance")
        ep = _epoch()
        edges = None      # padded edge tensors to load (None: unchanged since the last call)
        pre = self.prepadded
        if pre is not None:
            assert E == pre
            self.E_cap = pre
        elif self.E_cap is None or E > self.E_cap:
            self.E_cap = int(E * self.pad) + 1
        key = self._make_key(data, self.E_cap, N)
        E_refit = int(E * max(self.pad, ECAP_REFIT_PAD)) + 1
        if (ECAP_REFIT and pre is None and self._last_N is not None and N != self._last_N
                and E_refit < self.E_cap):
            # new atom count (a repartition: re-capture anyway): re-fit the padded capacity, so it can also shrink
            self.E_cap = E_refit
            key = self._make_key(data, self.E_cap, N)
        if ep is None or ep != self._pad_ep or key != self.key or self.graph is None or N != self._last_N:
            edges = self._edges(data, N, pre)
            self._pad_ep = ep
        self._last_N = N
        if key == self.key and self.graph is not None and edges is not None and ep is not None:
            # new neighbour list at a fixed padded shape: the graph (captured under a fixed epoch) holds no topology
            # update -> rebuild the fused op's GPU topology in place now (eager, no recapture), unless its capacity
            # is exceeded (re-allocation = new buffers -> re-capture)
            if _update_topology(edges["edge_index"], N):
                self.key = None
                self._realloc = True    # new op buffers / kernel shapes: the re-capture needs its warm-up
        need = key != self.key or self.graph is None
        self.need_local = need       # this rank's own verdict (before the cross-rank agreement), for diagnostics
        if self.agree is not None:
            need = bool(self.agree(need))
            if need and edges is None:    # forced by a peer: (re-)pad for the capture
                edges = self._edges(data, N, pre)
                self._pad_ep = ep
        if need:
            self.key = None
            return self._recapture(data, data if edges is None else _with_edges(data, edges), key)
        with torch.no_grad():
            for k, buf in self.inputs.items():
                if k in EDGE_KEYS:
                    if edges is not None:
                        buf.copy_(edges[k])
                    continue
                buf.copy_(data[k], non_blocking=True)
        self.graph.replay()
        return self.out

    def _edges(self, data, N, pre):
        if pre is not None:
            return {k: data[k] for k in EDGE_KEYS}
        return pad_edges(data.edge_index, data.cell_offsets, self._pad_nodes(data, N), self.E_cap)

    def _warmup(self, static, nw):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(nw):
                res = self._body(static)
        torch.cuda.current_stream().wait_stream(s)
        return {k: v.detach().clone() for k, v in res.items()}

    def _capture(self, static):
        from dynamis_model.nnp.uma_fused import edge_block
        _TOKEN[0] += 1
        edge_block.CAPTURE_TOKEN[0] = _TOKEN[0]   # blocks 2.. reuse block 1's geometry pack inside this capture
        # manual capture_begin/end instead of `with torch.cuda.graph(...)`: the context manager calls
        # torch.cuda.empty_cache(), which frees the (shared) pool's cached blocks -> the capture cudaMallocs GBs again
        # (re-capture 110 ms at 16k vs 46 at 2k)
        cur = torch.cuda.current_stream()
        if self.cap_stream is None:
            self.cap_stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        self.cap_stream.wait_stream(cur)
        try:
            with torch.cuda.stream(self.cap_stream):
                if self.piecewise:   # segments are instantiated (and replayed) as they are captured
                    g = PiecewiseGraph(self.pool)
                    out = g.capture(lambda: self._body(static))
                else:
                    g = torch.cuda.CUDAGraph(keep_graph=True)
                    g.capture_begin(pool=self.pool)
                    try:
                        out = self._body(static)
                    finally:
                        g.capture_end()
        finally:
            edge_block.CAPTURE_TOKEN[0] = None
        cur.wait_stream(self.cap_stream)
        t = time.perf_counter()
        if not self.piecewise:
            g.instantiate()
        return g, {k: v.detach() for k, v in out.items()}, (time.perf_counter() - t) * 1e3

    def _recapture(self, data_real, data, key):
        from dynamis_model.nnp.uma_fused import edge_block
        p = self.pred
        T = [time.perf_counter()]
        if not p.lazy_model_intialized:
            p.predict(data_real)
        # keep the old graph alive until the new capture has begun: destroying the last graph of a private pool
        # makes the pool's use_count 0 and capture_begin(pool=...) then fails an allocator assert (torch.cuda.graph
        # hides that with its empty_cache()). The old graph's freed blocks are reused by the new capture (same pool,
        # the old graph is never replayed again); its static outputs are dropped first. Exception: a warm-up re-capture
        # of a large system switches to a fresh pool first (RECAPTURE_FRESH_POOL, below).
        old_graph, self.graph, self.out = self.graph, None, None
        static = self._prep(data)
        self.inputs = {k: v for k, v in static if torch.is_tensor(v)}
        # host checks (syncs) at capture only
        t = static.edge_index[1]
        nseg = int((t[1:] != t[:-1]).sum()) + 1
        assert nseg == int(t.unique().numel()), "GraphedPredict: edges must be grouped by target"
        sh = torch.full((1, 3), PAD_CELLS, dtype=static.cell.dtype, device=static.cell.device) @ static.cell.squeeze(0)
        cut = p.model.module.backbone.cutoff
        assert static.edge_index.shape[1] == data.edge_index.shape[1] and float(sh.norm()) > 2 * cut, \
            "padding shift not beyond the cutoff"
        res, nw = None, 0
        realloc, self._realloc = self._realloc, False
        if self.ncapture > 0 and not realloc:
            # no warm-up: update the fused op's GPU topology eagerly (outside the graph, same as the warm-up would);
            # a capacity re-allocation (new buffers / K2 compile) still needs the warm-up
            if not _update_topology(static.edge_index, static.pos.shape[0], shrink=True):
                T.append(time.perf_counter())
                try:
                    g, out, t_inst = self._capture(static)
                except Exception as e:   # noqa: BLE001  (e.g. a dynamo recompile inside the capture)
                    print(f"GraphedPredict: capture without warm-up failed ({type(e).__name__}: {e}); warming up")
                    g = None
                if g is not None:
                    T.append(time.perf_counter())
                    g.replay()
                    res = {k: v.clone() for k, v in out.items()}
        if res is None:
            if edge_block._CAP:
                _update_topology(static.edge_index, static.pos.shape[0], shrink=True)
            nw = self.warmup_first if self.ncapture == 0 else self.warmup_recapture
            if (RECAPTURE_FRESH_POOL and old_graph is not None
                    and static.edge_index.shape[1] > edge_block._SHARED_POOL_MIN_EP):
                # the warm-up runs outside the graph pool, so the old graph's pool (the whole-call transients,
                # ~94 GB at 64k atoms) would sit idle beside it: a slightly larger partition then OOMs. Drop the old
                # graph and capture into a fresh pool (the old one is never captured into again, so its use_count
                # reaching 0 is harmless; empty_cache returns its blocks).
                old_graph = None
                self.pool = torch.cuda.graph_pool_handle()
                torch.cuda.empty_cache()
            # warm-up outside capture: dynamo/inductor (re)compile, fused-op topology update + lazy capacity check
            res = self._warmup(static, nw)
            torch.cuda.synchronize()
            E_ = static.edge_index.shape[1]
            if E_ > edge_block._SHARED_POOL_MIN_EP:
                # large systems: free the warm-up's inner per-block graphs and the allocator cache before the
                # whole-call capture (else 3 copies of the per-layer transients; 64k atoms OOM on 184 GB)
                edge_block.release_inner_graphs(getattr(p.model.module.backbone, "_dynamis_fused", None) or [])
                torch.cuda.empty_cache()
            T = T[:1] + [time.perf_counter()]
            g, out, t_inst = self._capture(static)
            T.append(time.perf_counter())
        del old_graph
        torch.cuda.synchronize()
        T.append(time.perf_counter())
        # (re-)capture only, the sync above is already paid: a non-finite warm-up / first replay would be integrated
        # into the positions and only fail later (empty neighbour list) -> fail here
        bad = [k for k, v in res.items() if not bool(torch.isfinite(v).all())]
        if bad:
            raise FloatingPointError(f"GraphedPredict: non-finite {bad} at (re-)capture {self.ncapture} "
                                     f"(N = {static.pos.shape[0]}, E_cap = {static.edge_index.shape[1]})")
        self.timings = dict(nwarm=nw, warmup_ms=round((T[1] - T[0]) * 1e3, 2),
                            capture_ms=round((T[2] - T[1]) * 1e3 - t_inst, 2), instantiate_ms=round(t_inst, 2),
                            replay_ms=round((T[3] - T[2]) * 1e3, 2))
        self.graph, self.static, self.key, self.out = g, static, key, out
        self.ncapture += 1
        return res
