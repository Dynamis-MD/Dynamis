"""Deterministic replacements for fp32 scatters (CUDA atomics in eager and in inductor's code) of the UMA stock path.
Used by UMAModel(deterministic=True) (a debug option; the default uses only DEFAULT_DET_ITEMS, which need none of
the ops below).

pos_diff(pos, src, tgt) = pos[src] - pos[tgt]   [E, 3]
    Forward bitwise equal to the plain indexing expression. Backward dpos = scatter(+g at src, -g at tgt) is done
    with aten index_put_(accumulate=True) under torch's deterministic mode (sort-based, fixed order) instead of
    inductor's atomic_add scatter: the plain expression made the FORCES of a compiled UMA model non-reproducible
    (~1e-4 rel, call to call: the per-edge gradients are large and cancel in the per-atom sum).
    Custom op (opaque to dynamo/inductor) -> works under torch.compile(fullgraph) and inside CUDA-graph capture.

index_add_det(base, idx, src) = base.index_add(0, idx, src)   [N, ...]
    Same values up to fp32 summation order, accumulated in a fixed (sorted) order. Backward: grad_base = g,
    grad_src = g[idx] (a gather: no atomics).

patch_gate_activations(root)
    GateActivation's gate expansion without index_select (whose backward is an atomic index_add over the m components).

patch_execution_backend(root)
    fairchem's umas_fast_gpu backend with its four node scatters (edge-degree embedding, message aggregation of the
    plain and the fused edgewise path, the node gradient of the fused conv1 gather) through index_add_det.

fixed_inductor_reduction_configs() / fixed_inductor_reduction_configs_patch()
    inductor picks one config per reduction kernel by a fixed rule instead of by timing (process to process):
    process-wide setter / a torch._inductor.config.patch context (what UMAModel(deterministic=True) uses).

DET_ITEMS / DEFAULT_DET_ITEMS / FUSED_DET_ITEMS / ALL_DET_ITEMS
    The determinism items of UMAModel: ALL with deterministic=True (bitwise reproducible, W = 1, also across
    processes), DEFAULT otherwise (only the free ones); FUSED is added with fused=True. See docs/uma_stock_changes.md for the cost of each.
"""
import torch


@torch.library.custom_op("dynamis::pos_diff", mutates_args=())
def pos_diff(pos: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return pos.index_select(0, src) - pos.index_select(0, tgt)


@pos_diff.register_fake
def _(pos, src, tgt):
    return pos.new_empty(src.shape[0], pos.shape[1])


def _index_put_acc_det(out: torch.Tensor, idx: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    """out[idx] += val in place, rows accumulated in a fixed order: aten's sort-based index_put_ (the one torch's
    deterministic mode selects; the default CUDA kernel uses fp32 atomics)."""
    prev, prev_warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        out.index_put_((idx,), val, accumulate=True)
    finally:
        torch.use_deterministic_algorithms(prev, warn_only=prev_warn)
    return out


@torch.library.custom_op("dynamis::pos_diff_bwd", mutates_args=())
def pos_diff_bwd(g: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor, n: int) -> torch.Tensor:
    return _index_put_acc_det(g.new_zeros(n, g.shape[1]), torch.cat((src, tgt)), torch.cat((g, -g)))


@pos_diff_bwd.register_fake
def _(g, src, tgt, n):
    return g.new_empty(n, g.shape[1])


def _setup(ctx, inputs, output):
    pos, src, tgt = inputs
    ctx.save_for_backward(src, tgt)
    ctx.n = pos.shape[0]


def _bwd(ctx, g):
    src, tgt = ctx.saved_tensors
    return pos_diff_bwd(g.contiguous(), src, tgt, ctx.n), None, None


pos_diff.register_autograd(_bwd, setup_context=_setup)


# ------------------------------------------------------------------------------------------ index_add
@torch.library.custom_op("dynamis::index_add_det", mutates_args=())
def index_add_det(base: torch.Tensor, idx: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    return _index_put_acc_det(base.clone(memory_format=torch.contiguous_format), idx, src.to(base.dtype))


@index_add_det.register_fake
def _(base, idx, src):
    return torch.empty_like(base, memory_format=torch.contiguous_format)


def _ia_setup(ctx, inputs, output):
    base, idx, src = inputs
    ctx.save_for_backward(idx)
    ctx.src_dtype = src.dtype


def _ia_bwd(ctx, g):
    (idx,) = ctx.saved_tensors
    return g, None, g.index_select(0, idx).to(ctx.src_dtype)


index_add_det.register_autograd(_ia_bwd, setup_context=_ia_setup)


# ------------------------------------------------------------------------------------------ GateActivation
def _gate_forward_det(self, gating_scalars, input_tensors):
    """fairchem GateActivation.forward with the gate expansion written as expand + cat of runs of equal indices
    instead of index_select(dim=1, expand_index): same values; the backward is then a plain (deterministic) sum
    instead of an index_add over the 8 m-components (fp32 atomics in eager and in inductor's atomic_add)."""
    g = self.gate_act(gating_scalars).view(gating_scalars.shape[0], self.lmax, self.num_channels)
    g = torch.cat([g.narrow(1, i, 1).expand(-1, n, -1) for i, n in self._det_runs], dim=1)
    s, v = input_tensors.split((1, input_tensors.shape[1] - 1), 1)
    return torch.cat((self.scalar_act(s), v * g), dim=1)


def patch_gate_activations(root: torch.nn.Module) -> int:
    """patch every fairchem GateActivation under root (both layouts: l-major in the atom-wise FFN, m-major
    expand_index [0,1,0,1,0,1,1,1] in the edge-wise SO(2) gate); returns the count"""
    import types
    n = 0
    for m in root.modules():
        if type(m).__name__ != "GateActivation" or getattr(m, "_det_runs", None) is not None:
            continue
        idx = m.expand_index.tolist()
        runs = []
        for i in idx:
            if runs and runs[-1][0] == i:
                runs[-1][1] += 1
            else:
                runs.append([i, 1])
        m._det_runs = [tuple(r) for r in runs]
        m.forward = types.MethodType(_gate_forward_det, m)
        n += 1
    return n


# ------------------------------------------------------------------------------------------ execution backend
_DET_BACKEND = {}


def _det_fast_gpu_backend_cls():
    """UMASFastGPUBackend with every fp32 node scatter through index_add_det; the bodies are fairchem 2.22's with
    index_add(_) replaced (same Triton kernels, same values up to summation order)."""
    if "cls" in _DET_BACKEND:
        return _DET_BACKEND["cls"]
    from fairchem.core.models.uma.nn import execution_backends as eb
    from fairchem.core.models.uma.triton import (
        UMASFastGPUPermuteWignerInvEdgeToNode,
        wigner_inv_conv2_fused_op,
    )
    from fairchem.core.models.uma.triton.fused_wigner import WignerConv1FusedFunction

    class _DetWignerConv1FusedFunction(WignerConv1FusedFunction):
        @staticmethod
        def backward(ctx, gm0, gm1, gm2):
            edge_index, wigner_flat, radial, x_full = ctx.saved_tensors
            N, C = ctx.N, ctx.C
            E = edge_index.shape[1]
            dev, dt = x_full.device, x_full.dtype
            grad_edge = torch.empty((E, 9, 2 * C), device=dev, dtype=dt)
            gwig = torch.zeros((E, 81), device=dev, dtype=dt)
            grad_rad = torch.empty((E, 12 * C), device=dev, dtype=dt)
            torch.ops.fairchem._kernel_wigner_conv1_fused_bwd(
                gm0.contiguous(), gm1.contiguous(), gm2.contiguous(), wigner_flat, radial, x_full, edge_index,
                grad_edge, gwig, grad_rad, C)
            gxf = x_full.new_zeros(N, 9 * C)
            gxf = index_add_det(gxf, edge_index[0], grad_edge[:, :, :C].reshape(E, 9 * C))
            gxf = index_add_det(gxf, edge_index[1], grad_edge[:, :, C:].reshape(E, 9 * C))
            return gxf.view(N, 9, C), None, gwig, grad_rad, None

    class DetUMASFastGPUBackend(eb.UMASFastGPUBackend):
        @staticmethod
        def permute_wigner_inv_edge_to_node(x_message, wigner_inv, scatter_target, num_nodes):
            x_rotated = UMASFastGPUPermuteWignerInvEdgeToNode.apply(x_message, wigner_inv)
            zeros = x_rotated.new_zeros((num_nodes,) + x_rotated.shape[1:])
            return index_add_det(zeros, scatter_target, x_rotated)

        @staticmethod
        def edge_degree_scatter(x, radial_output, wigner_inv, scatter_target, m_0_num_coefficients, sphere_channels,
                                rescale_factor):
            radial = radial_output.reshape(-1, m_0_num_coefficients, sphere_channels)
            wigner_inv_m0 = wigner_inv[:, :, eb._M0_COL_INDICES_L_ORDER]
            x_edge_embedding = torch.bmm(wigner_inv_m0, radial).to(x.dtype)
            return index_add_det(x, scatter_target, x_edge_embedding / rescale_factor)

        @staticmethod
        def fused_node_to_edge_conv1_pack(x_full, edge_index, wigner, radial, sphere_channels):
            wigner_flat = wigner.reshape(edge_index.shape[1], -1)
            return _DetWignerConv1FusedFunction.apply(x_full, edge_index, wigner_flat, radial, sphere_channels)

        @staticmethod
        def fused_conv2_inv_edge_to_node(g0, g1, g2, wigner_inv_envelope, scatter_target, num_nodes, sphere_channels):
            x_rotated = wigner_inv_conv2_fused_op(g0, g1, g2, wigner_inv_envelope, sphere_channels)
            zeros = x_rotated.new_zeros((num_nodes,) + x_rotated.shape[1:])
            return index_add_det(zeros, scatter_target, x_rotated)

    _DET_BACKEND["cls"] = DetUMASFastGPUBackend
    return DetUMASFastGPUBackend


def patch_execution_backend(root: torch.nn.Module) -> int:
    """Swap fairchem's umas_fast_gpu backend object (shared by the backbone, the edge-degree embedding and every
    Edgewise module) for the deterministic subclass. Other backends (general / umas_fast_pytorch: CPU, other
    models) are left as they are. Returns the number of modules switched."""
    try:
        from fairchem.core.models.uma.nn.execution_backends import UMASFastGPUBackend
    except ImportError:
        return 0
    n = 0
    det = None
    for m in root.modules():
        if type(m.__dict__.get("backend")) is UMASFastGPUBackend:
            det = det or _det_fast_gpu_backend_cls()()
            m.backend = det
            n += 1
    return n


# ------------------------------------------------------------------------------------------ items
# gamma0      fixed Wigner roll angle gamma = 0 (DistributedESCNMDBackbone._get_rotmat_and_wigner)
# pos_diff    edge vectors through dynamis::pos_diff (sorted backward instead of an atomic scatter)
# gate        GateActivation gate expansion without index_select (patch_gate_activations, both layouts)
# fixed_sums  balance_channels column sum + element-reference sum in a fixed order (single system)
# backend     umas_fast_gpu backend subclass with index_add_det (patch_execution_backend)
# inductor    fixed inductor reduction configs (fixed_inductor_reduction_configs_patch) while compiling
DET_ITEMS = ("gamma0", "pos_diff", "gate", "fixed_sums", "backend", "inductor")
ALL_DET_ITEMS = frozenset(DET_ITEMS)
DEFAULT_DET_ITEMS = frozenset({"gamma0", "fixed_sums"})   # free (measured <= ~1 %) and physics-neutral
# added on UMAModel(fused=True) (whatever `deterministic`): the fused edge kernels are atomic-free, these two remove the
# fp32 atomics left in its non-fused parts -> fused calls / CUDA-graph replays stay bitwise repeatable (the goldens)
FUSED_DET_ITEMS = frozenset({"pos_diff", "gate"})


# ------------------------------------------------------------------------------------------ inductor
_REDUCTION_CONFIG_FLAGS = {"test_configs.force_filter_reduction_configs": True, "dynamic_scale_rblock": False}


def fixed_inductor_reduction_configs_patch():
    """The settings of fixed_inductor_reduction_configs as a ``torch._inductor.config.patch`` context (no process-wide
    side effect). Both flags are baked into each kernel's inductor_meta at codegen time, so the context only has to
    cover the compiling calls; they are part of the FX-graph cache key."""
    import torch._inductor.config as ic
    flags = {k: v for k, v in _REDUCTION_CONFIG_FLAGS.items()
             if hasattr(getattr(ic, k.split(".")[0], None) if "." in k else ic, k.split(".")[-1])}
    return ic.patch(flags)


def fixed_inductor_reduction_configs() -> None:
    """Make torch.compile'd numerics independent of autotuning: one config per reduction kernel by a fixed rule.

    Triton reductions (looped and persistent) have several candidate configs (XBLOCK / R0_BLOCK / num_warps) that
    differ in summation order, i.e. in the rounding. Inductor times them on the first launch and stores the pick
    (``<hash>.best_config``, keyed by the kernel source) in its cache: the forces then depend on GPU load during the
    timing and on which process first compiled the kernel. Measured on the UMA-s stock path (CH4/O2 2k, W = 1, three
    cold caches): three different results, |dE| up to 2.6e-3 eV. Inductor's deterministic mode filters the
    candidates to one (``test_configs.force_filter_reduction_configs``); that flag is set directly because
    ``torch._inductor.config.deterministic`` is reset after every compiled frame (dynamo restores
    ``torch.use_deterministic_algorithms(prior)``). ``dynamic_scale_rblock`` (an uncached timing-based RBLOCK choice
    at the first launch) is turned off. Pointwise kernels are still autotuned: without atomics their config does not
    change the values. Process-wide inductor settings; idempotent; call before the first compiled call.
    Called process-wide by compile_cache.configure_compile_cache() (at import of dynamis_model.nnp.uma: the persistent
    compile cache must not hold timing-dependent picks), so it applies to every UMAModel, not only deterministic=True;
    UMAModel(deterministic=True) also enters the scoped fixed_inductor_reduction_configs_patch() while compiling."""
    import torch._inductor.config as ic
    tc = getattr(ic, "test_configs", None)
    if hasattr(tc, "force_filter_reduction_configs"):
        tc.force_filter_reduction_configs = True
    if hasattr(ic, "dynamic_scale_rblock"):
        ic.dynamic_scale_rblock = False
