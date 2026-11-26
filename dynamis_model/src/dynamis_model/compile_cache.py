"""Persistent torch.compile / inductor cache for Dynamis, with cache-independent numerics.

Two inductor behaviours made the forces of a compiled UMA model depend on the process history:

* Autotuning by timing. Triton reductions (looped and persistent) have several candidate configs (XBLOCK / R0_BLOCK /
  num_warps). They differ in summation order, i.e. in the rounding, and inductor picks one by timing it on the first
  launch, then stores the pick as ``<hash>.best_config`` in the cache directory (also bundled into the ``fxgraph/``
  entry of the compiled graph). That file is keyed only by the kernel source (+ torch build), so whichever process
  first compiled a given kernel source -- any system size with the same power-of-two size hints, any earlier code
  version that generated the same kernel, any GPU load during the timing -- fixed the bits for every later process
  using that directory. Measured on UMA-s CH4/O2: a fresh dedicated cache and the shared ``~/.cache/dynamis/inductor``
  disagreed in ~10 persistent-reduction picks at 16k atoms (different forces); independent cold caches at 2k atoms
  gave 7 different force sets in 7 processes (max |dF| 3-5e-3 eV/A, |dE| up to 0.01 eV).
  Fix (configure_compile_cache -> det_ops.fixed_inductor_reduction_configs): inductor's reduction-config filter of its deterministic mode
  (``test_configs.force_filter_reduction_configs``) picks one config per reduction kernel by a fixed rule, so nothing
  that changes the summation order is timed; ``dynamic_scale_rblock`` (another, uncached, timing-based RBLOCK choice
  at the first launch) is off. Pointwise kernels are still autotuned (their config does not change the values: the
  compiled UMA graph has no atomics). The numbers no longer depend on what the cache holds; the cache only saves
  compile time. ``torch._inductor.config.deterministic`` itself is not usable for this: dynamo resets it after every
  compiled frame (convert_frame restores ``torch.use_deterministic_algorithms(prior)``, which also writes the inductor
  flag).
* Dynamic shapes. Graphs compiled for different node counts share one FX-graph key (they differ only in shape guards)
  but not their code (reduction configs come from the size hints of the first call): a 2k process could load a
  graph compiled for 16k. ``set_size_tag`` gives every node count its own FX-graph / AOTAutograd entries.

What lives in the cache directory (all keyed by content hashes; safe to share between concurrent processes):
``fxgraph/`` (compiled graphs), ``aotautograd/`` (joint fwd/bwd graphs), ``<2 chars>/`` (generated kernels and their
``.best_config``), ``triton/`` (compiled Triton binaries). Entries only apply to the same GPU model + torch / triton
build (both are in the keys); an empty directory works (the first compile of UMA-s takes ~1-2 min longer).

Directory, in this order:
  1. ``TORCHINDUCTOR_CACHE_DIR`` if already set (user / site setting wins, used as is) -- except when it equals
     torch's own default ``/tmp/torchinductor_<user>`` (inductor exports that on first use, e.g. while fairchem is
     imported), which counts as unset;
  2. ``DYNAMIS_COMPILE_CACHE_DIR``;
  3. default ``$XDG_CACHE_HOME/dynamis/inductor`` (``~/.cache/dynamis/inductor``): persistent across jobs / nodes
     that share the home file system.
``DYNAMIS_COMPILE_CACHE=0`` leaves torch's cache location and cache switches untouched (the fixed reduction configs
and the size tag still apply).
"""
import os

_DONE = [None]


def default_cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "dynamis", "inductor")


def _torch_default_dir() -> str:
    try:
        from torch._inductor.runtime.cache_dir_utils import default_cache_dir as tdd
        return os.path.abspath(tdd())
    except Exception:
        return ""


def configure_compile_cache() -> str | None:
    """Idempotent; call before the first torch.compile'd call (dynamis_model.nnp.uma does at import). Returns the
    cache dir in use (None when DYNAMIS_COMPILE_CACHE=0)."""
    if _DONE[0] is not None:
        return _DONE[0] or None
    import torch._inductor.config as ic
    from dynamis_model.nnp.det_ops import fixed_inductor_reduction_configs

    fixed_inductor_reduction_configs()   # process-wide, also on the default (non-deterministic) path
    if os.environ.get("DYNAMIS_COMPILE_CACHE", "1") == "0":
        _DONE[0] = ""
        return None
    d = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if d and os.path.abspath(d) == _torch_default_dir():
        # inductor's cache_dir() writes its /tmp default INTO the environment on first use (importing fairchem does
        # that) -> indistinguishable from "not set": replace it
        d = None
    if not d:
        d = os.environ.get("DYNAMIS_COMPILE_CACHE_DIR") or default_cache_dir()
        d = os.path.abspath(os.path.expanduser(d))
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = d   # read by inductor's cache_dir() on every use
    os.makedirs(d, exist_ok=True)
    # the caches that make a fresh process reuse the compiled artifacts (all torch defaults, but a user / site
    # TORCHINDUCTOR_* setting may have turned them off; TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 still wins)
    ic.autotune_local_cache = True
    ic.fx_graph_cache = True
    try:
        import torch._functorch.config as fc
        fc.enable_autograd_cache = True
    except (ImportError, AttributeError):
        pass
    _DONE[0] = d
    return d


try:
    from torch._inductor.custom_graph_pass import CustomGraphPass as _CGP
except ImportError:   # old torch: no size keying
    _CGP = object


class _SizeKeyPass(_CGP):
    """No-op post-grad pass whose uuid() carries the node count: inductor puts custom-pass uuids into the FX-graph
    and AOTAutograd cache keys (NOT into the Triton autotune key, which must stay size-independent: entries are
    looked up from compile workers too). Wraps a pass the user may have installed."""

    def __init__(self, inner=None):
        self.inner = inner
        self.tag = ""

    def __call__(self, graph):
        if self.inner is not None:
            self.inner(graph)

    def uuid(self):
        inner = self.inner.uuid() if self.inner is not None and hasattr(self.inner, "uuid") else None
        return ("dynamis-size-key", self.tag, inner)


_SIZE_PASS = [None]


def set_size_tag(n_nodes: int) -> None:
    """Key the FX-graph / AOTAutograd cache entries by the node count the model is compiled for.

    The model is compiled with dynamic shapes, but inductor generates code (reduction configs, persistent vs looped
    reductions, ...) from the size HINTS of the first call; entries compiled for different sizes share one FX-graph
    cache key and differ only in their shape guards (e.g. N <= 1998 vs N <= 16002). A lookup returns the first entry
    (sorted by file name) whose guards pass, so after a 16k run had populated the cache, a fresh 2k process loaded the
    16k-compiled graph (3.3e-4 force difference). With the node count in a no-op custom pass's uuid (part of both
    keys) every size gets its own entries. Only read when something compiles; rewritten only when N changes.
    Not via torch.compiler.config.cache_key_tag: that also enters the autotune key and is not seen by inductor's
    compile workers, so every process missed its own autotune entries and re-autotuned."""
    if _CGP is object:
        return
    import torch._inductor.config as ic
    p = _SIZE_PASS[0]
    if p is None or ic.post_grad_custom_pre_pass is not p:
        p = _SIZE_PASS[0] = _SizeKeyPass(ic.post_grad_custom_pre_pass)
        ic.post_grad_custom_pre_pass = p
    p.tag = f"n{int(n_nodes)}"
