"""Graph breaks for communication steps under CUDA-graph capture.

A communication step whose correctness depends on live host state (e.g. GPUDirectExchanger's host-side generation
counter) must not be frozen into a captured graph. Callers that capture a model call as a sequence of graphs install
a handler with ``graph_break_handler(handler)``; while it is installed and the current stream is capturing, every
``run_eager(fn, x)`` hands the step to ``handler(fn, x)``, which ends the current graph segment, runs ``fn`` eagerly
and starts the next segment (and runs ``fn`` again between the segments on every replay). Without a handler, or
outside a capture, ``run_eager`` is simply ``fn(x)``.
"""
import contextlib

import torch

_HANDLER = [None]


@contextlib.contextmanager
def graph_break_handler(handler):
    """Install ``handler(fn, x) -> result`` for the duration of a capture (one at a time)."""
    if _HANDLER[0] is not None:
        raise RuntimeError("a graph-break handler is already installed")
    _HANDLER[0] = handler
    try:
        yield
    finally:
        _HANDLER[0] = None


@torch.compiler.disable
def run_eager(fn, x):
    """``fn(x)``, or a graph break through the installed handler while the current stream is capturing."""
    handler = _HANDLER[0]
    if handler is not None and torch.cuda.is_current_stream_capturing():
        return handler(fn, x)
    return fn(x)
