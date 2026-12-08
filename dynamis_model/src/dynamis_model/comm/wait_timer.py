"""Time spent in NCCL collectives on the GPU timeline, for speed-aware load balancing.

The exchanger's dev_sync wait counter only sees waits at halo pushes. A rank that is slow before a collective
(UMA's balance_channels all_reduce sits between the edge op and the push of every layer) makes the others wait
inside NCCL instead, and the push then finds everyone aligned. timed_all_reduce brackets the all_reduce (forward
and backward) with two one-thread kernels reading %globaltimer and accumulates the bracket into a device counter:
the bracket is the all_reduce's own duration plus the time spent waiting for the slowest rank. Graph-capturable;
read with stats() only at a rebalance.

Off unless enable(device) is called (Simulator does it when config.speed_balance is set, before any capture)."""
from typing import Optional, Tuple

import torch
import torch.distributed as dist

_enabled = False
_buf: Optional[torch.Tensor] = None  # int64 [3]: accumulated ns, number of brackets, start of the open bracket
_kernel = None                       # the triton kernel, built at the first enable()


def enable(device, on: bool = True) -> None:
    """Allocate the counter on `device` (before any CUDA-graph capture: the graphs keep its address). The counter
    is allocated once per process and never moved; a later call may only switch the timing on or off."""
    global _enabled, _buf, _kernel
    if on:
        dev = torch.empty(0, device=device).device      # "cuda" -> "cuda:<current>"
        if _buf is None:
            _buf = torch.zeros(3, dtype=torch.int64, device=dev)
            _kernel = _build_kernel()
        elif _buf.device != dev:
            raise RuntimeError(f"wait timer already allocated on {_buf.device}, cannot move it to {dev}")
    _enabled = on


def _build_kernel():
    import triton       # imported here: this module is imported by every UMA use, the kernel only when enabled
    import triton.language as tl

    @triton.jit
    def mark(buf, END: tl.constexpr):
        offs = tl.arange(0, 2)
        one = offs < 1
        t = tl.inline_asm_elementwise("mov.u64 $0, %globaltimer;", "=l,r", [offs], dtype=tl.int64, is_pure=False,
                                      pack=1)
        if END:
            t0 = tl.load(buf + 2 + offs, mask=one, other=0)
            tl.atomic_add(buf + offs, t - t0, mask=one)
            tl.atomic_add(buf + 1 + offs, tl.full([2], 1, tl.int64), mask=one)
        else:
            tl.store(buf + 2 + offs, t, mask=one)

    return mark


# Declared functional (autograd formulas need that): buf is only a side channel read by stats() outside any
# compiled region; the marks are kept in place by the data dependency x -> mark -> all_reduce -> mark.
@torch.library.custom_op("dynamis::wait_timer_mark", mutates_args=())
def _mark_op(x: torch.Tensor, buf: torch.Tensor, end: bool) -> torch.Tensor:
    """Pass x through (a copy: custom ops may not alias) after stamping the bracket start / adding its length.
    An opaque op, so torch.compile keeps it where it is instead of tracing the triton kernel."""
    _kernel[(1,)](buf, END=end, num_warps=1)
    return x.clone()


@_mark_op.register_fake
def _(x, buf, end):
    return torch.empty_like(x)


def _mark_setup(ctx, inputs, output):
    ctx.buf, ctx.end = inputs[1], inputs[2]


def _mark_backward(ctx, g):
    # backward runs the chain in reverse: the forward "end" opens the bracket around the backward all_reduce
    return _mark_op(g, ctx.buf, not ctx.end), None, None


_mark_op.register_autograd(_mark_backward, setup_context=_mark_setup)


def timed_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """Differentiable SUM all_reduce (torch.distributed.nn.functional.all_reduce), forward and backward
    bracketed by the wait timer when it is enabled."""
    import torch.distributed.nn.functional as dist_nn
    if not _enabled or x.device.type != "cuda" or _buf is None:
        return dist_nn.all_reduce(x, op=dist.ReduceOp.SUM)
    y = _mark_op(x, _buf, False)
    y = dist_nn.all_reduce(y, op=dist.ReduceOp.SUM)
    return _mark_op(y, _buf, True)


def timed_all_reduce_(x: torch.Tensor) -> torch.Tensor:
    """In-place SUM all_reduce without autograd (callers with an explicit backward: the lean UMA path), bracketed
    by the wait timer when it is enabled."""
    if not _enabled or x.device.type != "cuda" or _buf is None:
        dist.all_reduce(x)
        return x
    _kernel[(1,)](_buf, END=False, num_warps=1)
    dist.all_reduce(x)
    _kernel[(1,)](_buf, END=True, num_warps=1)
    return x


def stats() -> Tuple[int, int]:
    """(ns spent in timed collectives, number of them) since the last reset(); synchronises the device."""
    if _buf is None:
        return 0, 0
    torch.cuda.synchronize(_buf.device)
    v = _buf.tolist()
    return int(v[0]), int(v[1])


def copy_stats(out: torch.Tensor) -> None:
    """Asynchronously copy (ns, count) into out (int64 CUDA [2]); zeros when disabled. No host sync."""
    if _buf is None:
        out.zero_()
    else:
        out.copy_(_buf[:2])


def reset() -> None:
    if _buf is not None:
        _buf.zero_()
        torch.cuda.synchronize(_buf.device)
