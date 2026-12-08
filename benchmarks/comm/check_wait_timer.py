"""wait_timer sanity check (NCCL time on the GPU timeline, comm/wait_timer.py):

    torchrun --standalone --nproc_per_node=2 benchmarks/comm/check_wait_timer.py

Rank 1 sleeps on its GPU before every all_reduce, so rank 0 must see about the sleep as NCCL time and rank 1 almost
none: eagerly (gradients equal to dist_nn.all_reduce) and inside torch.compile + a CUDA graph (as in UMA's compiled
balance_channels), and for the in-place variant used by the lean path."""
import os

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn

from dynamis_model.comm import wait_timer

SLEEP = 2_000_000   # cycles, ~1 ms
N = 10


def main():
    dist.init_process_group("nccl")
    r = dist.get_rank()
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    wait_timer.enable(dev)
    x = torch.randn(64, device=dev, requires_grad=True)

    def report(tag, extra=""):
        ns, n = wait_timer.stats()
        print(f"rank {r} {tag}: {ns / 1e6 / N:.3f} ms/step in {n / N:.0f} collectives/step{extra}", flush=True)

    def step():
        if r == 1:
            torch.cuda._sleep(SLEEP)
        y = wait_timer.timed_all_reduce(x * (r + 1))
        (y * y).sum().backward()

    for _ in range(3):
        step()
    x.grad = None
    wait_timer.reset()
    for _ in range(N):
        step()
    g_t = x.grad.clone()
    x.grad = None
    y = dist_nn.all_reduce(x * (r + 1))
    (y * y).sum().backward()
    report("eager", f", grad match {torch.allclose(g_t / N, x.grad)}")

    wait_timer.reset()
    for _ in range(N):
        if r == 1:
            torch.cuda._sleep(SLEEP)
        wait_timer.timed_all_reduce_(torch.ones(8, device=dev))
    report("in-place")

    red = torch.compile(lambda t: wait_timer.timed_all_reduce(t * (r + 1)))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        x2 = torch.randn(64, device=dev, requires_grad=True)

        def gstep():
            if r == 1:
                torch.cuda._sleep(SLEEP)
            y = red(x2)
            return torch.autograd.grad((y * y).sum(), x2)[0]

        for _ in range(3):
            gstep()
        s.synchronize()
        with torch.cuda.graph(g):
            gstep()
    wait_timer.reset()
    for _ in range(N):
        g.replay()
    report("compiled + graph")
    del g
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
