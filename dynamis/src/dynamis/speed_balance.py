"""Speed-aware dynamic load balancing of the SFC partition.

GROMACS' dynamic load balancing (mdrun -dlb auto, domdec/dlb.cpp) applied to the per-rank weight shares of the
SFCPartitioner (rank capacities) instead of domain-cell sizes: a rank whose GPU is slower gets a smaller share of
the edges. The rules and their constants are GROMACS'; only the measurement is ours.

Measurement (per rank, no host sync during the steps): a CUDA event and a device snapshot of the wait counters at
the start of every step. A window is the steps between two repartitions minus the first skip_steps.
    busy(step) = step time - time spent waiting for peers (exchanger dev_sync + timed NCCL collectives)
    load       = sum of busy over the window - the largest one (GROMACS: removes a stall, e.g. a graph re-capture)
All ranks take a step in lockstep (they synchronise at every push), so the step time is common and a slow rank
shows as one that waits less.

Decision (SpeedBalancer.decide, the same on every rank from the gathered loads):
  off -> on   performance loss = sum(max load - mean load) / sum(step time) >= loss_on, checked at the
              first_check-th window and then every check_on_interval windows
  on          every window: c_i *= 1 - sc * imb_i, imb_i = (load_i - avg) / avg, sc = relax * min(1, max_change /
              max |relax * imb_i|) (one factor for all ranks: at most max_change per update); renormalised to mean
              1 with min_capacity <= c_i <= max_capacity (pinned ranks keep their value; avg = max load in the
              update after a rank was pinned)
  on -> off   every check_off_interval windows, if the running mean step time (0.9 / 0.1 exponential average,
              started at 0 as in GROMACS, so effectively from the 2nd check on) exceeds the step time measured
              just before turning on: back to equal capacities. If after that "off" is the faster one twice
              within forever_off_checks turn-on checks, it stays off.
mode "on" (mdrun -dlb yes) turns on at the first check and never off.
"""
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch


@dataclass
class SpeedBalanceConfig:
    mode: str = "auto"  # "auto" | "on"
    skip_steps: int = 3  # steps after a (re)partition left out of a window (graph capture, warm-up)
    loss_on: float = 0.02  # GROMACS DD_PERF_LOSS_DLB_ON
    first_check: int = 3  # GROMACS: first turn-on check at the 3rd repartitioning
    check_on_interval: int = 100  # windows, GROMACS c_checkTurnDlbOnInterval
    check_off_interval: int = 20  # windows, GROMACS c_checkTurnDlbOffInterval
    forever_off_checks: int = 10  # turn-on checks, GROMACS c_forceDlbOffNumCycles
    relax: float = 0.5  # GROMACS relax
    max_change: float = 0.10  # GROMACS GMX_DLB_MAX_BOX_SCALING / 100
    min_capacity: float = 0.8  # smallest capacity / mean, GROMACS -dds
    max_capacity: float = 1.25  # largest capacity / mean (memory headroom; not in GROMACS)


class SpeedBalancer:
    def __init__(self, config: SpeedBalanceConfig, world_size: int, device):
        assert config.mode in ("auto", "on"), config.mode
        self.cfg, self.W, self.device = config, world_size, device
        self.log: List[dict] = []  # one entry per decided window
        self.state = "off"  # "off" | "on" | "off_forever"
        self._k = 0  # steps since the last (re)partition
        self._rec = None  # (CUDA events, wait snapshots [n, 4]) of the current window
        self._windows = 0
        self._next_on_check = config.first_check - 1
        self._step_before = 0.0  # step time (s) of the window before turning on
        self._step_avg = 0.0  # running mean step time while on (never reset, as in GROMACS)
        self._turned_off = False
        self._last_slower: Optional[int] = None  # turn-on check at which "off was faster" was last seen
        self._checks = 0
        self._limited = False  # a rank was pinned at min / max capacity in the last update
        self._acc = [0.0, 0.0, 0.0]  # since the last switch: sums of max load, mean load, step time

    @property
    def active(self) -> bool:
        return self.W > 1 and self.state != "off_forever"

    # ------------------------------------------------------------------ measurement (this rank)
    def _record(self, i: int, exchanger) -> None:
        from dynamis_model.comm import wait_timer

        ev, snap = self._rec
        exchanger.copy_wait_stats(snap[i, :2])
        wait_timer.copy_stats(snap[i, 2:])
        ev[i].record()

    def begin_step(self, exchanger, window_steps: int) -> None:
        """Call before every step. window_steps: the expected window length (the rebalance interval); a longer
        window is cut short."""
        i = self._k - self.cfg.skip_steps
        self._k += 1
        if not self.active or exchanger is None or i < 0:
            return
        if i == 0:
            n = window_steps + 2
            if self._rec is None or len(self._rec[0]) < n:
                self._rec = ([torch.cuda.Event(enable_timing=True) for _ in range(n)],
                             torch.zeros(n, 4, dtype=torch.int64, device=self.device))
        if i < len(self._rec[0]) - 1:
            self._record(i, exchanger)

    def end_window(self, exchanger) -> Optional[Tuple[float, int, float]]:
        """Call before a repartition: (load s, steps, mean step time s) of this rank's window, or None if nothing
        was measured. Synchronises the device."""
        n = self._k - self.cfg.skip_steps  # measured steps
        self._k = 0
        if not self.active or exchanger is None or self._rec is None or n < 1:
            return None
        last = len(self._rec[0]) - 1
        if n < last:
            self._record(n, exchanger)  # end of the last step
        else:
            n = last - 1  # cut short: the last recorded mark ends the window
        torch.cuda.synchronize(self.device)
        ev, snap = self._rec
        wall = [ev[i].elapsed_time(ev[i + 1]) * 1e-3 for i in range(n)]
        sn = snap[: n + 1].cpu()
        wait = ((sn[1:, 0] - sn[:-1, 0]) + (sn[1:, 2] - sn[:-1, 2])).double() * 1e-9
        busy = [max(w - x, 0.0) for w, x in zip(wall, wait.tolist())]
        return sum(busy) - (max(busy) if n > 1 else 0.0), n, sum(wall) / n

    # ------------------------------------------------------------------ decision (identical on all ranks)
    def decide(self, loads: Sequence[float], steps: float, t_step: float, capacity: Sequence[float],
               step: int = 0) -> Optional[List[float]]:
        """loads: [W] window loads (s); steps, t_step: steps and mean step time (s) of the window (rank 0's, as
        GROMACS uses the main rank's); capacity: the partitioner's current capacities ([] = equal).
        Returns the new capacities, or None when they do not change."""
        cfg, W = self.cfg, self.W
        mean_l, max_l = sum(loads) / W, max(loads)
        self._acc = [self._acc[0] + max_l, self._acc[1] + mean_l, self._acc[2] + t_step * steps]
        loss = (self._acc[0] - self._acc[1]) / self._acc[2]
        cap = list(capacity) or [1.0] * W
        new, action, win = cap, "keep", self._windows
        if self.state == "on":
            self._step_avg = 0.9 * self._step_avg + 0.1 * t_step
            if (cfg.mode != "on" and win % cfg.check_off_interval == cfg.check_off_interval - 1
                    and self._step_avg > self._step_before):
                self.state, self._turned_off, action = "off", True, "turn_off"
                new, self._limited = [1.0] * W, False
                self._next_on_check = win + cfg.check_on_interval
                self._acc = [0.0, 0.0, 0.0]
        elif win >= self._next_on_check:  # off: turn-on check
            self._checks += 1
            self._next_on_check = win + cfg.check_on_interval
            if self._turned_off and t_step < self._step_avg:  # off is faster than on was
                if self._last_slower is not None and self._checks - self._last_slower < cfg.forever_off_checks:
                    self.state, action = "off_forever", "off_forever"
                else:
                    action = "off_faster"
                self._turned_off, self._last_slower = False, self._checks
            elif loss >= cfg.loss_on or cfg.mode == "on":
                self.state, action = "on", "turn_on"
                self._step_before = t_step
                cap, self._limited = [1.0] * W, False
                self._acc = [0.0, 0.0, 0.0]
        if self.state == "on":
            new = self._update(cap, loads)
            if action == "keep":
                action = "update"
        changed = new != list(capacity) and not (new == [1.0] * W and not capacity)
        self._windows += 1
        self.log.append(dict(
            step=step, steps=int(steps), load_ms=[x * 1e3 for x in loads], step_ms=t_step * 1e3,
            imbalance=max_l / mean_l - 1.0 if mean_l > 0 else 0.0, loss=loss, state=self.state, action=action,
            limited=self._limited, capacity=list(new), changed=changed))
        return list(new) if changed else None

    def _update(self, cap: List[float], loads: Sequence[float]) -> List[float]:
        """GROMACS set_dd_cell_sizes_dlb_root for one row of cells: relative capacities from the loads."""
        cfg, W = self.cfg, self.W
        avg = max(loads) if self._limited else sum(loads) / W
        if avg <= 0.0:  # nothing measured
            return list(cap)
        imb = [(x - avg) / avg for x in loads]
        change_max = max(abs(cfg.relax * x) for x in imb)
        sc = cfg.relax * (min(1.0, cfg.max_change / change_max) if change_max > 0 else 1.0)
        new = [c * (1.0 - sc * x) for c, x in zip(cap, imb)]
        pinned = [False] * W
        for _ in range(W + 1):  # GROMACS enforce_limits: pin, renormalise the rest, repeat until nothing changes
            free = [i for i in range(W) if not pinned[i]]
            if not free:  # every rank at a limit: keep the limits (the partitioner normalises the shares)
                break
            scale = (W - sum(new[i] for i in range(W) if pinned[i])) / sum(new[i] for i in free)
            more = False
            for i in free:
                new[i] *= scale
                if new[i] < cfg.min_capacity or new[i] > cfg.max_capacity:
                    new[i], pinned[i], more = min(max(new[i], cfg.min_capacity), cfg.max_capacity), True, True
            if not more:
                break
        self._limited = any(pinned)
        return new
