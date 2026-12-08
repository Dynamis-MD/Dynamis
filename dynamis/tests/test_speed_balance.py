"""Speed-aware load balancing controller (dynamis/speed_balance.py, GROMACS-style DLB) on synthetic loads: the
decision only (SpeedBalancer.decide), with a model of the ranks in place of the measurement."""
import pytest

from dynamis.speed_balance import SpeedBalanceConfig, SpeedBalancer

W, STEPS = 4, 17


def _run(ranks, windows, **cfg_kw):
    """ranks(capacity) -> (per-rank busy s per step, step s). Returns (balancer, final capacities, switches)."""
    sb = SpeedBalancer(SpeedBalanceConfig(**cfg_kw), W, "cpu")
    cap = []
    for w in range(windows):
        if not sb.active:
            break
        loads, t = ranks(cap or [1.0] * W)
        new = sb.decide([x * (STEPS - 1) for x in loads], STEPS, t, cap, step=w * 20)
        if new is not None:
            cap = new
    return sb, cap, [(i, e["action"]) for i, e in enumerate(sb.log) if e["action"] not in ("keep", "update")]


def test_proportional_slow_rank_converges():
    speed = [1.0, 1.0, 1.0, 0.92]

    def ranks(cap):
        return [c / s * 0.1 for c, s in zip(cap, speed)], max(c / s for c, s in zip(cap, speed)) * 0.1

    sb, cap, ev = _run(ranks, 30)
    assert ev == [(2, "turn_on")]  # first check at the 3rd window (GROMACS)
    assert sb.state == "on"
    loads, _ = ranks(cap)
    assert max(loads) / (sum(loads) / W) - 1.0 < 2e-3
    assert abs(sum(cap) / W - 1.0) < 1e-9


def test_balanced_stays_off():
    sb, cap, ev = _run(lambda cap: ([0.1 * c for c in cap], 0.11), 30)
    assert ev == [] and sb.state == "off" and cap == []


def test_step_change_is_bounded():
    _, cap, _ = _run(lambda cap: ([0.1, 0.1, 0.1, 0.3], 0.31), 3)
    assert min(cap) == pytest.approx(0.9)  # at most 10 % per update (GMX_DLB_MAX_BOX_SCALING)


def _hurting(cap):
    """rank 3 has a fixed cost and gains nothing from less work; any non-uniform split makes the step 5 % slower"""
    loads = [c * 0.1 for c in cap[:3]] + [0.11]
    t = max(loads) + 0.01
    return loads, t * (1.05 if max(cap) - min(cap) > 1e-9 else 1.0)


def test_turns_off_when_degrading():
    sb, cap, ev = _run(_hurting, 60)
    assert ev[0] == (2, "turn_on") and ev[1][1] == "turn_off"
    assert sb.state == "off" and cap == [1.0] * W


def test_off_forever_after_repeated_slowdowns():
    sb, _, ev = _run(_hurting, 200, check_on_interval=5)
    assert [a for _, a in ev].count("turn_off") == 2 and ev[-1][1] == "off_forever"
    assert sb.state == "off_forever" and not sb.active


def test_min_capacity_pins_and_flags_limited():
    sb, cap, _ = _run(lambda cap: ([0.1 * c for c in cap[:3]] + [0.5 * cap[3]], 0.5 * cap[3]), 40)
    assert min(cap) == pytest.approx(0.8)  # -dds floor
    assert sb._limited


def test_mode_on_turns_on_without_loss():
    sb, _, ev = _run(lambda cap: ([0.1 * c for c in cap], 0.11), 5, mode="on")
    assert ev == [(2, "turn_on")] and sb.state == "on"


@pytest.mark.parametrize("speed", [[1.0, 1.0, 0.5, 0.5], [1.0, 0.45, 1.0, 0.45]])
def test_all_ranks_at_a_limit(speed):
    """Half the ranks 2x slower: every capacity ends at a limit (no free rank left to renormalise)."""
    def ranks(cap):
        return [c / s * 0.1 for c, s in zip(cap, speed)], max(c / s for c, s in zip(cap, speed)) * 0.1

    sb, cap, _ = _run(ranks, 30, mode="on")
    cfg = sb.cfg
    assert all(cfg.min_capacity - 1e-12 <= c <= cfg.max_capacity + 1e-12 for c in cap)
    assert all(c == pytest.approx(cfg.max_capacity if s == 1.0 else cfg.min_capacity) for c, s in zip(cap, speed))


def test_zero_loads_change_nothing():
    sb, cap, _ = _run(lambda cap: ([0.0] * W, 0.1), 5, mode="on")
    assert cap == [] and sb.state == "on"
