import numpy as np
import pytest

from circular_inventory import Instance, solve
from circular_inventory.fuzzy import fuzzy_goal, memberships, payoff
from circular_inventory.instance import random_case, rh_benchmark
from circular_inventory.wagner_whitin import wagner_whitin


@pytest.mark.parametrize("seed", range(8))
def test_matches_wagner_whitin_without_recovery(seed):
    d = np.random.default_rng(seed).integers(0, 200, 12)
    ins = Instance(d, np.zeros(12), fresh_cost=10, fresh_setup=400, hold_serviceable=2, allow_shortage=False)
    assert solve(ins, recovery=False).cost == pytest.approx(wagner_whitin(d, 400, 10, 2), rel=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_material_balances_and_limits(seed):
    ins = random_case(seed)
    s = solve(ins)
    p = s.plan
    stock = np.cumsum(p.fresh + p.recovered_usable + p.shortage - p.demand)
    returns = np.cumsum(p.returns - p.recovered_input - p.disposed)
    assert np.allclose(stock, p.stock, atol=1e-2)
    assert np.allclose(returns, p.returns_stock, atol=1e-2)
    assert p.stock.max() <= ins.storage_capacity + 1e-3
    assert p.fresh.max() <= ins.fresh_capacity + 1e-3
    assert (p.fresh[p.order < .5].abs() < 1e-3).all()
    assert sum(s.breakdown.values()) == pytest.approx(s.cost)


def test_hand_solvable_case():
    # One period: 80 kg needed, 100 kg returned, yield 0.8. Process all: 100*5 + 50 = 550.
    ins = Instance([80], [100], fresh_cost=100, recovery_cost=5, fresh_setup=50, recovery_setup=50)
    assert solve(ins).cost == pytest.approx(550)


def test_orderings():
    ins = random_case(3)
    full = solve(ins).cost
    assert solve(ins, relax=True).cost <= full + 1e-6
    assert full <= solve(ins, recovery=False).cost + 1e-6


def test_recovery_stops_above_breakeven():
    ins = random_case(1)
    above = ins.recovery_yield * ins.fresh_cost + ins.disposal_cost + 10
    assert solve(ins.with_(recovery_cost=above)).plan.recovered_input.sum() == pytest.approx(0, abs=1e-3)


def test_maxmin_is_at_least_as_balanced_as_additive():
    ins = random_case(2).with_(recovery_cost=80, allow_shortage=False)
    p = payoff(ins)
    worst = {op: min(memberships(fuzzy_goal(ins, p, op), p)) for op in ("additive", "maxmin")}
    assert worst["maxmin"] >= worst["additive"] - 1e-3


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        Instance([1, 2], [1])
    with pytest.raises(ValueError):
        Instance([1], [1], recovery_yield=0)


def test_benchmark_generator_shape():
    i = rh_benchmark(50, 125, 25, 0)
    assert i.T == 25 and not i.allow_disposal and i.demand.min() >= 0


def test_emissions_goal_serves_all_demand_when_shortage_is_off():
    ins = random_case(4).with_(allow_shortage=False)
    p = solve(ins, "emissions").plan
    assert p.shortage.sum() == 0
    assert p.fresh.sum() + p.recovered_usable.sum() >= ins.demand.sum() - 1e-2
