"""Fuzzy goal programming for cost against emissions.

Follows the approach of Jaggi, Haq and Maheshwari (2020): optimise each goal alone,
build linear membership functions between the ideal and anti-ideal values, then
maximise achievement. "additive" maximises the sum of memberships, as they do.
"maxmin" maximises the smaller one (Zimmermann's operator) for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import pulp

from .instance import Instance
from .model import Solution, build, run, solve


@dataclass
class Payoff:
    cost_best: float
    cost_worst: float
    co2_best: float
    co2_worst: float


def payoff(ins: Instance) -> Payoff:
    """Ideal and anti-ideal values, lexicographic so that the anti-ideals are efficient."""
    tol = 1e-6
    c = solve(ins, "cost")
    c2 = solve(ins, "emissions", extra=lambda b: b.prob.addConstraint(b.cost <= c.cost * (1 + tol)))
    e = solve(ins, "emissions")
    e2 = solve(ins, "cost", extra=lambda b: b.prob.addConstraint(b.emissions <= e.emissions * (1 + tol)))
    return Payoff(c.cost, e2.cost, e.emissions, c2.emissions)


def memberships(s: Solution, p: Payoff) -> tuple[float, float]:
    return ((p.cost_worst - s.cost) / (p.cost_worst - p.cost_best),
            (p.co2_worst - s.emissions) / (p.co2_worst - p.co2_best))


def fuzzy_goal(ins: Instance, p: Payoff, operator: str = "additive") -> Solution:
    b = build(ins)
    m1, m2 = pulp.LpVariable("mu_cost", 0, 1), pulp.LpVariable("mu_co2", 0, 1)
    b.prob += b.cost + (p.cost_worst - p.cost_best) * m1 <= p.cost_worst
    b.prob += b.emissions + (p.co2_worst - p.co2_best) * m2 <= p.co2_worst
    b.prob.sense = pulp.LpMaximize
    if operator == "additive":
        b.prob.setObjective(m1 + m2)
    elif operator == "maxmin":
        lam = pulp.LpVariable("lam", 0, 1)
        b.prob += lam <= m1
        b.prob += lam <= m2
        b.prob.setObjective(lam + 1e-4 * (m1 + m2))   # small term avoids weakly efficient plans
    else:
        raise ValueError(operator)
    return run(b, ins)
