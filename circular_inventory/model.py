"""MILP for multi-period procurement, recovery and inventory planning.

Core: economic lot-sizing with remanufacturing and separate set-ups (ELSRs),
natural formulation as in Retel Helmrich et al. (2014). Added here: recovery
yield, disposal, lost sales, capacities and an emissions expression.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd
import pulp

from .instance import Instance


@dataclass
class Solution:
    status: str
    objective: float
    cost: float
    emissions: float
    plan: pd.DataFrame
    breakdown: dict[str, float]


@dataclass
class Built:
    """A PuLP problem with its expressions, before an objective is chosen."""

    prob: pulp.LpProblem
    v: dict[str, list]
    terms: dict[str, pulp.LpAffineExpression]
    cost: pulp.LpAffineExpression
    emissions: pulp.LpAffineExpression


def build(ins: Instance, relax: bool = False, recovery: bool = True) -> Built:
    T = range(ins.T)
    prob = pulp.LpProblem("circular_lot_sizing", pulp.LpMinimize)

    def cont(name, ub=None):
        return [pulp.LpVariable(f"{name}_{t}", 0, ub) for t in T]

    def binary(name):
        cat = "Continuous" if relax else "Binary"
        return [pulp.LpVariable(f"{name}_{t}", 0, 1, cat) for t in T]

    finite = lambda x: None if x == float("inf") else x
    P, R = cont("fresh"), cont("recover")
    I = cont("stock", finite(ins.storage_capacity))
    J = cont("returns_stock")
    W = cont("dispose", None if ins.allow_disposal else 0)
    S = cont("short", None if ins.allow_shortage else 0)
    y, z = binary("order"), binary("run")

    for t in T:
        rest = float(ins.demand[t:].sum())          # demand still to be met
        prob += I[t] == (I[t-1] if t else 0) + P[t] + ins.recovery_yield * R[t] - ins.demand[t] + S[t]
        prob += J[t] == (J[t-1] if t else 0) + ins.returns[t] - R[t] - W[t]
        # Big-M is the smallest safe bound: never make more than remaining demand.
        prob += P[t] <= min(rest, ins.fresh_capacity) * y[t]
        prob += R[t] <= min(rest / ins.recovery_yield, ins.recovery_capacity) * z[t]
        prob += S[t] <= ins.demand[t]
        if not recovery:
            prob += R[t] == 0
    if ins.allow_disposal:
        prob += J[ins.T - 1] == 0   # leftover returns must be paid for, not left in stock

    s = pulp.lpSum
    terms = {
        "fresh_purchase": ins.fresh_cost * s(P),
        "fresh_setup": ins.fresh_setup * s(y),
        "recovery_processing": ins.recovery_cost * s(R),
        "recovery_setup": ins.recovery_setup * s(z),
        "holding": ins.hold_serviceable * s(I) + ins.hold_returns * s(J),
        "disposal": ins.disposal_cost * s(W),
        "shortage": ins.shortage_cost * s(S),
    }
    emissions = ins.co2_fresh * s(P) + ins.co2_recovery * s(R) + ins.co2_disposal * s(W)
    return Built(prob, dict(fresh=P, recovered_input=R, stock=I, returns_stock=J, disposed=W,
                            shortage=S, order=y, run=z), terms, s(terms.values()), emissions)


def run(b: Built, ins: Instance, gap: float = 0.0, time_limit: int = 120) -> Solution:
    b.prob.solve(pulp.PULP_CBC_CMD(msg=0, gapRel=gap, timeLimit=time_limit))
    status = pulp.LpStatus[b.prob.status]
    if status != "Optimal":
        raise RuntimeError(f"solver returned {status}")
    if b.prob.sol_status != pulp.LpSolutionOptimal:
        raise RuntimeError("time limit reached before optimality was proved")
    val = lambda e: float(pulp.value(e) or 0.0)
    plan = pd.DataFrame({k: [val(x) for x in xs] for k, xs in b.v.items()})
    plan.insert(0, "period", range(1, ins.T + 1))
    plan.insert(1, "demand", ins.demand)
    plan.insert(2, "returns", ins.returns)
    plan["recovered_usable"] = ins.recovery_yield * plan["recovered_input"]
    return Solution(status, val(b.prob.objective), val(b.cost), val(b.emissions), plan.round(4),
                    {k: val(e) for k, e in b.terms.items()})


def solve(ins: Instance, objective: str = "cost", relax: bool = False, recovery: bool = True,
          extra: Callable[[Built], None] | None = None, **kw) -> Solution:
    """Minimise "cost" or "emissions"; `extra` may add constraints to the built model."""
    b = build(ins, relax=relax, recovery=recovery)
    if extra:
        extra(b)
    b.prob.setObjective({"cost": b.cost, "emissions": b.emissions}[objective])
    return run(b, ins, **kw)
