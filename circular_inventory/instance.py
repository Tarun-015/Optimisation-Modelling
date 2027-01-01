"""Problem data: the synthetic case study and the published benchmark generator."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Instance:
    """One planning problem. Quantities in kg, money in INR, emissions in kg CO2e."""

    demand: np.ndarray
    returns: np.ndarray
    fresh_cost: float = 100.0         # per kg bought
    recovery_cost: float = 55.0       # per kg of returns processed (not per usable kg)
    fresh_setup: float = 6000.0       # per purchase order
    recovery_setup: float = 4000.0    # per recovery run
    hold_serviceable: float = 3.0     # per kg per period
    hold_returns: float = 1.0         # per kg per period
    disposal_cost: float = 5.0        # per kg of returns discarded unprocessed
    shortage_cost: float = 400.0      # per kg of lost sales
    recovery_yield: float = 0.80      # usable kg per kg processed
    fresh_capacity: float = np.inf
    recovery_capacity: float = np.inf
    storage_capacity: float = np.inf
    co2_fresh: float = 2.5
    co2_recovery: float = 0.8
    co2_disposal: float = 0.5
    allow_disposal: bool = True
    allow_shortage: bool = True

    def __post_init__(self):
        d, r = np.asarray(self.demand, float), np.asarray(self.returns, float)
        if d.ndim != 1 or d.shape != r.shape:
            raise ValueError("demand and returns must be 1-D and of equal length")
        if (d < 0).any() or (r < 0).any():
            raise ValueError("demand and returns must be non-negative")
        if not 0 < self.recovery_yield <= 1:
            raise ValueError("recovery_yield must lie in (0, 1]")
        object.__setattr__(self, "demand", d)
        object.__setattr__(self, "returns", r)

    @property
    def T(self) -> int:
        return len(self.demand)

    def with_(self, **changes) -> "Instance":
        return replace(self, **changes)


CASE_CAPACITIES = dict(fresh_capacity=1200.0, recovery_capacity=450.0, storage_capacity=1000.0)


def load_case(path: str | Path) -> Instance:
    """Synthetic 12-month case. Every number is an assumption; see README."""
    df = pd.read_csv(path)
    return Instance(df["demand_kg"].to_numpy(), df["returns_kg"].to_numpy(), **CASE_CAPACITIES)


def random_case(seed: int, T: int = 12) -> Instance:
    """Random demand/return paths around the case's level, for robustness checks."""
    rng = np.random.default_rng(seed)
    demand = np.clip(rng.normal(500, 100, T), 0, None).round()
    returns = np.clip(rng.normal(250, 75, T), 0, None).round()
    return Instance(demand, returns, **CASE_CAPACITIES)


def rh_benchmark(return_mean: float, setup: float, T: int, seed: int) -> Instance:
    """Instance drawn from the scheme of Retel Helmrich et al. (2014).

    Demand N(100, 50), returns N(m, m/2), negatives set to zero, equal set-up costs,
    unit holding costs of 1, zero unit production costs, no disposal and no shortage.
    These are fresh draws from the published distribution, not the authors' files.
    """
    rng = np.random.default_rng(seed)
    return Instance(
        demand=np.clip(rng.normal(100, 50, T), 0, None).round(),
        returns=np.clip(rng.normal(return_mean, return_mean / 2, T), 0, None).round(),
        fresh_cost=0, recovery_cost=0, fresh_setup=setup, recovery_setup=setup,
        hold_serviceable=1, hold_returns=1, disposal_cost=0, recovery_yield=1,
        allow_disposal=False, allow_shortage=False,
    )
