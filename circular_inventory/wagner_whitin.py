"""Wagner-Whitin dynamic programme: an independent check on the MILP without returns."""
import numpy as np


def wagner_whitin(demand, setup: float, unit: float, hold: float) -> float:
    d = np.asarray(demand, float)
    best = [0.0]                                  # best[j]: cheapest cover of periods 0..j-1
    for j in range(1, len(d) + 1):
        options = []
        for i in range(j):                        # last order placed in i covers i..j-1
            q = d[i:j]
            carry = hold * float((np.arange(j - i) * q).sum())
            options.append(best[i] + (setup if q.sum() > 0 else 0) + unit * q.sum() + carry)
        best.append(min(options))
    return best[-1]
