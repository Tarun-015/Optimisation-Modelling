# Circular inventory optimisation

A mixed-integer linear programme (MILP) that decides, period by period, how much material to buy fresh,
how much to recover from returned products, what to hold in stock and what to discard, at minimum cost.
Written in Python with PuLP and the open-source CBC solver.

![Optimal plan](figures/circular_plan.png)

## Main results

All case data are **synthetic**. The numbers show how the model behaves, not what a real firm would save.

| Scenario | Total cost (INR) | Fresh (kg) | Returns processed | Unmet (kg) |
|---|---:|---:|---:|---:|
| Fresh only | 638,180 | 5,790 | 0% | 0 |
| Circular | 565,092 | 3,454 | 100% | 0 |
| Recovery cost 80 instead of 55 | 634,580 | 4,350 | 62% | 0 |
| Half the returns | 596,260 | 4,710 | 92% | 0 |
| Yield 0.60 instead of 0.80 | 626,090 | 4,170 | 92% | 0 |
| Supply cap 450 kg/month, fresh only | 848,600 | 5,180 | 0% | 610 |
| Supply cap 450 kg/month, circular | 586,648 | 3,454 | 100% | 0 |

- Recovery lowers cost by 11.5% in the case, and by 9.2% to 13.4% over 30 random instances at the same settings.
- Set-up costs make the firm start giving up recovery at INR 74 per kg. The LP relaxation says INR 81.
- At a recovery cost of 80, the lowest-emission plan emits 14.8% less than the cheapest plan and costs 0.6% more.

## Model

For periods t = 1..T, with demand D, returns A, yield ρ and big-M bounds M:

```
min  Σ  c_p P + K_p y + c_r R + K_r z + h_s I + h_r J + c_w W + c_s S
s.t. I[t] = I[t-1] + P[t] + ρ R[t] - D[t] + S[t]      serviceable stock
     J[t] = J[t-1] + A[t] - R[t] - W[t],  J[T] = 0    returns stock
     P[t] <= M_p[t] y[t],   M_p[t] = min(remaining demand, purchase capacity)
     R[t] <= M_r[t] z[t],   M_r[t] = min(remaining demand / ρ, recovery capacity)
     I[t] <= storage,  S[t] <= D[t],  y, z binary, all else >= 0
```

| Element | Origin |
|---|---|
| Two stock balances, separate set-ups, big-M bounds | Retel Helmrich et al. (2014), natural ELSRs formulation |
| Fuzzy goal programming with additive achievement | Jaggi, Haq and Maheshwari (2020) |
| Yield, disposal fee, lost sales, capacities, emissions expression | Added here |
| All case data | Assumed, in `data/` and `circular_inventory/instance.py` |

## Checks

- With recovery off, the MILP matches an independent Wagner-Whitin dynamic programme on 8 random instances.
- On fresh draws from the instance scheme of Retel Helmrich et al. (25 periods, set-up cost 125), the average
  LP gap is 86%, 83% and 42% for mean returns of 10, 50 and 90. They report 85%, 82% and 47%.
- Further tests cover material balances, capacities, a case solvable by hand, and the recovery break-even.

## Run it

```bash
pip install -e ".[dev]"
pytest
python scripts/run_experiments.py   # about 3 minutes, rebuilds results/ and figures/
```

## Limits

Demand and returns are known in advance. There is one material, one quality grade, and no lead time.
Yield is a fixed fraction. Prices do not affect demand or returns.

## References

- Retel Helmrich, M. J., Jans, R., van den Heuvel, W., Wagelmans, A. P. M. (2014). Economic lot-sizing with
  remanufacturing: complexity and efficient formulations. *IIE Transactions* 46(1), 67-86.
  https://doi.org/10.1080/0740817X.2013.802842
- Jaggi, C., Haq, A., Maheshwari, S. (2020). Multi-objective production planning problem for a lock industry:
  a case study and mathematical analysis. *Revista Investigación Operacional* 41(6), 893-901.
- Wagner, H. M., Whitin, T. M. (1958). Dynamic version of the economic lot size model.
  *Management Science* 5(1), 89-96. https://doi.org/10.1287/mnsc.5.1.89

AI assistance (Claude) was used in coding and drafting.
