# Circular Inventory Optimisation

An optimisation model for managing inventory when products can be recovered and reused.

Built using Python, PuLP and the CBC solver, this project compares traditional fresh purchasing with a circular inventory approach that includes product returns, material recovery, storage and disposal.

The objective is to minimise total inventory costs while meeting demand.

## Results

The model was tested across different scenarios using synthetic data.

| Scenario | Total Cost (INR) | Fresh Material (kg) | Returns Processed | Unmet Demand (kg) |
|---|---:|---:|---:|---:|
| Fresh only | 638,180 | 5,790 | 0% | 0 |
| Circular | 565,092 | 3,454 | 100% | 0 |
| Recovery cost = ₹80/kg | 634,580 | 4,350 | 62% | 0 |
| Half the returns | 596,260 | 4,710 | 92% | 0 |
| Recovery yield = 0.60 | 626,090 | 4,170 | 92% | 0 |
| Fresh supply cap = 450 kg/month | 848,600 | 5,180 | 0% | 610 |
| Circular with supply cap | 586,648 | 3,454 | 100% | 0 |

**Key observations:**
- The circular approach reduced total cost by 11.5% compared to fresh-only purchasing.
- Across 30 random instances, cost savings ranged from 9.2% to 13.4%.
- Higher recovery costs made fresh purchasing more attractive.
- With limited fresh supply, recovery helped meet demand without leaving any unmet demand.
- At a recovery cost of ₹80/kg, a lower-emission plan was possible at a slightly higher cost.

## Optimal Plan

The model decides how much material to purchase, recover, store and discard in each period.

![Optimal inventory plan](figures/circular_plan.png)

## Mathematical Model

The problem is formulated as a Mixed-Integer Linear Programming (MILP) model.

**Decision variables:**
- `P[t]` – Fresh material purchased.
- `R[t]` – Returned material sent for recovery.
- `I[t]` – Available serviceable inventory.
- `J[t]` – Unprocessed returned inventory.
- `W[t]` – Returned material discarded.
- `S[t]` – Unmet demand.
- `y[t], z[t]` – Binary variables for purchase and recovery set-up decisions.

**Objective:** Minimise purchasing, recovery, set-up, holding, disposal and unmet-demand costs.

**Main constraints:**
1. Serviceable inventory balance.
2. Returned inventory balance.
3. Purchase and recovery capacity.
4. Storage capacity.
5. Demand and set-up constraints.
6. All returned inventory must be processed or discarded by the end of the planning horizon.

## Validation

I checked the model against a few independent cases:

- Compared the fresh-only version against a Wagner-Whitin dynamic programming implementation on 8 random instances.
- Compared LP relaxation gaps against results reported by Retel Helmrich et al. (2014).
- Tested inventory balances, capacity limits and recovery break-even conditions.

## Tech Stack

- Python
- PuLP
- CBC Solver
- NumPy
- Matplotlib
- Pytest

## Run Locally

```bash
git clone https://github.com/Tarun-015/Optimisation-Modelling.git
cd Optimisation-Modelling

pip install -e ".[dev]"
pytest
python scripts/run_experiments.py
```

## Assumptions and Limitations

- Demand and product returns are known in advance.
- Only one material and one quality grade are considered.
- Recovery yield is fixed.
- No lead time is considered.
- Material prices do not influence demand or return quantities.

All numerical results use synthetic data and are intended to demonstrate the model, not represent actual business savings.

## References

1. Retel Helmrich et al. (2014). *Economic lot-sizing with remanufacturing: complexity and efficient formulations.* IIE Transactions, 46(1), 67–86. [DOI](https://doi.org/10.1080/0740817X.2013.802842)

2. Jaggi, Haq and Maheshwari (2020). *Multi-objective production planning problem for a lock industry: a case study and mathematical analysis.* Revista Investigación Operacional, 41(6), 893–901.

3. Wagner and Whitin (1958). *Dynamic version of the economic lot size model.* Management Science, 5(1), 89–96. [DOI](https://doi.org/10.1287/mnsc.5.1.89)
