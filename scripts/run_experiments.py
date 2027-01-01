"""Reproduce every number and figure in the report: python scripts/run_experiments.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from circular_inventory import solve
from circular_inventory.fuzzy import fuzzy_goal, memberships, payoff
from circular_inventory.instance import load_case, random_case, rh_benchmark

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "results", ROOT / "figures"
BLUE, GREEN, ORANGE, GREY = "#2a5c8a", "#3a8f5c", "#c8692b", "#8a8f94"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220, "savefig.bbox": "tight", "legend.frameon": False})


def row(name, ins, s):
    p = s.plan
    return {"scenario": name, "total_cost": s.cost, "emissions": s.emissions,
            "fresh_kg": p.fresh.sum(), "usable_recovered_kg": p.recovered_usable.sum(),
            "returns_processed_pct": 100 * p.recovered_input.sum() / ins.returns.sum(),
            "disposed_kg": p.disposed.sum(), "mean_stock_kg": p.stock.mean(),
            "unmet_kg": p.shortage.sum(), "orders": round(p.order.sum()),
            "recovery_runs": round(p.run.sum())}


def scenarios(case):
    runs = [("Fresh only", case, {"recovery": False}), ("Circular", case, {}),
            ("High recovery cost (80)", case.with_(recovery_cost=80), {}),
            ("Half the returns", case.with_(returns=case.returns / 2), {}),
            ("Low yield (0.60)", case.with_(recovery_yield=0.60), {}),
            ("Supply cap 450, fresh only", case.with_(fresh_capacity=450), {"recovery": False}),
            ("Supply cap 450, circular", case.with_(fresh_capacity=450), {})]
    df = pd.DataFrame([row(n, i, solve(i, **kw)) for n, i, kw in runs])
    df.round(2).to_csv(OUT / "scenarios.csv", index=False)
    solve(case).plan.to_csv(OUT / "circular_plan.csv", index=False)
    pd.DataFrame({n: solve(i, **kw).breakdown for n, i, kw in runs[:3]}).round(2).to_csv(
        OUT / "cost_breakdown.csv")
    return df


def breakeven(case):
    rows = []
    for c in np.arange(60, 92.01, 1.0):
        i = case.with_(recovery_cost=float(c))
        m, l = solve(i), solve(i, relax=True)
        rows.append((c, m.cost, l.cost, *(100 * s.plan.recovered_input.sum() / i.returns.sum() for s in (m, l))))
    df = pd.DataFrame(rows, columns=["recovery_cost", "milp_cost", "lp_cost", "milp_recovery_pct", "lp_recovery_pct"])
    df.round(3).to_csv(OUT / "recovery_cost_sweep.csv", index=False)
    return df


def robustness(n=30):
    rows = []
    for seed in range(n):
        i = random_case(seed)
        f, c = solve(i, recovery=False), solve(i)
        rows.append((seed, f.cost, c.cost, 100 * (1 - c.cost / f.cost)))
    df = pd.DataFrame(rows, columns=["seed", "fresh_only", "circular", "saving_pct"])
    df.round(3).to_csv(OUT / "robustness_30_instances.csv", index=False)
    return df


def lp_gap(reps=10):
    """Gap of the natural formulation's LP bound, for comparison with Retel Helmrich et al."""
    published = {10: 85, 50: 82, 90: 47}
    rows = []
    for m in published:
        g = []
        for k in range(reps):
            i = rh_benchmark(m, 125, 25, seed=1000 * m + k)
            best, lp = solve(i, time_limit=300).cost, solve(i, relax=True).cost
            g.append(100 * (best - lp) / best)
        rows.append((m, np.mean(g), np.min(g), np.max(g), published[m]))
    df = pd.DataFrame(rows, columns=["return_mean", "gap_mean", "gap_min", "gap_max", "published_mean"])
    df.round(2).to_csv(OUT / "lp_gap_check.csv", index=False)
    return df


def tradeoff(case):
    # Lost sales are switched off here. Otherwise the emissions goal is met by not serving demand.
    ins = case.with_(recovery_cost=80.0, allow_shortage=False)
    p = payoff(ins)
    front = []
    for cap in np.linspace(p.co2_best, p.co2_worst, 15):
        s = solve(ins, extra=lambda b, cap=cap: b.prob.addConstraint(b.emissions <= cap + 1e-4))
        front.append((s.cost, s.emissions))
    pd.DataFrame(front, columns=["cost", "emissions"]).round(2).to_csv(OUT / "pareto_front.csv", index=False)
    picks = []
    for op in ("additive", "maxmin"):
        s = fuzzy_goal(ins, p, op)
        a, b = memberships(s, p)
        picks.append((op, s.cost, s.emissions, a, b, (a + b) / 2))
    picks = pd.DataFrame(picks, columns=["operator", "cost", "emissions", "mu_cost", "mu_co2", "mean_mu"])
    picks.round(4).to_csv(OUT / "fuzzy_goal_programming.csv", index=False)
    return p, np.array(front), picks


def draw(case, sweep, front, picks):
    p, x = solve(case).plan, np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    ax.bar(x, p.fresh, color=BLUE, width=.65, label="Fresh purchase")
    ax.bar(x, p.recovered_usable, bottom=p.fresh, color=GREEN, width=.65, label="Usable recovered")
    ax.plot(x, p.demand, color="black", marker="o", ms=3, lw=1, label="Demand")
    ax.plot(x, p.stock, color=ORANGE, ls="--", lw=1.3, label="Ending stock")
    ax.set(xlabel="Month", ylabel="kg", xticks=x)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=8, columnspacing=1.2)
    fig.savefig(FIG / "circular_plan.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.step(sweep.recovery_cost, sweep.lp_recovery_pct, where="mid", color=GREY, ls="--", label="LP relaxation")
    ax.step(sweep.recovery_cost, sweep.milp_recovery_pct, where="mid", color=BLUE, lw=1.8, label="MILP")
    be = case.recovery_yield * case.fresh_cost + case.disposal_cost
    ax.axvline(be, color=ORANGE, lw=1); ax.text(be + .5, 70, f"unit-cost\nbreak-even\n({be:.0f})", color=ORANGE, fontsize=7.5)
    ax.set(xlabel="Recovery cost (INR per kg processed)", ylabel="Returns processed (%)")
    ax.legend(loc="lower left", fontsize=7.5)
    fig.savefig(FIG / "recovery_breakeven.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.plot(front[:, 0] / 1e3, front[:, 1] / 1e3, "o", color=GREY, ms=5, label="Efficient plans found")
    same = len(picks.cost.round(0).unique()) == 1
    for (_, r), c, m in zip(picks.iterrows(), (BLUE, ORANGE), "sD"):
        ax.plot(r.cost / 1e3, r.emissions / 1e3, m, color=c, ms=8, mfc="none", mew=1.8,
                label="Fuzzy GP (both operators)" if same else f"Fuzzy GP, {r.operator}")
        if same:
            break
    ax.set(xlabel="Total cost (thousand INR)", ylabel="Emissions (t CO$_2$e)")
    ax.legend(fontsize=7.5)
    fig.savefig(FIG / "cost_emissions.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    case = load_case(ROOT / "data" / "case_12_months.csv")
    sc, sw, rb, gap = scenarios(case), breakeven(case), robustness(), lp_gap()
    p, front, picks = tradeoff(case)
    draw(case, sw, front, picks)
    lp = solve(case, relax=True).cost
    summary = {"case_lp_bound": lp, "saving_mean_pct": rb.saving_pct.mean(), "saving_sd": rb.saving_pct.std(),
               "saving_min": rb.saving_pct.min(), "saving_max": rb.saving_pct.max(), "payoff": vars(p)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 220, "display.max_columns", 20)
    for t in (sc, sw, gap, picks): print(t.round(3).to_string(index=False), "\n")
    print(json.dumps(summary, indent=2)); print(front.round(0))
