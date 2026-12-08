"""Parameter sweeps for the battery backtest (cycle limit, efficiency, duration)."""
from __future__ import annotations

import pandas as pd

from .backtest import run_backtest, summarise
from .optimizer import Battery

BASE_EFF = 0.90
BASE_CYCLES = 1.0
BASE_HOURS = 2


def run_grid(prices: pd.DataFrame, durations=(1, 2, 4), cycles=(0.5, 1.0, 1.5, 2.0, 3.0),
             effs=(0.80, 0.85, 0.95), power_mw: float = 10.0) -> pd.DataFrame:
    """Cycle x duration grid at base efficiency, plus an efficiency sweep at the base duration and cycle limit.

    Returns one row per (configuration, period) with period 'all' or a calendar year.
    """
    configs = {(h, c, BASE_EFF) for h in durations for c in cycles}
    configs |= {(BASE_HOURS, BASE_CYCLES, e) for e in effs}
    rows = []
    for h, c, e in sorted(configs):
        bat = Battery(power_mw=power_mw, energy_mwh=power_mw * h, round_trip_eff=e, max_cycles_per_day=c)
        bt = run_backtest(prices, bat)
        ok = bt["naive7_eur"].notna()
        rows.append({
            "duration_h": h, "cycles": c, "eff": e, "period": "all", "days": len(bt),
            "perfect_k": bt["perfect_eur"].mean() * 365 / power_mw / 1e3,
            "naive_k": bt["naive7_eur"].mean() * 365 / power_mw / 1e3,
            "naive_share": (bt.loc[ok, "naive7_eur"].sum() / bt.loc[ok, "perfect_eur"].sum()) if ok.any() else float("nan"),
            "throughput_mwh_day": bt["perfect_mwh"].mean(),
            "full_cycles_day": bt["perfect_mwh"].mean() / bat.energy_mwh,
        })
        y = summarise(bt, bat, "YS")
        for ts, r in y.iterrows():
            rows.append({"duration_h": h, "cycles": c, "eff": e, "period": str(ts.year), "days": int(r["days"]),
                         "perfect_k": r["perfect_eur_mw_yr"] / 1e3, "naive_k": r["naive7_eur_mw_yr"] / 1e3,
                         "naive_share": r["naive_share"], "throughput_mwh_day": float("nan"),
                         "full_cycles_day": float("nan")})
    return pd.DataFrame(rows)


def marginal_value(grid: pd.DataFrame, hours: int = BASE_HOURS) -> pd.DataFrame:
    """Extra perfect-foresight revenue per extra MWh discharged when the cycle limit is raised (EUR/MWh)."""
    g = grid[(grid["period"] == "all") & (grid["duration_h"] == hours) & (grid["eff"] == BASE_EFF)].sort_values("cycles")
    days = g["days"].iloc[0]
    # annual EUR per MW -> total EUR over the sample is not needed: use per-day figures
    rev_day = g["perfect_k"] * 1e3 * 10.0 / 365      # EUR/day for the 10 MW battery
    thr = g["throughput_mwh_day"]
    out = pd.DataFrame({"cycles": g["cycles"].values, "mwh_day": thr.values, "eur_day": rev_day.values})
    out["marginal_eur_per_mwh"] = out["eur_day"].diff() / out["mwh_day"].diff()
    out["avg_eur_per_mwh"] = out["eur_day"] / out["mwh_day"]
    return out
