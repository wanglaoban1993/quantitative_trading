"""Parameter sweeps: how does the best gamma move as informed flow grows?"""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd

from .sim import SimParams, as_strategy, simulate, symmetric_strategy


def certainty_equivalent(wealth: np.ndarray, risk_aversion: float) -> float:
    """CE of final wealth under exponential utility u(w) = -exp(-a w).

    CE = -(1/a) ln E[exp(-a W)], computed after centring W for numerical stability.
    For normal W this is mean - a * var / 2.
    """
    m = wealth.mean()
    return float(m - np.log(np.mean(np.exp(-risk_aversion * (wealth - m)))) / risk_aversion)


def gamma_sweep(base: SimParams, pis: Sequence[float], gammas: Sequence[float],
                n_paths: int, seed: int, utility_risk_aversion: float) -> pd.DataFrame:
    """AS strategy over a (pi, gamma) grid. Every cell uses the same seed, i.e. the
    same price paths and fill draws, so differences across the grid are not noise
    from different random numbers. The maker's quoting formula never knows pi.

    The CE uses one fixed `utility_risk_aversion` for every cell: gamma is then the
    maker's *quoting* parameter, evaluated against a fixed preference."""
    rows = []
    for pi in pis:
        for g in gammas:
            p = replace(base, pi_informed=pi, gamma=g)
            r = simulate(p, as_strategy(p), n_paths, seed, record_trace=False)
            rows.append({
                "pi": pi, "gamma": g,
                "mean_wealth": r.wealth.mean(),
                "std_wealth": r.wealth.std(ddof=1),
                "ce": certainty_equivalent(r.wealth, utility_risk_aversion),
                "std_final_inventory": r.inventory.std(ddof=1),
                "avg_spread": r.avg_spread,
                "mean_fills": r.n_fills.mean(),
                "markout_per_fill": r.markout_per_fill,
            })
    return pd.DataFrame(rows)


def best_gamma(grid: pd.DataFrame, column: str = "ce") -> pd.DataFrame:
    """Row of the grid with the highest `column`, per pi."""
    idx = grid.groupby("pi")[column].idxmax()
    return grid.loc[idx].reset_index(drop=True)


def informed_exposure(base: SimParams, pis: Sequence[float], n_paths: int,
                      seed: int) -> pd.DataFrame:
    """Mean wealth of AS (at base.gamma) and a same-average-spread symmetric quoter."""
    rows = []
    for pi in pis:
        p = replace(base, pi_informed=pi)
        a = simulate(p, as_strategy(p), n_paths, seed, record_trace=False)
        s = simulate(p, symmetric_strategy(a.avg_spread / 2), n_paths, seed,
                     record_trace=False)
        rows.append({"pi": pi,
                     "as_mean_wealth": a.wealth.mean(), "as_markout": a.markout_per_fill,
                     "sym_mean_wealth": s.wealth.mean(), "sym_markout": s.markout_per_fill})
    return pd.DataFrame(rows)
