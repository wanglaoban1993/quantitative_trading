"""The informed-flow studies redone at the Binance-calibrated scale (seconds, USDT).

What is calibrated from the data: s0, sigma, A, k (and the spread they imply). What is a
CHOICE: gamma (risk aversion), the session length T and step dt, and the informed
parameters: the data identify only the size of the post-trade move at the quote distance,
which pi = 1, rho = 1 matches with a ~2.6 s foresight horizon (pi and horizon are not
separately identified).

The model still has no queue, no fees or rebates, constant toxicity within a run, and
its informed flow does not depend on the quote distance. Section "sign check" shows how
those gaps change the answer.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .sim import SimParams, as_strategy, simulate
from .study import evaluate, summarise, tune


def load_params(path: str | Path) -> tuple[SimParams, dict]:
    d = json.loads(Path(path).read_text())
    sp = d["sim_params"]
    inf = d["informed"]
    base = SimParams(s0=sp["s0"], sigma=sp["sigma"], T=sp["T"], dt=sp["dt"], gamma=sp["gamma"],
                     k=sp["k"], A=sp["A"], rho=inf["rho"], horizon_steps=inf["horizon_steps"])
    return base, d


def sign_check(base: SimParams, pi_measured: float, n_paths: int, seed: int) -> pd.DataFrame:
    """AS in its native (exogenous-fill, no informed flow) world vs. with the measured
    toxicity. Per-fill net is mean final wealth / mean number of fills."""
    rows = []
    for label, pi in (("native model (pi=0)", 0.0), ("measured toxicity", pi_measured)):
        p = replace(base, pi_informed=pi)
        r = simulate(p, as_strategy(p), n_paths, seed, record_trace=False)
        rows.append({"world": label, "pi": pi, "mean_wealth": r.wealth.mean(),
                     "mean_fills": r.n_fills.mean(),
                     "net_per_fill": r.wealth.mean() / r.n_fills.mean(),
                     "markout_per_fill": r.markout_per_fill, "avg_spread": r.avg_spread})
    return pd.DataFrame(rows)


def relative_grids(base: SimParams, d_star: float):
    g0 = base.gamma
    gammas = [g0 * m for m in (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32)]
    widths = [0.0] + [d_star * m for m in (0.1, 0.25, 0.5, 1, 2, 3, 5, 8)]
    thetas = [0.5, 1, 2, 3, 4]
    return gammas, widths, thetas


def run_micro_study(base: SimParams, d_star: float, pis, n_paths: int, tune_seed: int,
                    eval_seeds, ra: float):
    gammas, widths, thetas = relative_grids(base, d_star)
    tuned = tune(base, pis, gammas, widths, thetas, n_paths, tune_seed, ra)
    per_seed = evaluate(base, pis, tuned, eval_seeds, n_paths, ra)
    return summarise(per_seed), per_seed, tuned
