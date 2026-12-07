"""Does a markout-based widening beat re-tuning gamma?  (Adaptive vs. oracle benchmarks.)

Strategies compared at each informed share pi (all start from the gamma tuned for clean flow):
  blind            AS at base gamma, never changes
  oracle_gamma     AS with the best gamma for this pi   (knows pi; gamma tuned per pi)
  oracle_widening  AS at base gamma + best constant widening for this pi   (knows pi)
  adaptive         AS at base gamma + theta * pi_hat * c, pi_hat from its own markouts
                   (does NOT know pi; ONE theta for all pi)

Oracles and theta are tuned on `tune_seed`; everything is then evaluated on separate
`eval_seeds`, so reported gains are out-of-sample. The oracles are upper-bound-ish
benchmarks for "what knowing pi would buy", not strategies a real maker could run.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd

from .adaptive import MarkoutAdaptiveAS, informed_edge, widened
from .sim import SimParams, as_strategy, simulate
from .sweep import certainty_equivalent


def _ce(p: SimParams, quote_fn, n_paths: int, seed: int, ra: float) -> float:
    r = simulate(p, quote_fn, n_paths, seed, record_trace=False)
    return certainty_equivalent(r.wealth, ra)


def tune(base: SimParams, pis: Sequence[float], gammas, widths, thetas,
         n_paths: int, seed: int, ra: float) -> dict:
    best_gamma, best_w, theta_ce = {}, {}, {th: [] for th in thetas}
    for pi in pis:
        p = replace(base, pi_informed=pi)
        best_gamma[pi] = max(gammas, key=lambda g: _ce(
            p, as_strategy(replace(p, gamma=g)), n_paths, seed, ra))
        best_w[pi] = max(widths, key=lambda w: _ce(
            p, widened(as_strategy(p), w), n_paths, seed, ra))
        for th in thetas:
            theta_ce[th].append(_ce(p, MarkoutAdaptiveAS(p, th), n_paths, seed, ra))
    theta = max(thetas, key=lambda th: np.mean(theta_ce[th]))
    return {"gamma": best_gamma, "width": best_w, "theta": theta,
            "theta_mean_ce": {th: float(np.mean(v)) for th, v in theta_ce.items()}}


def evaluate(base: SimParams, pis: Sequence[float], tuned: dict, eval_seeds: Sequence[int],
             n_paths: int, ra: float, prior_count: float = 20.0) -> pd.DataFrame:
    rows = []
    for pi in pis:
        p = replace(base, pi_informed=pi)
        for seed in eval_seeds:
            ad = MarkoutAdaptiveAS(p, tuned["theta"], prior_count)
            ad_res = simulate(p, ad, n_paths, seed, record_trace=False)
            rows.append({
                "pi": pi, "seed": seed,
                "blind": _ce(p, as_strategy(p), n_paths, seed, ra),
                "oracle_gamma": _ce(p, as_strategy(replace(p, gamma=tuned["gamma"][pi])),
                                    n_paths, seed, ra),
                "oracle_widening": _ce(p, widened(as_strategy(p), tuned["width"][pi]),
                                       n_paths, seed, ra),
                "adaptive": certainty_equivalent(ad_res.wealth, ra),
                "pi_hat": float(ad_res.diagnostics["pi_hat_final"].mean()),
                "mean_addon": ad_res.diagnostics["mean_addon"],
            })
    return pd.DataFrame(rows)


def summarise(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Per pi: mean CE of each strategy, and each one's gain over blind (mean and sd over seeds)."""
    out = []
    for pi, sub in per_seed.groupby("pi"):
        row = {"pi": pi}
        for name in ("blind", "oracle_gamma", "oracle_widening", "adaptive"):
            row[f"ce_{name}"] = sub[name].mean()
        for name in ("oracle_gamma", "oracle_widening", "adaptive"):
            gain = sub[name] - sub["blind"]
            row[f"gain_{name}"] = gain.mean()
            row[f"gain_{name}_sd"] = gain.std(ddof=1)
        row["pi_hat"] = sub["pi_hat"].mean()
        row["pi_hat_sd"] = sub["pi_hat"].std(ddof=1)
        row["mean_addon"] = sub["mean_addon"].mean()
        out.append(row)
    return pd.DataFrame(out)
