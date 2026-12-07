"""Informed share that switches between calm and toxic: can the estimator keep up?

Scenario: pi alternates between pi_low (calm) and pi_high (toxic) as a two-state Markov
chain with a fixed long-run toxic fraction; the variable is the MEAN TOXIC DURATION in
steps. A markout is only visible `horizon_steps` after the fill, so bursts shorter than
the horizon cannot be seen in time by any markout-based estimator.

Strategies (all start from the gamma tuned for clean flow):
  blind               AS, never widens
  static_widening     constant widening tuned for the regime MIXTURE (knows the average
                      pi, not when the toxic episodes happen)
  adaptive_cumulative markout estimate with no forgetting, theta tuned
  adaptive_forgetting markout estimate with exponential forgetting, (theta, half-life) tuned
  oracle_lagged       BENCHMARK: knows the true pi exactly but as it was `horizon_steps`
                      ago, the delay a markout estimate suffers; theta tuned
  oracle_timing       BENCHMARK: widens by theta * true current pi * c (knows the regime
                      state at every step); theta tuned

oracle_lagged vs oracle_timing isolates the cost of the DELAY; adaptive vs oracle_lagged
isolates the cost of NOISE in the estimate.

Everything is tuned on `tune_seed` for each scenario separately and evaluated on other
seeds. Each scenario therefore gets a maker tuned to its own burst length, which is
generous to the adaptive makers (a real one would tune on history of unknown regimes).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Sequence

import numpy as np
import pandas as pd

from .adaptive import MarkoutAdaptiveAS, OracleTimingAS, half_life_to_decay, widened
from .sim import RegimeParams, SimParams, as_strategy, simulate
from .sweep import certainty_equivalent

STRATEGIES = ("blind", "static_widening", "adaptive_cumulative", "adaptive_forgetting",
              "oracle_lagged", "oracle_timing")


def _ce(p: SimParams, quote_fn, n_paths: int, seed: int, ra: float) -> float:
    r = simulate(p, quote_fn, n_paths, seed, record_trace=False)
    return certainty_equivalent(r.wealth, ra)


def tune_scenario(p: SimParams, widths, thetas, half_lives, n_paths: int, seed: int,
                  ra: float) -> dict:
    w = max(widths, key=lambda x: _ce(p, widened(as_strategy(p), x), n_paths, seed, ra))
    th_cum = max(thetas, key=lambda th: _ce(
        p, MarkoutAdaptiveAS(p, th), n_paths, seed, ra))
    grid = [(th, hl) for th in thetas for hl in half_lives]
    th_f, hl_f = max(grid, key=lambda g: _ce(
        p, MarkoutAdaptiveAS(p, g[0], decay=half_life_to_decay(g[1])), n_paths, seed, ra))
    th_o = max(thetas, key=lambda th: _ce(p, OracleTimingAS(p, th), n_paths, seed, ra))
    th_ol = max(thetas, key=lambda th: _ce(
        p, OracleTimingAS(p, th, lag=p.horizon_steps), n_paths, seed, ra))
    return {"width": w, "theta_cumulative": th_cum, "theta_forgetting": th_f,
            "half_life": hl_f, "theta_oracle": th_o, "theta_oracle_lagged": th_ol}


def evaluate_scenario(p: SimParams, tuned: dict, eval_seeds: Sequence[int], n_paths: int,
                      ra: float) -> pd.DataFrame:
    rows = []
    for seed in eval_seeds:
        cum = MarkoutAdaptiveAS(p, tuned["theta_cumulative"], keep_history=True)
        frg = MarkoutAdaptiveAS(p, tuned["theta_forgetting"],
                                decay=half_life_to_decay(tuned["half_life"]),
                                keep_history=True)
        r_cum = simulate(p, cum, n_paths, seed, record_trace=False)
        r_frg = simulate(p, frg, n_paths, seed, record_trace=False)
        toxic = r_frg.pi_true == p.regime.pi_high
        row = {"seed": seed,
               "blind": _ce(p, as_strategy(p), n_paths, seed, ra),
               "static_widening": _ce(p, widened(as_strategy(p), tuned["width"]),
                                      n_paths, seed, ra),
               "adaptive_cumulative": certainty_equivalent(r_cum.wealth, ra),
               "adaptive_forgetting": certainty_equivalent(r_frg.wealth, ra),
               "oracle_lagged": _ce(p, OracleTimingAS(p, tuned["theta_oracle_lagged"],
                                                      lag=p.horizon_steps),
                                    n_paths, seed, ra),
               "oracle_timing": _ce(p, OracleTimingAS(p, tuned["theta_oracle"]),
                                    n_paths, seed, ra)}
        for tag, res in (("cum", r_cum), ("frg", r_frg)):
            hist = res.diagnostics["pi_hat_hist"]
            row[f"pi_hat_toxic_{tag}"] = float(hist[toxic].mean())
            row[f"pi_hat_calm_{tag}"] = float(hist[~toxic].mean())
            row[f"corr_{tag}"] = float(np.corrcoef(hist.ravel(), res.pi_true.ravel())[0, 1])
        rows.append(row)
    return pd.DataFrame(rows)


def run_study(base: SimParams, durations: Sequence[float], toxic_fraction: float,
              pi_low: float, pi_high: float, widths, thetas, half_lives,
              n_paths: int, tune_seed: int, eval_seeds: Sequence[int], ra: float):
    summary_rows, per_seed, tuned_all = [], [], {}
    for d in durations:
        regime = RegimeParams.from_duration(d, toxic_fraction, pi_low, pi_high)
        p = replace(base, regime=regime)
        tuned = tune_scenario(p, widths, thetas, half_lives, n_paths, tune_seed, ra)
        ev = evaluate_scenario(p, tuned, eval_seeds, n_paths, ra)
        ev.insert(0, "toxic_duration", d)
        per_seed.append(ev)
        tuned_all[d] = tuned
        row = {"toxic_duration": d, "mean_pi": regime.mean_pi}
        for s in STRATEGIES:
            row[f"ce_{s}"] = ev[s].mean()
        for s in STRATEGIES[1:]:
            gain = ev[s] - ev["blind"]
            row[f"gain_{s}"] = gain.mean()
            row[f"gain_{s}_sd"] = gain.std(ddof=1)
        for col in ev.columns:
            if col.startswith(("pi_hat_", "corr_")):
                row[col] = ev[col].mean()
        summary_rows.append(row)
    return pd.DataFrame(summary_rows), pd.concat(per_seed, ignore_index=True), tuned_all
