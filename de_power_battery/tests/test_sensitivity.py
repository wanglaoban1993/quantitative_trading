import numpy as np
import pandas as pd

from depower.battery.sensitivity import marginal_value, run_grid


def _prices(days=8):
    n = days * 24
    ts = pd.date_range("2025-03-03", periods=n, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    p = 60 + 40 * np.sin(2 * np.pi * (np.arange(n) % 24) / 24 - 1.5) + rng.normal(0, 5, n)
    return pd.DataFrame({"ts_utc": ts, "resolution_min": 60, "price_eur_mwh": p})


def test_more_cycles_never_lowers_perfect_revenue_and_lower_efficiency_does_not_help():
    g = run_grid(_prices(), durations=(2,), cycles=(0.5, 1.0, 2.0), effs=(0.8, 0.95))
    a = g[(g.period == "all") & (g.eff == 0.9) & (g.duration_h == 2)].sort_values("cycles")
    assert (a["perfect_k"].diff().dropna() >= -1e-9).all()
    e = g[(g.period == "all") & (g.duration_h == 2) & (g.cycles == 1.0)].sort_values("eff")
    assert (e["perfect_k"].diff().dropna() >= -1e-9).all()


def test_throughput_respects_cycle_limit_and_marginal_value_declines():
    g = run_grid(_prices(), durations=(2,), cycles=(0.5, 1.0, 2.0), effs=())
    a = g[(g.period == "all") & (g.eff == 0.9)].sort_values("cycles")
    assert (a["full_cycles_day"] <= a["cycles"] + 1e-6).all()
    m = marginal_value(g).dropna()
    assert (m["marginal_eur_per_mwh"].diff().dropna() <= 1e-6).all()
