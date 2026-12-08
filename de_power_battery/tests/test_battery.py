import numpy as np
import pytest

from depower.battery.optimizer import Battery, optimize_day, revenue


def test_two_level_price_known_revenue():
    # 12 cheap hours then 12 expensive hours, 1 cycle/day, empty battery start/end.
    bat = Battery(power_mw=10, energy_mwh=20, round_trip_eff=1.0, max_cycles_per_day=1.0, soc_init=0.0)
    p = np.array([10.0] * 12 + [110.0] * 12)
    r = optimize_day(p, 1.0, bat)
    # buy 20 MWh at 10, sell 20 MWh at 110 => 2000 EUR
    assert r["revenue_eur"] == pytest.approx(2000.0, rel=1e-6)
    assert revenue(r, p, 1.0) == pytest.approx(r["revenue_eur"], rel=1e-6)


def test_efficiency_reduces_revenue():
    p = np.array([10.0] * 12 + [110.0] * 12)
    base = dict(power_mw=10, energy_mwh=20, max_cycles_per_day=1.0, soc_init=0.0)
    r1 = optimize_day(p, 1.0, Battery(round_trip_eff=1.0, **base))["revenue_eur"]
    r9 = optimize_day(p, 1.0, Battery(round_trip_eff=0.9, **base))["revenue_eur"]
    assert r9 < r1


def test_flat_prices_no_revenue():
    r = optimize_day(np.full(24, 50.0), 1.0, Battery(round_trip_eff=0.9))
    assert r["revenue_eur"] == pytest.approx(0.0, abs=1e-6)


def test_soc_and_power_limits_respected():
    bat = Battery(power_mw=5, energy_mwh=10, round_trip_eff=0.9, soc_init=0.5)
    p = np.sin(np.linspace(0, 4 * np.pi, 96)) * 50 + 60
    r = optimize_day(p, 0.25, bat)
    assert r["charge_mw"].max() <= bat.power_mw + 1e-6
    assert r["discharge_mw"].max() <= bat.power_mw + 1e-6
    assert r["soc_mwh"].min() >= -1e-6 and r["soc_mwh"].max() <= bat.energy_mwh + 1e-6
    assert r["discharge_mw"].sum() * 0.25 <= bat.max_cycles_per_day * bat.energy_mwh + 1e-6


def test_negative_prices_pay_to_charge():
    bat = Battery(power_mw=10, energy_mwh=10, round_trip_eff=1.0, soc_init=0.0)
    p = np.array([-20.0] * 6 + [50.0] * 6)
    assert optimize_day(p, 1.0, bat)["revenue_eur"] == pytest.approx(10 * 20 + 10 * 50, rel=1e-6)


def test_summarise_groups_by_year_and_annualises():
    import pandas as pd
    from datetime import date
    from depower.battery.backtest import summarise

    bat = Battery(power_mw=10)
    idx = [date(2024, 1, 1), date(2024, 1, 2), date(2025, 1, 1)]
    bt = pd.DataFrame({"perfect_eur": [100.0, 300.0, 50.0], "naive7_eur": [80.0, float("nan"), 25.0]}, index=idx)
    s = summarise(bt, bat, "YS")
    assert list(s["days"]) == [2, 1]
    assert s["perfect_eur_mw_yr"].iloc[0] == pytest.approx(200 * 365 / 10)
    # naive share ignores the day where naive was infeasible: 80 / 100, not 80 / 400
    assert s["naive_share"].iloc[0] == pytest.approx(0.8)
    assert list(s["naive_days_used"]) == [1, 1]
