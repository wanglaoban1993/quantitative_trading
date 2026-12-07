import numpy as np
import pandas as pd
import pytest

from mmsim import binance as bn
from mmsim import microcal as mc


def synth_events(k=12.0, rate=3.0, seconds=7200, seed=0, tick=0.0):
    """Taker events with distance ~ Exp(k) beyond the mid, `rate` per second PER SIDE."""
    rng = np.random.default_rng(seed)
    n = int(rate * seconds * 2)
    t = np.sort(rng.integers(0, seconds * 1000, n))
    buy = rng.random(n) < 0.5
    dist = rng.exponential(1 / k, n)
    mid = 3500.0
    return pd.DataFrame({"time_ms": t, "taker_buy": buy,
                         "px_far": np.where(buy, mid + dist, mid - dist),
                         "bid_prev": mid - 0.005, "ask_prev": mid + 0.005})


def test_fit_recovers_known_A_and_k():
    ev = mc.event_distance(synth_events(k=12.0, rate=3.0))
    grid = 0.005 + 0.01 * np.arange(60)
    blocks = mc.block_counts(ev, 0, grid)
    tot = blocks.sum(axis=0)
    fit = mc.fit_exponential(grid, tot[1], 7200.0, d_lo=0.025, d_hi=0.4)
    assert fit.k == pytest.approx(12.0, rel=0.05)
    assert fit.A == pytest.approx(3.0, rel=0.05)
    assert fit.r2 > 0.99


def test_block_counts_cumulative_and_consistent():
    ev = mc.event_distance(synth_events(seconds=3600, rate=1.0))
    grid = 0.01 * np.arange(30)                                # starts at 0: every event reaches it
    c = mc.block_counts(ev, 0, grid)
    assert (np.diff(c, axis=2) <= 0).all()                     # non-increasing in distance
    assert c[:, :, 0].sum() == pytest.approx(len(ev))
    # a grid point above the smallest distance excludes exactly the events below it
    g2 = np.array([0.005])
    expected = (ev["dist"] >= 0.005).sum()
    assert mc.block_counts(ev, 0, g2)[:, :, 0].sum() == pytest.approx(expected)


def test_bootstrap_interval_covers_truth():
    ev = mc.event_distance(synth_events(k=12.0, rate=3.0, seconds=24 * 3600, seed=1))
    grid = 0.005 + 0.01 * np.arange(60)
    blocks = mc.block_counts(ev, 0, grid)
    b = mc.bootstrap_fit(blocks, grid, 0.025, 0.4, n_boot=200)
    assert b["k_ci"][0] < 12.0 < b["k_ci"][1] and b["A_ci"][0] < 3.0 < b["A_ci"][1]


def test_fit_returns_none_without_enough_points():
    grid = 0.005 + 0.01 * np.arange(60)
    assert mc.fit_exponential(grid, np.zeros(60), 100.0, 0.025, 0.4) is None


def test_event_distance_flags_stale_and_clips_negative():
    ev = pd.DataFrame({"time_ms": [1, 2], "taker_buy": [True, True],
                       "px_far": [100.003, 99.9], "bid_prev": [99.99, 99.99],
                       "ask_prev": [100.01, 100.01]})
    out = mc.event_distance(ev)
    assert out["dist"].tolist() == [pytest.approx(0.003), 0.0]
    assert out["stale"].tolist() == [True, True]  # both traded inside the spread


def _walk(seconds=20000, sigma=0.3, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.standard_normal(seconds * 10) * sigma * np.sqrt(0.1)
    return 3500 + np.cumsum(steps)


def test_sigma_recovers_known_volatility_and_random_walk():
    mid = _walk(sigma=0.3)
    s = mc.sigma_per_sqrt_s(mid)
    assert s["sigma"] == pytest.approx(0.3, rel=0.03)
    assert abs(s["autocorr_lag1"]) < 0.03
    assert s["VR30"] == pytest.approx(1.0, abs=0.12)


def test_markout_zero_for_uninformed_and_recovers_informed_strength():
    sigma, h = 0.3, 5
    mid = _walk(seconds=40000, sigma=sigma, seed=2)
    rng = np.random.default_rng(3)
    n = 20000
    t = np.sort(rng.integers(5000, 39000 * 1000 - 100000, n))
    base = pd.DataFrame({"time_ms": t, "bid_prev": 0.0, "ask_prev": 0.0})
    mid_t = mid[t // 100 - 1]
    base["bid_prev"], base["ask_prev"] = mid_t - 0.005, mid_t + 0.005
    future = mid[(t + h * 1000) // 100 - 1] - mid_t
    # uninformed: random side
    unin = base.assign(taker_buy=rng.random(n) < 0.5)
    unin["px_far"] = mid_t + 0.005
    m0 = mc.markouts(mc.event_distance(unin), mid, 0, [h])[f"m_{h}"].mean()
    assert abs(m0) < 0.02
    # informed with accuracy rho: trades in the direction of the future move
    rho = 0.8
    right = rng.random(n) < rho
    inf = base.assign(taker_buy=np.where(right, future > 0, future <= 0))
    inf["px_far"] = mid_t + 0.005
    m1 = mc.markouts(mc.event_distance(inf), mid, 0, [h])[f"m_{h}"].mean()
    assert mc.implied_informed_strength(m1, sigma, h) == pytest.approx(2 * rho - 1, rel=0.1)


def test_markout_uses_no_lookahead_bin():
    # a jump exactly at t+h must not be visible in the markout for horizon h
    mid = np.full(1000, 100.0)
    mid[(1000 + 2000) // 100:] = 101.0     # jump at t + 2 s, bin index 30
    ev = pd.DataFrame({"time_ms": [1000], "taker_buy": [True], "px_far": [100.0],
                       "bid_prev": [99.99], "ask_prev": [100.01]})
    out = mc.markouts(mc.event_distance(ev), mid, 0, [2])
    assert out["m_2"].iloc[0] == pytest.approx(0.0)   # reads bin 29, before the jump


def test_download_validates_symbol_and_day_and_kind():
    with pytest.raises(ValueError):
        bn.url("bookTicker", "../ETHUSDT", "2024-03-30")
    with pytest.raises(ValueError):
        bn.url("bookTicker", "ETHUSDT", "2024-3-30")
    with pytest.raises(ValueError):
        bn.url("bookTicker", "ETHUSDT", "2024-13-45")
    with pytest.raises(ValueError):
        bn.url("klines", "ETHUSDT", "2024-03-30")
    assert bn.url("aggTrades", "ETHUSDT", "2024-03-30").endswith("ETHUSDT-aggTrades-2024-03-30.zip")


def test_merge_into_events_sweep_is_one_event_with_far_price():
    tr = pd.DataFrame({"time_ms": [5, 5, 5, 9], "price": [100.0, 100.1, 100.3, 99.9],
                       "qty": [1, 1, 1, 2], "taker_buy": [True, True, True, False]})
    ev = bn.merge_into_events(tr)
    assert len(ev) == 2
    buy = ev[ev["taker_buy"]].iloc[0]
    assert buy["px_far"] == 100.3 and buy["n_rows"] == 3 and buy["qty"] == 3
    assert ev[~ev["taker_buy"]].iloc[0]["px_far"] == 99.9


def test_hourly_toxicity_uses_only_events_reaching_the_quote_distance():
    # near-touch events carry no information (move 0); deep events move by exactly
    # sigma*sqrt(h)*sqrt(2/pi) * 0.5. The ratio must reflect ONLY the deep events when d_q
    # is large, and the mixture when d_q is small.
    sigma, h = 0.3, 2
    mid = _walk(seconds=7200, sigma=sigma, seed=11)
    sig_h = float(np.sqrt(np.mean(np.diff(mid[:36000:10]) ** 2)))
    bench = sig_h * np.sqrt(h) * np.sqrt(2 / np.pi)
    n = 400
    dist = np.r_[np.full(n, 0.005), np.full(n, 0.20)]
    move = np.r_[np.zeros(n), np.full(n, 0.5 * bench)]
    M = pd.DataFrame({"day": "d", "hour": 0, "dist": dist, "m_2": move})
    deep = mc.hourly_toxicity(M, {"d": {"mid": mid}}, 2, d_q=0.1)
    allv = mc.hourly_toxicity(M, {"d": {"mid": mid}}, 2, d_q=0.0)
    assert deep["ratio"].iloc[0] == pytest.approx(0.5, rel=1e-6)
    assert allv["ratio"].iloc[0] == pytest.approx(0.25, rel=1e-6)


def test_gamma_for_ratio_satisfies_its_defining_equation():
    from mmsim.model import optimal_spread
    k, sigma, T, ratio = 9.0, 0.32, 60.0, 0.268
    g = mc.gamma_for_ratio(k, sigma, T, ratio)
    spread = float(np.mean(optimal_spread(g, sigma, k, np.linspace(0, T, 2000))))
    assert g * sigma**2 * T / spread == pytest.approx(ratio, rel=1e-3)


def test_net_pnl_table_matches_hand_computation():
    M = pd.DataFrame({"dist": [0.1, 0.1, 0.3], "m_10": [0.4, 0.2, 0.6], "m_1": [0, 0, 0]})
    t = mc.net_pnl_table(M, seconds=10.0, d_qs=[0.1, 0.25], horizons_s=[1, 10])
    # d_q = 0.1: all 3 events fill; mean move = 0.4; net = 0.1 - 0.4
    assert t["net_per_fill_10s"].iloc[0] == pytest.approx(-0.3)
    assert t["fills_per_s_per_side"].iloc[0] == pytest.approx(3 / 10 / 2)
    # d_q = 0.25: only the event with dist 0.3 fills (move 0.6): net = 0.25 - 0.6
    assert t["net_per_fill_10s"].iloc[1] == pytest.approx(-0.35)
