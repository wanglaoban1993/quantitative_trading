import json
import urllib.error

import numpy as np
import pandas as pd
import pytest

from mmsim import calibrate as cal
from mmsim.eodhd import EodhdClient, find_key
from mmsim.sim import SimParams

SECRET = "SECRETKEY1234567890ab"


# ---------------------------------------------------------------- synthetic bars
def make_bars(n_days=200, bars_per_day=100, step_sd=0.0005, phi=0.0, bounce=0.0,
              s0=100.0, overnight_sd=0.0, seed=0):
    """Intraday bars with known volatility, return autocorrelation phi (AR(1)) and a
    bid-ask bounce of full size `bounce` (price units) on the close."""
    rng = np.random.default_rng(seed)
    rows, level = [], s0
    for d in range(n_days):
        level *= np.exp(overnight_sd * rng.standard_normal())
        e = rng.standard_normal(bars_per_day) * step_sd
        r = np.empty(bars_per_day)
        r[0] = e[0]
        for i in range(1, bars_per_day):
            r[i] = phi * r[i - 1] + e[i]
        mid = level * np.exp(np.cumsum(r))
        side = rng.choice([-1.0, 1.0], bars_per_day)
        close = mid + side * bounce / 2
        t0 = pd.Timestamp("2024-01-02") + pd.Timedelta(days=d)
        dt = t0 + pd.Timedelta(hours=8) + pd.to_timedelta(np.arange(bars_per_day) * 5, "m")
        rows.append(pd.DataFrame({"dt": dt, "open": close, "high": close, "low": close,
                                  "close": close, "volume": 100}))
        level = mid[-1]
    return pd.concat(rows, ignore_index=True)


def test_sigma_per_day_recovers_known_volatility():
    bars = make_bars(step_sd=0.0005, bars_per_day=100)
    rets = cal.intraday_returns(bars)
    # daily var = 99 returns * sd^2 (first bar of the day has no within-day return)
    expected = 100.0 * np.sqrt(99) * 0.0005
    assert cal.sigma_per_day(rets, 100.0) == pytest.approx(expected, rel=0.03)


def test_overnight_gap_is_excluded():
    quiet = cal.sigma_per_day(cal.intraday_returns(make_bars(seed=1)), 100.0)
    gappy = cal.sigma_per_day(cal.intraday_returns(make_bars(seed=1, overnight_sd=0.05)), 100.0)
    assert gappy == pytest.approx(quiet, rel=0.05)


def test_returns_never_span_two_days():
    rets = cal.intraday_returns(make_bars(n_days=5, bars_per_day=10))
    assert len(rets) == 5 * 9
    assert (rets["dt"].dt.normalize() == rets["date"]).all()


def test_vol_profile_sums_to_one():
    prof = cal.vol_profile(cal.intraday_returns(make_bars(n_days=20)))
    assert prof.sum() == pytest.approx(1.0)


def test_autocorrelation_recovers_ar1_and_random_walk():
    ac = cal.autocorrelations(cal.intraday_returns(make_bars(phi=-0.3, seed=2)), 3)
    assert ac[1] == pytest.approx(-0.3, abs=0.03)
    assert ac[2] == pytest.approx(0.09, abs=0.03)
    ac0 = cal.autocorrelations(cal.intraday_returns(make_bars(phi=0.0, seed=3)), 3)
    assert abs(ac0[1]) < 0.02


def test_variance_ratio_one_for_random_walk_below_one_for_mean_reversion():
    vr_rw, _ = cal.variance_ratio(cal.intraday_returns(make_bars(phi=0.0, seed=4)), 6)
    vr_mr, z = cal.variance_ratio(cal.intraday_returns(make_bars(phi=-0.3, seed=4)), 6)
    assert vr_rw == pytest.approx(1.0, abs=0.05)
    assert vr_mr < 0.8 and z < -5


def test_roll_recovers_a_known_bounce():
    # bounce of 0.10 on a price near 100 -> relative spread about 0.001
    bars = make_bars(n_days=300, step_sd=0.0001, bounce=0.10, seed=5)
    est = cal.roll_spread_relative(cal.intraday_returns(bars), bars["close"].mean())
    assert est == pytest.approx(0.001, rel=0.15)


def test_roll_is_nan_when_autocovariance_positive():
    bars = make_bars(phi=0.5, step_sd=0.001, seed=6)
    assert np.isnan(cal.roll_spread_relative(cal.intraday_returns(bars), 100.0))


def _hl_bars(spread, n=4000, vol=0.002, seed=0):
    rng = np.random.default_rng(seed)
    mid = 100 * np.exp(np.cumsum(rng.standard_normal(n) * vol))
    rng_hl = np.abs(rng.standard_normal(n)) * vol  # within-bar range from volatility
    high = mid * (1 + rng_hl / 2) * (1 + spread / 2)
    low = mid * (1 - rng_hl / 2) * (1 - spread / 2)
    return high, low


def test_corwin_schultz_zero_for_flat_bars_and_increases_with_spread():
    flat = np.full(50, 100.0)
    assert cal.corwin_schultz(flat, flat) == 0.0
    lo = cal.corwin_schultz(*_hl_bars(0.0005))
    hi = cal.corwin_schultz(*_hl_bars(0.004))
    assert 0 <= lo < hi


def test_corwin_schultz_respects_group_mask():
    h, l = _hl_bars(0.002, n=100)
    all_pairs = cal.corwin_schultz(h, l)
    none_ok = np.zeros(99, dtype=bool)
    none_ok[0] = True
    one_pair = cal.corwin_schultz(h, l, none_ok)
    assert one_pair != all_pairs


# ---------------------------------------------------------------- simulator parameters
def test_solve_k_round_trip_and_infeasible():
    g, s, T = 0.1, 2.0, 1.0
    k_true = 1.5
    target = g * s**2 * T / 2 + (2 / g) * np.log1p(g / k_true)
    assert cal.solve_k_for_spread(target, g, s, T) == pytest.approx(k_true, rel=1e-6)
    assert cal.solve_k_for_spread(g * s**2 * T / 2 * 0.9, g, s, T) is None


def test_calibrated_params_reproduce_reference_when_data_equals_reference():
    ref = SimParams()
    ref_spread = ref.gamma * ref.sigma**2 * ref.T / 2 + (2 / ref.gamma) * np.log1p(ref.gamma / ref.k)
    p, info = cal.calibrated_params(ref.s0, ref.sigma, ref_spread / ref.s0, ref)
    assert p.gamma == pytest.approx(ref.gamma, rel=1e-6)
    assert p.k == pytest.approx(ref.k, rel=1e-6)


def test_calibrated_params_match_target_spread_at_new_scale():
    p, info = cal.calibrated_params(50.0, 0.4, 0.0008)
    d = cal.dimensionless_scale(p)
    assert d["avg_AS_spread_price"] == pytest.approx(info["target_spread_price"], rel=0.01)
    assert p.s0 == 50.0 and p.sigma == 0.4


def test_default_params_have_a_daily_move_comparable_to_the_spread():
    d = cal.dimensionless_scale(SimParams())
    assert d["daily_move_over_spread"] == pytest.approx(1.34, abs=0.02)
    assert d["avg_AS_spread_bps_of_price"] > 100  # ~150 bps: not an ETF-like spread


# ---------------------------------------------------------------- EODHD client (no network)
class FakeClient(EodhdClient):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.urls = []

    def _fetch(self, url):
        self.urls.append(url)
        if "boom" in url:
            raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)
        if "intraday" in url:
            return [{"datetime": "2024-01-02 08:00:00", "open": 1, "high": 1, "low": 1,
                     "close": 1, "volume": 1}]
        return [{"date": "2024-01-02", "open": 1, "high": 1, "low": 1, "close": 1,
                 "adjusted_close": 1, "volume": 1}]


def test_find_key_from_env_and_file(tmp_path, monkeypatch):
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"market:\n  # eodhd_api_key: \"old\"\n  eodhd_api_key: \"{SECRET}\"  # x\n")
    assert find_key(cfg) == SECRET
    monkeypatch.setenv("EODHD_API_KEY", "fromenv")
    assert find_key(cfg) == "fromenv"


def test_find_key_missing_raises_without_leaking(tmp_path, monkeypatch):
    monkeypatch.delenv("EODHD_API_KEY", raising=False)
    cfg = tmp_path / "config.yaml"
    cfg.write_text("market:\n  other_key: abc\n")
    with pytest.raises(RuntimeError):
        find_key(cfg)


def test_cache_prevents_second_call_and_never_stores_the_key(tmp_path):
    c = FakeClient(SECRET, tmp_path / "raw")
    a = c.eod("EUNL.XETRA")
    b = c.eod("EUNL.XETRA")
    assert len(c.urls) == 1 and c.network_calls == 1
    assert a.equals(b)
    for f in (tmp_path / "raw").iterdir():
        assert SECRET not in f.name and SECRET not in f.read_text()


def test_failure_message_does_not_contain_the_key(tmp_path):
    c = FakeClient(SECRET, tmp_path / "raw")
    with pytest.raises(RuntimeError) as e:
        c._get("eod/boom", {"from": "2020-01-01"})
    assert SECRET not in str(e.value) and "403" in str(e.value)
    assert e.value.__cause__ is None  # no chained exception carrying the URL


def test_intraday_is_fetched_in_chunks(tmp_path):
    c = FakeClient(SECRET, tmp_path / "raw")
    c.intraday("EUNL.XETRA", "5m", "2024-01-01", "2024-07-01", chunk_days=90)
    assert len(c.urls) == 3  # 182 days / 90 -> 3 chunks


# ---------------------------------------------------------------- missing bars
def _with_nan_bars(bars, frac=0.05, seed=0):
    out = bars.copy()
    idx = np.random.default_rng(seed).choice(len(out), int(frac * len(out)), replace=False)
    out.loc[idx, ["open", "high", "low", "close"]] = np.nan
    out.loc[idx[: len(idx) // 2], "volume"] = np.nan
    return out


def test_clean_bars_drops_nan_prices_and_zero_fills_volume():
    dirty = _with_nan_bars(make_bars(n_days=10), 0.1)
    clean = cal.clean_bars(dirty)
    assert not clean[["open", "high", "low", "close"]].isna().any().any()
    assert not clean["volume"].isna().any()
    assert len(clean) < len(dirty)


def test_volatility_survives_missing_bars():
    # a few missing bars must not bias sigma: a return across a gap spans more intervals
    # but variance is additive. (Naive diff of a NaN-containing series would lose returns.)
    full = make_bars(n_days=250, seed=7)
    holey = _with_nan_bars(full, 0.05)
    s_full = cal.sigma_per_day(cal.intraday_returns(full), 100.0)
    s_holey = cal.sigma_per_day(cal.intraday_returns(holey), 100.0)
    assert s_holey == pytest.approx(s_full, rel=0.05)


def test_intraday_corwin_schultz_is_finite_with_missing_bars():
    bars = _with_nan_bars(make_bars(n_days=20, seed=8), 0.05)
    bars["high"] = bars["close"] * 1.0005
    bars["low"] = bars["close"] * 0.9995
    assert np.isfinite(cal.corwin_schultz_intraday(bars))


def test_corwin_schultz_ignores_nonfinite_pairs():
    h, l = _hl_bars(0.002, n=200)
    clean = cal.corwin_schultz(h, l)
    h2, l2 = h.copy(), l.copy()
    h2[50] = np.nan; l2[50] = np.nan
    assert np.isfinite(cal.corwin_schultz(h2, l2))
    assert cal.corwin_schultz(h2, l2) == pytest.approx(clean, rel=0.2)
