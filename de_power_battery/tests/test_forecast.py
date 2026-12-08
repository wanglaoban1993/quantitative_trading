import numpy as np
import pandas as pd

from depower.battery.optimizer import Battery
from depower.forecast.features import FEATURE_SETS, GEN, build_features
from depower.forecast.model import walk_forward
from depower.forecast.strategy import common_days, evaluate


def _frame(days=200, seed=0):
    idx = pd.date_range("2024-01-01", periods=days * 24, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    h = np.arange(len(idx)) % 24
    solar = np.clip(np.sin((h - 6) / 12 * np.pi), 0, None) * 30000 * rng.uniform(0.3, 1.0, len(idx))
    wind = rng.uniform(2000, 25000, len(idx))
    load = 45000 + 8000 * np.sin(h / 24 * 2 * np.pi)
    price = 100 - 0.002 * (solar + wind - (load - 45000)) + rng.normal(0, 4, len(idx))
    return pd.DataFrame({"price": price, "solar": solar, "wind_onshore": wind * 0.8, "wind_offshore": wind * 0.2,
                         "load": load}, index=idx)


def test_features_for_day_d_do_not_depend_on_day_d_prices():
    f = _frame()
    base = build_features(f)
    d = pd.Timestamp("2024-03-10")
    f2 = f.copy()
    in_day = (f2.index >= pd.Timestamp("2024-03-10", tz="Europe/Berlin")) & \
             (f2.index < pd.Timestamp("2024-03-11", tz="Europe/Berlin"))
    f2.loc[in_day, "price"] += 500  # shock only day D's prices
    shocked = build_features(f2)
    cols = FEATURE_SETS["full"] + ["avg7", "lag24", "lag168"]
    rows = base["day"] == d
    pd.testing.assert_frame_equal(base.loc[rows, cols], shocked.loc[rows, cols])
    # sanity: the next day *does* see it (otherwise the test proves nothing)
    nxt = base["day"] == d + pd.Timedelta(days=1)
    assert not np.allclose(base.loc[nxt, "pd_mean"], shocked.loc[nxt, "pd_mean"])


def test_walk_forward_predictions_ignore_future_months():
    f = _frame(days=240)
    df = build_features(f)
    cols = FEATURE_SETS["lags_only"]
    first = "2024-06-01"
    base = walk_forward(df, cols, first_test=first, min_train_rows=500)
    f2 = f.copy()
    f2.loc[f2.index >= pd.Timestamp("2024-08-01", tz="Europe/Berlin"), "price"] += 300  # change the future
    alt = walk_forward(build_features(f2), cols, first_test=first, min_train_rows=500)
    june_july = base.index < pd.Timestamp("2024-08-01", tz="Europe/Berlin")
    pd.testing.assert_series_equal(base[june_july], alt.reindex(base.index)[june_july])


def test_evaluate_perfect_forecast_equals_perfect_and_bad_forecast_is_worse():
    f = _frame(days=40)
    df = build_features(f)
    bat = Battery(power_mw=10, energy_mwh=20)
    preds = {"oracle": df["price"], "flat": pd.Series(50.0, index=df.index)}
    rev, pts = evaluate(df, preds, bat)
    assert np.allclose(rev["oracle"], rev["perfect"])
    assert rev["flat"].sum() <= rev["perfect"].sum() + 1e-6
    assert len(common_days(df, preds)) == len(rev)


def test_paired_block_bootstrap():
    from depower.forecast.strategy import paired_block_bootstrap

    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(100, 20, 300))
    same = paired_block_bootstrap(x, x)
    assert same["mean"] == 0 and same["lo"] == 0 and same["hi"] == 0
    better = paired_block_bootstrap(x + 5 + rng.normal(0, 1, 300), x)
    assert better["lo"] > 0 and 4 < better["mean"] < 6


def _frame_with_actuals(days=60):
    f = _frame(days=days)
    rng = np.random.default_rng(5)
    for c in GEN:
        f[f"{c}_act"] = f[c] * rng.uniform(0.9, 1.1, len(f))
    return f


def _berlin(day):
    return pd.Timestamp(day, tz="Europe/Berlin")


def test_a48_features_ignore_actuals_of_day_d_and_d_minus_1():
    from depower.forecast.features import A48_FEATURES

    f = _frame_with_actuals()
    base = build_features(f)
    d = pd.Timestamp("2024-02-20")
    rows = base["day"] == d
    for shock_day, must_change in (("2024-02-20", False), ("2024-02-19", False), ("2024-02-18", True)):
        f2 = f.copy()
        m = (f2.index >= _berlin(shock_day)) & (f2.index < _berlin(shock_day) + pd.Timedelta(days=1))
        for c in GEN:
            f2.loc[m, f"{c}_act"] += 10000
        alt = build_features(f2)
        same = np.allclose(base.loc[rows, A48_FEATURES].to_numpy(), alt.loc[rows, A48_FEATURES].to_numpy())
        assert same != must_change, shock_day


def test_noise_is_deterministic_touches_only_wind_solar_and_k0_is_identity():
    f = _frame_with_actuals()
    base = build_features(f)
    assert build_features(f, noise_k=0.0).equals(base)
    a, b = build_features(f, noise_k=1.0, seed=3), build_features(f, noise_k=1.0, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert np.allclose(a["load"].fillna(0), base["load"].fillna(0))
    assert np.allclose(a["price"].fillna(0), base["price"].fillna(0))
    assert not np.allclose(a["solar"].fillna(0), base["solar"].fillna(0))
    assert (a["solar"].dropna() >= 0).all()
