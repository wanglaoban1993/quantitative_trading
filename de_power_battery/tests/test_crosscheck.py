import pandas as pd
import pytest

from depower import crosscheck


def _p(vals, start="2025-01-01"):
    return pd.DataFrame({"ts_utc": pd.date_range(start, periods=len(vals), freq="1h", tz="UTC"), "price_eur_mwh": vals})


def test_prices_identical_and_with_outlier():
    a = _p([10.0, 20.0, 30.0, 40.0])
    r = crosscheck.compare_prices(a, a.copy())
    assert r["n"] == 4 and r["share_diff_gt_tol"] == 0 and r["max_abs_diff"] == 0
    b = _p([10.0, 20.0, 99.0, 40.0])
    r = crosscheck.compare_prices(a, b)
    assert r["share_diff_gt_tol"] == pytest.approx(0.25) and r["max_abs_diff"] == pytest.approx(69.0)


def test_prices_report_unmatched_timestamps():
    r = crosscheck.compare_prices(_p([1.0, 2.0, 3.0]), _p([1.0, 2.0], start="2025-01-01"))
    assert r["n"] == 2 and r["only_in_a"] == 1 and r["only_in_b"] == 0


def test_series_ratio_and_corr():
    ts = pd.date_range("2025-06-01", periods=6, freq="1h", tz="UTC")
    b = pd.DataFrame({"ts_utc": ts, "mw": [0, 10, 20, 30, 20, 10.0]})
    a = b.assign(mw=b["mw"] * 1.1)
    c = crosscheck.compare_series(a, b)
    assert c["mean_ratio_a_over_b"] == pytest.approx(1.1) and c["corr"] == pytest.approx(1.0)
