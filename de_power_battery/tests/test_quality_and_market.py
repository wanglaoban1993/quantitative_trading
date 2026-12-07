import pandas as pd
import pytest

from depower import quality
from depower.analysis import market


def _prices(ts, vals, res):
    return pd.DataFrame({"ts_utc": ts, "price_eur_mwh": vals, "resolution_min": res})


def test_find_gaps_and_duplicates():
    ts = pd.Series(pd.to_datetime(["2025-01-01 00:00", "2025-01-01 01:00", "2025-01-01 04:00", "2025-01-01 04:00"], utc=True))
    gaps = quality.find_gaps(ts, 60)
    assert len(gaps) == 1 and gaps["missing_steps"].iloc[0] == 2
    assert quality.count_duplicates(ts) == 1


def test_dst_days_have_23_and_25_hours():
    ts = pd.Series(pd.date_range("2025-03-29", "2025-11-01", freq="1h", tz="UTC"))
    lengths = quality.dst_day_lengths(ts, 60)
    assert lengths[pd.Timestamp("2025-03-30").date()] == 23
    assert lengths[pd.Timestamp("2025-10-26").date()] == 25


def test_negative_hours_weights_by_duration():
    ts60 = pd.date_range("2024-06-01", periods=3, freq="1h", tz="UTC")
    ts15 = pd.date_range("2025-06-01", periods=4, freq="15min", tz="UTC")
    df = pd.concat([_prices(ts60, [-1, 5, -2], 60), _prices(ts15, [-1, -1, 5, 5], 15)])
    neg = market.negative_price_hours(df, "YS")
    assert neg.iloc[0] == pytest.approx(2.0)   # 2 hourly steps
    assert neg.iloc[1] == pytest.approx(0.5)   # 2 quarter-hours


def test_capture_rate_below_one_when_solar_hits_low_prices():
    ts = pd.date_range("2025-06-01", periods=24, freq="1h", tz="UTC")
    price = [100.0] * 8 + [20.0] * 8 + [100.0] * 8
    solar = [0.0] * 8 + [50.0] * 8 + [0.0] * 8
    cap = market.solar_capture_rate(
        pd.DataFrame({"ts_utc": ts, "price_eur_mwh": price}),
        pd.DataFrame({"ts_utc": ts, "mw": solar}),
        "MS",
    )
    assert cap["capture_rate"].iloc[0] == pytest.approx(20.0 / (sum(price) / 24))
