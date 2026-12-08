import numpy as np
import pytest

lgb = pytest.importorskip("lightgbm")

from mmsim import mlsignal as ms
from mmsim.backtest import build_events
from mmsim.features import FEATURE_NAMES, auc, build_day

FAST = dict(min_data_in_leaf=20, num_threads=2)


def fake_days(names, n=6000, seed=0):
    """Feature tables where the label (down / flat / up) depends on the 'imb' column + noise."""
    out = {}
    for k, d in enumerate(names):
        rng = np.random.default_rng(seed + k)
        X = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
        z = X[:, FEATURE_NAMES.index("imb")] + rng.normal(size=n)
        y = np.where(z > 0.7, 1.0, np.where(z < -0.7, -1.0, 0.0)).astype(np.float32)
        X[:700] = np.nan                       # incomplete rows must be skipped
        out[d] = {"X": X, "y": y}
    return out


def test_walk_forward_never_trains_on_the_future_or_on_itself():
    days = ["d1", "d2", "d3", "d4", "d5"]
    scores, metrics, imp = ms.walk_forward(fake_days(days), days, n_train=3, stride=2,
                                           params=FAST, n_trees=30)
    trained = {r.day: r.trained_on.split(",") for r in metrics.itertuples()}
    for d in ("d1", "d2", "d3"):                     # out-of-fold: other train days only
        assert d not in trained[d] and set(trained[d]) <= {"d1", "d2", "d3"}
    assert trained["d4"] == ["d1", "d2", "d3"]       # test days: strictly earlier days
    assert trained["d5"] == ["d1", "d2", "d3", "d4"]
    assert (metrics["auc_model"] > 0.7).all()        # the planted signal is found
    assert abs(imp.iloc[-1].sum() - 1.0) < 1e-9 and imp.iloc[-1].idxmax() == "imb"


def test_scores_are_nan_where_features_are_incomplete_and_bounded_elsewhere():
    days = ["a", "b", "c"]
    feats = fake_days(days)
    scores, _, _ = ms.walk_forward(feats, days, n_train=2, stride=2, params=FAST, n_trees=20)
    s = scores["c"]
    assert np.isnan(s[:700]).all() and np.isfinite(s[700:]).all()
    assert (np.abs(s[700:]) < 1).all()


def test_need_two_train_days():
    with pytest.raises(ValueError):
        ms.walk_forward(fake_days(["a", "b"]), ["a", "b"], n_train=1)


# ---- end to end: an oracle score must help the replay, a shifted one must not --------------
NB = 6000   # 10 minutes of 100 ms bins
T0 = 5_000_000.0


def synthetic_day(seed):
    rng = np.random.default_rng(seed)
    k = 300_000 + np.cumsum(rng.choice([-1, 0, 1], NB, p=[0.3, 0.4, 0.3]))   # mid in ticks
    qt = T0 + 100 * np.arange(NB) + 5.0
    bid = k * 0.01
    n_tr = 3000
    tt = T0 + np.sort(rng.uniform(0, NB * 100 - 200, n_tr))
    g = ((tt - T0) // 100).astype(int)
    buy = rng.integers(0, 2, n_tr)
    px = np.where(buy == 1, bid[g] + 0.01, bid[g])
    ev = build_events(qt, bid, np.full(NB, 4.0), bid + 0.01, np.full(NB, 4.0), tt, px,
                      np.full(n_tr, 1.0), buy)
    f = build_day(ev, T0, n_bins=NB)
    return ev, f, (f["mid"][:NB])


def test_oracle_score_improves_edge_per_notional_and_shifted_oracle_does_not():
    days = ["x", "y"]
    EV, MID, DS, SC = {}, {}, {}, {}
    for i, d in enumerate(days):
        EV[d], f, MID[d] = synthetic_day(i)
        DS[d] = T0
        SC[d] = (0.9 * np.nan_to_num(f["y"])).astype(np.float32)
    kw = dict(latency_ms=0.0, queue_model=0)
    base = ms.run_days(EV, MID, DS, days, 1.0, 2.0, strategy=0, **kw)
    orc = ms.run_days(EV, MID, DS, days, 1.0, 2.0, signals=SC, strategy=2, signal_thr=0.5, **kw)
    shifted = {d: np.roll(SC[d], 3000) for d in days}
    plc = ms.run_days(EV, MID, DS, days, 1.0, 2.0, signals=shifted, strategy=2,
                      signal_thr=0.5, **kw)
    assert base["fills"] > 100 and orc["fills"] < base["fills"]
    assert orc["break_even_fee_bps"] > base["break_even_fee_bps"] + 0.02  # sign convention right
    assert plc["break_even_fee_bps"] < orc["break_even_fee_bps"] - 0.02   # placebo is not it


def test_threshold_choice_respects_activity_floor_and_prefers_edge_not_gross():
    days = ["x", "y"]
    EV, MID, DS, SC = {}, {}, {}, {}
    for i, d in enumerate(days):
        EV[d], f, MID[d] = synthetic_day(10 + i)
        DS[d] = T0
        SC[d] = (0.9 * np.nan_to_num(f["y"])).astype(np.float32)
    thr, grid, base = ms.choose_threshold(EV, MID, DS, SC, days, 1.0, 2.0, 0.0, 0,
                                          quantiles=(0.0, 0.5), min_activity=0.2)
    assert (grid["fills_vs_always"] >= 0).all() and 0 <= thr <= 0.9 and grid["break_even_fee_bps"].max() == grid.loc[grid["thr"] == thr, "break_even_fee_bps"].max()
    ev = ms.evaluate(EV, MID, DS, SC, days, thr, 1.0, 2.0, latencies=(0,), queue_models=(0,),
                     placebo_shift_bins=3000)
    assert list(ev["strategy"]) == ["always quote", "ML cancel", "ML placebo (score shifted 1 h)"]


def test_fills_by_danger_orders_markouts_for_an_oracle_and_not_for_noise():
    ev, f, mid = synthetic_day(3)
    from mmsim.backtest import run_replay
    res = run_replay(ev, size=1.0, max_inv=1000.0, latency_ms=0.0, queue_model=0, day_start_ms=T0)
    orc = (0.9 * np.nan_to_num(f["y"])).astype(np.float32)
    d = ms.fills_by_danger(res, orc, mid, T0)
    assert d["markout_bps"].iloc[0] > d["markout_bps"].iloc[-1] + 0.05   # safest vs most endangered
    noise = np.random.default_rng(0).normal(size=len(orc)).astype(np.float32)
    n = ms.fills_by_danger(res, noise, mid, T0)
    assert abs(n["markout_bps"].iloc[0] - n["markout_bps"].iloc[-1]) < 0.5 * abs(
        d["markout_bps"].iloc[0] - d["markout_bps"].iloc[-1])
