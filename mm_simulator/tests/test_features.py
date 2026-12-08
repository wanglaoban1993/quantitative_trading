import numpy as np

from mmsim.backtest import build_events
from mmsim.features import FEATURE_NAMES, WARMUP_S, auc, build_day, direction_auc

T0 = 1_000_000.0
NB = 1500  # 150 s of 100 ms bins
IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


def events(quotes, trades=()):
    """quotes: (t_ms_after_start, bid, bq, ask, aq); trades: (t, price, qty, taker_buy)."""
    q = list(quotes); tr = list(trades)
    return build_events([T0 + x[0] for x in q], [x[1] for x in q], [x[2] for x in q],
                        [x[3] for x in q], [x[4] for x in q],
                        [T0 + x[0] for x in tr], [x[1] for x in tr], [x[2] for x in tr],
                        [x[3] for x in tr])


def steady(bid=100.0, bq=3.0, ask=100.02, aq=1.0, n=NB):
    return [(100 * i + 10, bid, bq, ask, aq) for i in range(n)]


def day(ev, **kw):
    return build_day(ev, T0, n_bins=NB, **kw)


def test_feature_values_on_a_steady_book():
    X = day(events(steady()))["X"]
    row = X[700]
    assert row[IDX["spread_ticks"]] == np.float32(2.0)
    assert abs(row[IDX["imb"]] - 0.5) < 1e-6
    assert abs(row[IDX["micro_bps"]] - 0.005 / 100.01 * 1e4) < 1e-3
    assert abs(row[IDX["ret_1s_bps"]]) < 1e-9 and row[IDX["vol_10s_bps"]] < 1e-6


def test_warmup_rows_are_missing():
    X = day(events(steady()))["X"]
    assert np.isnan(X[: WARMUP_S * 10]).all()
    assert np.isfinite(X[700]).all()


def test_signed_flow_features_use_only_the_window_before_the_bin():
    # bins 690..699 are the second before bin 700: buy 2, sell 1 inside it, a big sell inside
    # bin 700 itself must NOT show up in bin 700's row
    trades = [(69_010, 100.02, 2.0, 1), (69_510, 100.0, 1.0, 0), (70_010, 100.0, 50.0, 0)]
    X = day(events(steady(), trades))["X"]
    assert abs(X[700, IDX["flow_imb_1s"]] - 1.0 / 3.0) < 1e-6
    assert X[700, IDX["ntr_1s"]] == 2
    assert X[701, IDX["flow_imb_1s"]] < 0  # one bin later the big sell is in the window


def test_features_have_no_lookahead():
    rng = np.random.default_rng(0)
    q = [(100 * i + 10, 100 + 0.01 * k, 1 + rng.random() * 5, 100.01 + 0.01 * k, 1 + rng.random() * 5)
         for i, k in enumerate(np.cumsum(rng.integers(-1, 2, NB)))]
    tr = [(int(t), 100.0, 1.0, int(rng.integers(0, 2))) for t in rng.integers(0, NB * 100 - 1, 400)]
    g0 = 900
    base = day(events(q, tr))["X"]
    # change everything that happens from the start of bin g0 on
    q2 = [x if x[0] < g0 * 100 else (x[0], x[1] + 5, x[2] * 3, x[3] + 5, x[4] * 3) for x in q]
    tr2 = [x if x[0] < g0 * 100 else (x[0], x[1] + 5, x[2] * 7, 1 - x[3]) for x in tr]
    alt = day(events(q2, tr2))["X"]
    assert np.array_equal(base[: g0 + 1], alt[: g0 + 1], equal_nan=True)  # row g0 = state before it
    assert not np.array_equal(base[g0 + 5 : g0 + 40], alt[g0 + 5 : g0 + 40], equal_nan=True)


def test_labels_follow_the_mid_one_second_ahead():
    up = steady(n=1000) + [(100 * i + 10, 101.0, 3.0, 101.02, 1.0) for i in range(1000, NB)]
    # the jump quote at 100_010 ms sits in bin 1000, so the mid of bin 1001's start is new
    y = day(events(up))["y"]
    assert y[995] == 1 and y[500] == 0 and y[1100] == 0  # flat is its own class, not missing
    down = steady(n=1000) + [(100 * i + 10, 99.0, 3.0, 99.02, 1.0) for i in range(1000, NB)]
    assert day(events(down))["y"][995] == -1


def test_auc_matches_pairwise_definition():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300).astype(float); s = rng.integers(0, 6, 300).astype(float) + y * 0.8
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert abs(auc(y, s) - brute) < 1e-12
    assert auc(np.array([0, 1.0]), np.array([1.0, 1.0])) == 0.5
    assert auc(np.array([0, 0, 1, 1.0]), np.array([1, 2, 3, 4.0])) == 1.0
    assert auc(np.array([0, 0, 1, 1.0]), np.array([4, 3, 2, 1.0])) == 0.0
    assert np.isnan(auc(np.ones(3), np.arange(3.0)))


def test_direction_auc_ignores_flat_rows():
    y = np.array([1, -1, 0, 0, 1, -1.0]); s = np.array([0.9, -0.9, 5.0, -5.0, 0.2, -0.2])
    assert direction_auc(y, s) == 1.0   # the large scores on flat rows play no role
