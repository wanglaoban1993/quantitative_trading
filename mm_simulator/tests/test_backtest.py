import numpy as np
import pytest

from mmsim.backtest import (build_events, fill_markouts, net_pnl, run_replay)

T = 1_000_000  # an arbitrary start time in ms


def ev(rows):
    """rows: ('q', t, bid, bq, ask, aq) or ('t', t, price, qty, taker_buy)."""
    qs = [r for r in rows if r[0] == "q"]
    ts = [r for r in rows if r[0] == "t"]
    return build_events(
        [r[1] for r in qs], [r[2] for r in qs], [r[3] for r in qs], [r[4] for r in qs],
        [r[5] for r in qs], [r[1] for r in ts], [r[2] for r in ts], [r[3] for r in ts],
        [r[4] for r in ts])


def book(t=0, bid=100.0, bq=5.0, ask=100.1, aq=5.0):
    return ("q", T + t, bid, bq, ask, aq)


def sell(t, price, qty):   # taker sells -> hits bids
    return ("t", T + t, price, qty, 0)


def buy(t, price, qty):    # taker buys -> lifts asks
    return ("t", T + t, price, qty, 1)


def go(rows, **kw):
    kw.setdefault("latency_ms", 0.0)
    kw.setdefault("max_inv", 100.0)
    return run_replay(ev(rows), size=1.0, **kw)


def test_events_are_time_ordered_with_trades_before_quotes_on_ties():
    e = ev([book(5), sell(5, 100.0, 1), book(0)])
    assert list(e["t"]) == [T, T + 5, T + 5]
    assert list(e["kind"]) == [1, 0, 1]


def test_queue_consumption_then_partial_fill():
    # our bid joins behind 5 displayed. A sell of 3 leaves 2 ahead; a second sell of 3
    # clears them and fills us for 1 (the whole order): queue model 2.
    rows = [book(0), book(1), sell(10, 100.0, 3), sell(20, 100.0, 3), book(30)]
    r = go(rows, queue_model=2)
    assert r["n_fills"] == 1 and r["fill_qty"][0] == pytest.approx(1.0)
    assert r["fill_px"][0] == pytest.approx(100.0)
    assert r["final_inventory"] == pytest.approx(1.0)


def test_no_fill_while_queue_ahead_remains():
    r = go([book(0), book(1), sell(10, 100.0, 3), sell(20, 100.0, 1.9), book(30)], queue_model=2)
    assert r["n_fills"] == 0


def test_optimistic_touch_model_fills_on_the_first_trade_at_our_price():
    r = go([book(0), book(1), sell(10, 100.0, 0.4), book(30)], queue_model=0)
    assert r["n_fills"] == 1 and r["fill_qty"][0] == pytest.approx(0.4)


def test_trade_through_our_price_fills_us_regardless_of_queue():
    r = go([book(0), book(1), sell(10, 99.9, 0.1), book(30)], queue_model=2)
    assert r["n_fills"] == 1 and r["fill_qty"][0] == pytest.approx(1.0)
    assert r["fill_px"][0] == pytest.approx(100.0)  # at OUR price, not the trade's


def test_cancellations_help_only_under_prorata():
    # displayed bid size drops 5 -> 1 with no trades (cancels). Then a sell of 1.5.
    rows = [book(0), book(1), book(5, bq=1.0), sell(10, 100.0, 1.5), book(30, bq=1.0)]
    pess = go(rows, queue_model=2)
    pro = go(rows, queue_model=1)
    # pessimistic: queue ahead clamped to displayed 1.0; sell of 1.5 clears it, fills 0.5
    assert pess["n_fills"] == 1 and pess["fill_qty"][0] == pytest.approx(0.5)
    # prorata: 4 cancelled of 5 -> queue ahead 5 * (1 - 4/5) = 1.0, same here
    assert pro["fill_qty"][0] == pytest.approx(0.5)
    # a larger drop that exceeds what the clamp alone achieves is not needed to see the
    # ordering: prorata never fills LESS than pessimistic
    assert pro["fill_qty"].sum() >= pess["fill_qty"].sum() - 1e-12


def test_sell_side_mirrors_buy_side():
    r = go([book(0), book(1), buy(10, 100.1, 5.0), buy(20, 100.1, 5.0), book(30)],
           queue_model=2, max_inv=100.0)
    sells = r["fill_side"] < 0
    assert sells.sum() == 1 and r["fill_px"][sells][0] == pytest.approx(100.1)


def test_latency_delays_the_post_and_a_trade_inside_the_window_misses_us():
    rows = [book(0), sell(10, 100.0, 50.0), book(200), sell(300, 100.0, 50.0), book(400)]
    fast = go(rows, queue_model=0, latency_ms=0.0)
    slow = go(rows, queue_model=0, latency_ms=100.0)
    # fast: posted at the first book, filled by the sell at +10; slow: not yet live at +10
    assert fast["fill_t"][0] == T + 10
    assert slow["fill_t"][0] == T + 300


def test_inventory_limit_stops_quoting_the_side_that_adds_inventory():
    rows = [book(0), book(1)] + [sell(10 * (i + 1), 100.0, 1.0) for i in range(4)] + [book(100)]
    r = go(rows, queue_model=0, max_inv=1.0)
    assert r["final_inventory"] == pytest.approx(1.0)  # never above max_inv


def test_gross_pnl_is_cash_plus_inventory_at_final_mid_and_fee_formula():
    # buy 1 at 100.0, final mid 100.05 -> gross 0.05; notional 100
    rows = [book(0), book(1), sell(10, 100.0, 1.0), book(100)]
    r = go(rows, queue_model=0, max_inv=1.0)
    assert r["gross_pnl"] == pytest.approx(0.05)
    assert r["notional"] == pytest.approx(100.0)
    assert net_pnl(r, 2.0) == pytest.approx(0.05 - 2.0e-4 * 100.0)
    assert r["break_even_fee_bps"] == pytest.approx(5.0)
    assert net_pnl(r, -1.0) == pytest.approx(0.05 + 1.0e-4 * 100.0)  # a rebate adds


def test_signal_cancels_the_side_about_to_be_hit():
    # bid size tiny vs ask size: imbalance strongly negative -> cancel the bid, keep the ask
    rows = [book(0, bq=1.0, aq=20.0), book(1, bq=1.0, aq=20.0), book(50, bq=1.0, aq=20.0),
            sell(100, 100.0, 5.0), book(120, bq=1.0, aq=20.0)]
    plain = go(rows, queue_model=0, strategy=0)
    sig = go(rows, queue_model=0, strategy=1, imb_thr=0.5)
    assert plain["n_fills"] == 1          # the bid was resting and got hit
    assert sig["n_fills"] == 0            # the signal had already withdrawn it


def test_signed_flow_signal_cancels_the_ask_after_heavy_buying():
    # a 30-unit buy prints BELOW our ask (it does not fill us) and builds buy-side flow;
    # the next buy at our ask then arrives. With the flow signal the ask is already gone.
    rows = [book(0), book(1), buy(20, 100.0, 30.0), book(30), buy(40, 100.1, 0.2), book(60)]
    off = go(rows, queue_model=0, strategy=1, flow_thr=np.inf, imb_thr=5.0, flow_tau_ms=5000)
    on = go(rows, queue_model=0, strategy=1, flow_thr=10.0, imb_thr=5.0, flow_tau_ms=5000)
    assert (off["fill_side"] < 0).sum() == 1 and off["fill_t"][0] == T + 40  # control: it fills
    assert (on["fill_side"] < 0).sum() == 0


def test_equity_is_recorded_each_interval():
    rows = [book(0)] + [book(30_000 * i) for i in range(1, 5)]
    r = go(rows, equity_every_ms=60_000.0, day_start_ms=T)
    assert len(r["equity"]) >= 2


def test_markout_signs_and_no_lookahead():
    mid = np.full(100, 100.0); mid[20:] = 101.0    # jump at bin 20 (t = 2.0 s)
    res = {"fill_t": np.array([T + 1000.0]), "fill_side": np.array([1.0]),
           "fill_px": np.array([100.0]), "fill_qty": np.array([1.0])}
    # horizon 1 s -> target 2.0 s -> reads bin 19 (before the jump): 0 gain
    assert fill_markouts(res, mid, T, 1.0) == pytest.approx(0.0)
    # horizon 1.2 s reads bin 21: a buy gains 1.0 when the mid rises
    assert fill_markouts(res, mid, T, 1.2) == pytest.approx(1.0)
    res["fill_side"] = np.array([-1.0])
    assert fill_markouts(res, mid, T, 1.2) == pytest.approx(-1.0)


def test_bad_queue_model_rejected():
    with pytest.raises(ValueError):
        go([book(0)], queue_model=3)


def test_placebo_preserves_trades_and_reanchors_to_the_new_mid():
    from mmsim.backtest import placebo_events
    # mid ramps 100 -> 110 over 100 grid bins (10 s). Trade at t=1s priced 0.2 BELOW the mid.
    mid = np.linspace(100.0, 110.0, 100)
    rows = [book(0)] + [("q", T + 100 * i, 99.9, 5.0, 100.1, 5.0) for i in range(1, 100)]
    mid_at_1s = mid[10 - 1]
    rows.append(("t", T + 1000, mid_at_1s - 0.2, 2.0, 0))
    e = build_events(*zip(*[(r[1], r[2], r[3], r[4], r[5]) for r in rows if r[0] == "q"]),
                     [T + 1000], [mid_at_1s - 0.2], [2.0], [0])
    p = placebo_events(e, mid, T, shift_ms=3000)
    tr = np.where(p["kind"] == 0)[0]
    assert len(tr) == 1 and p["b"][tr[0]] == 2.0 and p["c"][tr[0]] == 0   # size and side kept
    assert p["t"][tr[0]] == T + 4000
    # same distance (-0.2) from the mid at the NEW time (bin index 4000//100 - 1 = 39)
    assert p["a"][tr[0]] == pytest.approx(mid[39] - 0.2)
    assert np.all(np.diff(p["t"]) >= 0)


def test_placebo_drops_trades_shifted_past_the_last_quote():
    from mmsim.backtest import placebo_events
    mid = np.full(100, 100.0)
    e = build_events([T, T + 5000], [99.9, 99.9], [5, 5], [100.1, 100.1], [5, 5],
                     [T + 1000, T + 4500], [100.0, 100.0], [1.0, 1.0], [1, 1])
    p = placebo_events(e, mid, T, shift_ms=2000)
    assert (p["kind"] == 0).sum() == 1  # the trade at 4.5 s moved to 6.5 s > last quote


def test_score_signal_cancels_the_side_the_score_points_at():
    rows = [book(0), book(1), book(120), sell(150, 100.0, 5.0), book(160)]
    kw = dict(queue_model=0, strategy=2, signal_thr=0.5, day_start_ms=T)

    def sig(v):  # bin 0 (0-100 ms): no opinion; bin 1 (100-200 ms): v
        return np.array([np.nan, v, np.nan, np.nan])

    assert go(rows, queue_model=0, strategy=0)["n_fills"] == 1          # control: bid is hit
    assert go(rows, signal=sig(-0.9), **kw)["n_fills"] == 0             # price expected down: bid pulled
    assert go(rows, signal=sig(+0.9), **kw)["n_fills"] == 1             # price expected up: only ask pulled
    assert go(rows, signal=sig(-0.3), **kw)["n_fills"] == 1             # below the threshold
    assert go(rows, signal=np.full(4, np.nan), **kw)["n_fills"] == 1    # NaN: no opinion


def test_score_signal_uses_the_bin_that_contains_the_event_time():
    # the same -0.9 score, but in bin 2 (200-300 ms): the bid is still up at 150 ms and fills
    rows = [book(0), book(1), book(120), sell(150, 100.0, 5.0), book(160)]
    sig = np.array([np.nan, np.nan, -0.9, np.nan])
    r = go(rows, queue_model=0, strategy=2, signal_thr=0.5, day_start_ms=T, signal=sig)
    assert r["n_fills"] == 1


def test_strategy_two_needs_a_signal():
    with pytest.raises(ValueError):
        go([book(0), book(10)], strategy=2)


def test_keep_priority_pause_keeps_the_queue_place_that_a_cancel_would_lose():
    # a 5-unit sell eats the queue ahead (qa -> 0). The score then flags the bid (bin 1) and
    # clears (bin 2). A 0.2 sell afterwards fills a paused order (still at the front) but not
    # a cancelled-and-reposted one (back of a 5-unit queue).
    rows = [book(0), book(1), sell(50, 100.0, 5.0), book(60), book(110), book(220),
            sell(250, 100.0, 0.2), book(260)]
    sig = np.array([np.nan, -0.9, np.nan, np.nan])
    kw = dict(queue_model=1, strategy=2, signal_thr=0.5, day_start_ms=T, signal=sig)
    assert go(rows, queue_model=1, strategy=0)["n_fills"] == 1             # control: front of queue
    assert go(rows, **kw)["n_fills"] == 0                                  # cancel loses the place
    assert go(rows, keep_priority=True, **kw)["n_fills"] == 1              # pause keeps it


def test_pause_blocks_fills_while_the_signal_is_on_and_the_trade_still_eats_the_queue():
    rows = [book(0), book(1), book(110), sell(150, 100.0, 5.0), book(160), book(220),
            sell(250, 100.0, 0.2), book(260)]
    sig = np.array([np.nan, -0.9, np.nan, np.nan])      # on during the 5-unit sell, off later
    r = go(rows, queue_model=1, strategy=2, signal_thr=0.5, day_start_ms=T, signal=sig,
           keep_priority=True)
    assert r["n_fills"] == 1 and r["fill_t"][0] == T + 250   # the 150 ms trade was declined,
    # but it advanced the queue to the front, so the small trade after the pause fills


def test_keep_priority_without_a_signal_changes_nothing():
    rows = [book(0), book(1), sell(50, 100.0, 5.0), book(60), sell(70, 100.0, 1.0), book(80)]
    a = go(rows, queue_model=1, strategy=0)
    b = go(rows, queue_model=1, strategy=0, keep_priority=True)
    assert a["gross_pnl"] == b["gross_pnl"] and a["n_fills"] == b["n_fills"]
