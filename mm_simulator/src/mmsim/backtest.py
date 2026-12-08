"""Level-1 queue-aware replay backtest of a passive market maker.

Replays real top-of-book updates and trades in time order and runs a quoting rule inside
them. WHAT IS MODELLED:
  * our resting orders sit at the best bid / best ask, with a queue position;
  * a taker order at our price consumes the queue ahead before it fills us; a taker that
    trades THROUGH our price fills us in full;
  * order actions (post, cancel, replace) take effect `latency_ms` after the decision, and
    we can be filled meanwhile;
  * inventory limit, signal-based cancelling, fees (applied afterwards, see below).

WHAT IS NOT (and matters):
  * only the top of the book is known, so we can only quote AT the touch. Deeper queues are
    unobservable;
  * queue ahead of us can shrink through cancellations, which the data show only as a drop
    in displayed size. Three bounds are offered (queue_model):
        0 touch    any trade at our price fills us, queue ignored (optimistic upper bound)
        1 prorata  a cancellation removes size ahead of us in proportion to its share
        2 pessimistic  every displayed order stays ahead of us, cancels never help
  * our own orders do not change what others do, and our fills do not reduce the taker's
    remaining size;
  * the data are one asset over a few days of early 2024.

FEES are not simulated inside the loop. Gross PnL and traded notional are returned; the
net PnL at any maker fee is  gross - fee_bps * 1e-4 * notional  and the break-even fee is
gross / notional.

Event stream: columns t (ms), kind (0 trade, 1 quote), a, b, c, d.
  trade: a price, b quantity, c taker_buy (1/0)
  quote: a best bid, b bid qty, c best ask, d ask qty
Trades sort before quotes at equal time (the book update reports the trade's aftermath).
"""
from __future__ import annotations

import numba as nb
import numpy as np

TRADE, QUOTE = 0, 1


def build_events(q_t, q_bid, q_bq, q_ask, q_aq, t_t, t_px, t_qty, t_buy) -> dict:
    """Merge quotes and trades into one time-ordered stream (trades first on ties)."""
    nq, nt = len(q_t), len(t_t)
    t = np.concatenate([np.asarray(q_t, float), np.asarray(t_t, float)])
    kind = np.concatenate([np.ones(nq, np.int8), np.zeros(nt, np.int8)])
    a = np.concatenate([q_bid, t_px]).astype(float)
    b = np.concatenate([q_bq, t_qty]).astype(float)
    c = np.concatenate([q_ask, np.asarray(t_buy, float)]).astype(float)
    d = np.concatenate([q_aq, np.zeros(nt)]).astype(float)
    order = np.lexsort((kind, t))
    return {"t": t[order], "kind": kind[order], "a": a[order], "b": b[order],
            "c": c[order], "d": d[order]}


@nb.njit(cache=True)
def _replay(t_, kind_, a_, b_, c_, d_, size, max_inv, lat, qmodel, strat, imb_thr, flow_thr,
            flow_tau, eq_every, day_start, sig, sig_ms, sig_thr, pause_mode):
    n = t_.shape[0]
    ntr = 0
    for i in range(n):
        if kind_[i] == 0:
            ntr += 1
    f_t = np.empty(ntr + 2); f_side = np.empty(ntr + 2); f_px = np.empty(ntr + 2)
    f_qty = np.empty(ntr + 2); f_mid = np.empty(ntr + 2)
    nf = 0
    n_eq = int((t_[n - 1] - day_start) // eq_every) + 2
    eq = np.full(n_eq, np.nan)
    eq_i = 0
    next_eq = day_start + eq_every

    have = False
    bid_px = 0.0; bid_q = 0.0; ask_px = 0.0; ask_q = 0.0
    act = np.zeros(2, np.bool_); px = np.zeros(2); qa = np.zeros(2); rem = np.zeros(2)
    pk = np.zeros(2, np.int64); pt = np.zeros(2); pp = np.zeros(2)
    hold = np.zeros(2, np.bool_)  # pause_mode only: order stays in the queue but cannot fill
    v_bid = 0.0; v_ask = 0.0
    F = 0.0; F_t = t_[0]
    cash = 0.0; inv = 0.0; notional = 0.0; n_orders = 0

    for i in range(n):
        t = t_[i]
        if have:  # pending actions whose time has come take effect at the current book
            for s in range(2):
                if pk[s] != 0 and pt[s] <= t:
                    if pk[s] == 1:
                        act[s] = False; hold[s] = False
                    elif pk[s] == 3:
                        hold[s] = True
                    elif pk[s] == 4:
                        hold[s] = False
                    else:
                        act[s] = True; px[s] = pp[s]; rem[s] = size
                        if s == 0:
                            qa[s] = 0.0 if bid_px < px[s] else bid_q
                        else:
                            qa[s] = 0.0 if ask_px > px[s] else ask_q
                    pk[s] = 0

        if kind_[i] == 0:
            price = a_[i]; q = b_[i]; tb = c_[i] > 0.5
            F = F * np.exp(-(t - F_t) / flow_tau) + (q if tb else -q)
            F_t = t
            mid_now = (bid_px + ask_px) / 2.0
            if (not tb) and act[0]:  # taker sells into our bid
                pb = px[0]; fill = 0.0
                if price < pb - 1e-9:
                    fill = rem[0]; qa[0] = 0.0
                elif price <= pb + 1e-9:
                    if qmodel == 0:
                        fill = min(rem[0], q)
                    elif qa[0] >= q:
                        qa[0] -= q
                    else:
                        fill = min(rem[0], q - qa[0]); qa[0] = 0.0
                if hold[0]:
                    fill = 0.0  # paused: the trade reaches the front of the queue but we decline
                if fill > 0.0:
                    rem[0] -= fill; cash -= pb * fill; inv += fill; notional += pb * fill
                    f_t[nf] = t; f_side[nf] = 1.0; f_px[nf] = pb; f_qty[nf] = fill
                    f_mid[nf] = mid_now; nf += 1
                    if rem[0] <= 1e-12:
                        act[0] = False
            if tb and act[1]:  # taker buys from our ask
                pa = px[1]; fill = 0.0
                if price > pa + 1e-9:
                    fill = rem[1]; qa[1] = 0.0
                elif price >= pa - 1e-9:
                    if qmodel == 0:
                        fill = min(rem[1], q)
                    elif qa[1] >= q:
                        qa[1] -= q
                    else:
                        fill = min(rem[1], q - qa[1]); qa[1] = 0.0
                if hold[1]:
                    fill = 0.0
                if fill > 0.0:
                    rem[1] -= fill; cash += pa * fill; inv -= fill; notional += pa * fill
                    f_t[nf] = t; f_side[nf] = -1.0; f_px[nf] = pa; f_qty[nf] = fill
                    f_mid[nf] = mid_now; nf += 1
                    if rem[1] <= 1e-12:
                        act[1] = False
            if have:
                if (not tb) and abs(price - bid_px) < 1e-9:
                    v_bid += q
                if tb and abs(price - ask_px) < 1e-9:
                    v_ask += q
        else:
            nbp = a_[i]; nbq = b_[i]; nap = c_[i]; naq = d_[i]
            if have and qmodel != 0:
                if act[0]:
                    if nbp == px[0]:
                        if bid_px == nbp:
                            canc = max(0.0, (bid_q - nbq) - v_bid)
                            if qmodel == 1 and bid_q > 0.0:
                                qa[0] = max(0.0, qa[0] - canc * qa[0] / bid_q)
                        qa[0] = min(qa[0], nbq)
                    elif nbp < px[0]:
                        qa[0] = 0.0
                if act[1]:
                    if nap == px[1]:
                        if ask_px == nap:
                            canc = max(0.0, (ask_q - naq) - v_ask)
                            if qmodel == 1 and ask_q > 0.0:
                                qa[1] = max(0.0, qa[1] - canc * qa[1] / ask_q)
                        qa[1] = min(qa[1], naq)
                    elif nap > px[1]:
                        qa[1] = 0.0
            bid_px = nbp; bid_q = nbq; ask_px = nap; ask_q = naq
            have = True; v_bid = 0.0; v_ask = 0.0

        if have:
            mid = (bid_px + ask_px) / 2.0
            while eq_i < n_eq and t >= next_eq:
                eq[eq_i] = cash + inv * mid; eq_i += 1; next_eq += eq_every
            tot = bid_q + ask_q
            imb = (bid_q - ask_q) / tot if tot > 0.0 else 0.0
            Fn = F * np.exp(-(t - F_t) / flow_tau)
            bid_tox = False; ask_tox = False
            if strat == 2:  # external score on a time grid, known at the START of its bin
                sb = int(np.floor((t - day_start) / sig_ms))
                if sb >= 0 and sb < sig.shape[0]:
                    sv = sig[sb]
                    if sv == sv:  # NaN means no opinion
                        if sv > sig_thr:
                            ask_tox = True   # price expected up: the ask would be picked off
                        elif sv < -sig_thr:
                            bid_tox = True
            if strat == 1:
                if imb < -imb_thr or Fn < -flow_thr:
                    bid_tox = True
                if imb > imb_thr or Fn > flow_thr:
                    ask_tox = True
            bid_ok = (inv < max_inv - 1e-9) and (pause_mode == 1 or not bid_tox)
            ask_ok = (inv > -max_inv + 1e-9) and (pause_mode == 1 or not ask_tox)
            for s in range(2):
                if pk[s] == 0:
                    ok = bid_ok if s == 0 else ask_ok
                    tgt = bid_px if s == 0 else ask_px
                    if act[s]:
                        if not ok:
                            pk[s] = 1; pt[s] = t + lat; n_orders += 1
                        elif px[s] != tgt:
                            pk[s] = 2; pt[s] = t + lat; pp[s] = tgt; n_orders += 1
                        elif pause_mode == 1:
                            tox = bid_tox if s == 0 else ask_tox
                            if tox and not hold[s]:
                                pk[s] = 3; pt[s] = t + lat
                            elif (not tox) and hold[s]:
                                pk[s] = 4; pt[s] = t + lat
                    elif ok:
                        pk[s] = 2; pt[s] = t + lat; pp[s] = tgt; n_orders += 1

    last_mid = (bid_px + ask_px) / 2.0
    return (cash, inv, last_mid, notional, nf, n_orders, eq, f_t[:nf], f_side[:nf], f_px[:nf],
            f_qty[:nf], f_mid[:nf])


def run_replay(ev: dict, size: float = 1.0, max_inv: float = 5.0, latency_ms: float = 50.0,
               queue_model: int = 2, strategy: int = 0, imb_thr: float = 2.0,
               flow_thr: float = np.inf, flow_tau_ms: float = 2000.0,
               equity_every_ms: float = 60_000.0, day_start_ms: float | None = None,
               signal: np.ndarray | None = None, signal_grid_ms: float = 100.0,
               signal_thr: float = 0.0, keep_priority: bool = False) -> dict:
    """Run one replay. strategy 0: always quote the touch; 1: also cancel the side that a
    signal says is about to be hit (order-book imbalance beyond imb_thr, or recent signed
    taker flow beyond flow_thr within an exponential window flow_tau_ms); 2: cancel by an
    external score. `signal[b]` is the score for the grid bin b that starts at
    day_start_ms + b * signal_grid_ms; it must be computed from information BEFORE the bin
    starts (the engine does not check that). Score > signal_thr cancels the ask (price
    expected up), score < -signal_thr cancels the bid, NaN means no opinion.

    keep_priority=True is a COUNTERFACTUAL, not something an exchange offers: instead of
    cancelling, the signal only pauses the side (no fills allowed) and the order keeps its place
    in the queue, which keeps advancing. It measures how much of a signal's value is lost to
    re-posting at the back of the queue. Orders are still really cancelled for the inventory
    limit and re-priced (back of the queue) when the touch moves."""
    if queue_model not in (0, 1, 2):
        raise ValueError("queue_model must be 0, 1 or 2")
    if strategy == 2 and signal is None:
        raise ValueError("strategy 2 needs a signal array")
    sig = np.zeros(0) if signal is None else np.ascontiguousarray(signal, dtype=np.float64)
    t0 = float(ev["t"][0]) if day_start_ms is None else float(day_start_ms)
    (cash, inv, mid, notional, nf, n_orders, eq, ft, fs, fp, fq, fm) = _replay(
        ev["t"], ev["kind"], ev["a"], ev["b"], ev["c"], ev["d"], float(size), float(max_inv),
        float(latency_ms), int(queue_model), int(strategy), float(imb_thr), float(flow_thr),
        float(flow_tau_ms), float(equity_every_ms), t0, sig, float(signal_grid_ms),
        float(signal_thr), 1 if keep_priority else 0)
    gross = cash + inv * mid
    return {"gross_pnl": gross, "final_inventory": inv, "final_mid": mid,
            "notional": notional, "n_fills": int(nf), "n_orders": int(n_orders),
            "equity": eq[~np.isnan(eq)], "fill_t": ft, "fill_side": fs, "fill_px": fp,
            "fill_qty": fq, "fill_mid": fm,
            "break_even_fee_bps": 1e4 * gross / notional if notional > 0 else float("nan")}


def net_pnl(res: dict, fee_bps: float) -> float:
    """Net PnL at a maker fee in bps of notional (negative fee = rebate)."""
    return res["gross_pnl"] - fee_bps * 1e-4 * res["notional"]


def fill_markouts(res: dict, mid_grid: np.ndarray, day_start_ms: float, horizon_s: float,
                  grid_ms: int = 100) -> float:
    """Mean per-unit PnL of the fills if marked to the mid horizon_s later (maker's
    perspective: buy fills gain when the mid rises). Weighted by fill quantity. Reads the
    grid bin BEFORE t + h (no look-ahead). NaN if there are no usable fills."""
    t = res["fill_t"] - day_start_ms
    idx = ((t + horizon_s * 1000) // grid_ms - 1).astype(int)
    ok = (idx >= 0) & (idx < len(mid_grid))
    if not ok.any():
        return float("nan")
    pnl = res["fill_side"][ok] * (mid_grid[idx[ok]] - res["fill_px"][ok])
    return float(np.average(pnl, weights=res["fill_qty"][ok]))


def placebo_events(ev: dict, mid_grid: np.ndarray, day_start_ms: float, shift_ms: float,
                   grid_ms: int = 100) -> dict:
    """Decouple trades from the local book. Every trade keeps its size, its side, and its
    price DISTANCE from the mid, but is moved `shift_ms` later and re-anchored to the mid at
    the new time. Quotes are untouched. Fills then carry no information about the
    book or the next price move, so a markout-based loss disappears; what remains is the
    cost of latency and stale quotes. Trades shifted past the last quote are dropped."""
    out = {k: v.copy() for k, v in ev.items()}
    tr = np.where(out["kind"] == TRADE)[0]
    t_old = out["t"][tr]

    def mid_at(t):
        return mid_grid[np.clip(((t - day_start_ms) // grid_ms).astype(int) - 1, 0,
                                len(mid_grid) - 1)]

    dist = out["a"][tr] - mid_at(t_old)
    t_new = t_old + shift_ms
    keep = t_new < out["t"].max() - 1000
    out["t"][tr] = t_new
    out["a"][tr] = mid_at(t_new) + dist
    drop = np.ones(len(out["t"]), bool)
    drop[tr[~keep]] = False
    out = {k: v[drop] for k, v in out.items()}
    order = np.lexsort((out["kind"], out["t"]))
    return {k: v[order] for k, v in out.items()}
