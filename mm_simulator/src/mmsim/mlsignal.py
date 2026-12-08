"""Walk-forward training of a mid-price direction model (LightGBM) and its use as a cancel
signal inside the replay backtest.

Protocol (days are whole UTC days, never shuffled):
  * "train" days get out-of-fold scores: the model that scores day d is trained on the OTHER
    train days. These scores are used only to choose the cancel threshold.
  * "test" days are scored by a model trained on every EARLIER day (expanding window).
  * Hyperparameters are fixed in advance (no tuning on any score that is later reported).
Model: 3-class LightGBM (mid down / unchanged / up after `horizon`). Score
s = P(up) - P(down), in (-1, 1): it is small both when the direction is unclear and when no
move is likely. s > thr cancels the ask, s < -thr the bid. Rows whose features are incomplete get NaN, which the engine treats as "no opinion".
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import backtest as bt
from .features import FEATURE_NAMES, auc, direction_auc

DEFAULT_PARAMS = dict(objective="multiclass", num_class=3, learning_rate=0.05, num_leaves=31,
                      min_data_in_leaf=2000, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=0, seed=0)
N_TREES = 200


def _lgb():
    try:
        import lightgbm as lgb
    except ImportError as e:  # pragma: no cover
        raise ImportError("lightgbm is needed for training: pip install -e '.[ml]'") from e
    return lgb


def training_rows(day: dict, stride: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Every `stride`-th bin with a complete feature row and a label (y in -1, 0, +1)."""
    idx = np.arange(0, len(day["y"]), stride)
    X, y = day["X"][idx], day["y"][idx]
    m = np.isfinite(y) & np.isfinite(X).all(axis=1)
    return X[m], y[m]


def train_model(days: list[dict], stride: int = 5, params: dict | None = None,
                n_trees: int = N_TREES):
    lgb = _lgb()
    parts = [training_rows(d, stride) for d in days]
    X = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    if len(y) == 0:
        raise ValueError("no usable training rows")
    ds = lgb.Dataset(X, label=(y + 1).astype(int), feature_name=list(FEATURE_NAMES), free_raw_data=False)
    return lgb.train({**DEFAULT_PARAMS, **(params or {})}, ds, num_boost_round=n_trees)


def predict_score(model, X: np.ndarray) -> np.ndarray:
    """P(up) - P(down) for rows with a complete feature row, NaN elsewhere."""
    s = np.full(len(X), np.nan, dtype=np.float32)
    m = np.isfinite(X).all(axis=1)
    if m.any():
        p = model.predict(X[m])
        s[m] = p[:, 2] - p[:, 0]
    return s


def _top_outcomes(y: np.ndarray, s: np.ndarray, q: float = 0.9) -> dict:
    """What happened after the rows with the largest |score| (top 1 - q): the share where the
    mid moved the way the score said, the other way, or not at all."""
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    if len(s) == 0:
        return {"top10_with": np.nan, "top10_against": np.nan, "top10_flat": np.nan}
    top = np.abs(s) >= np.quantile(np.abs(s), q)
    agree = np.sign(s[top]) * y[top]
    return {"top10_with": float((agree > 0).mean()), "top10_against": float((agree < 0).mean()),
            "top10_flat": float((agree == 0).mean())}


def walk_forward(feats: dict[str, dict], days: list[str], n_train: int, stride: int = 5,
                 params: dict | None = None, n_trees: int = N_TREES):
    """Scores for every day under the protocol above.

    Returns (scores {day: float32 array over bins}, metrics DataFrame, importance DataFrame).
    """
    if n_train < 2:
        raise ValueError("need at least 2 train days for out-of-fold scores")
    scores, rows, imps = {}, [], []
    for i, d in enumerate(days):
        if i < n_train:
            others, role = [x for x in days[:n_train] if x != d], "train (out-of-fold)"
        else:
            others, role = days[:i], "test"
        model = train_model([feats[x] for x in others], stride, params, n_trees)
        s = predict_score(model, feats[d]["X"])
        scores[d] = s
        y, X = feats[d]["y"], feats[d]["X"]
        known = np.isfinite(s) & np.isfinite(y)
        row = {"day": d, "role": role, "trained_on": ",".join(others), "rows": int(known.sum()),
               "flat_rate": float((y[known] == 0).mean()) if known.any() else np.nan,
               "auc_model": direction_auc(y, s), **_top_outcomes(y, s)}
        for name in ("imb", "micro_bps", "flow_imb_1s"):
            row[f"auc_{name}"] = direction_auc(y, np.where(np.isfinite(s),
                                                           X[:, FEATURE_NAMES.index(name)], np.nan))
        rows.append(row)
        gain = model.feature_importance("gain")
        imps.append(pd.Series(gain / gain.sum(), index=FEATURE_NAMES, name=d))
    return scores, pd.DataFrame(rows), pd.DataFrame(imps)


def run_days(EV: dict, MID: dict, DS: dict, days: list[str], size: float, max_inv: float,
             signals: dict | None = None, **kw) -> dict:
    """Run the replay on several days and add up the numbers that can be added."""
    rs = []
    for d in days:
        extra = {} if signals is None else {"signal": signals[d]}
        rs.append(bt.run_replay(EV[d], size=size, max_inv=max_inv, day_start_ms=DS[d],
                                **extra, **kw))
    g = sum(r["gross_pnl"] for r in rs); nt = sum(r["notional"] for r in rs)
    mo = np.nanmean([bt.fill_markouts(r, MID[d], DS[d], 1.0) for r, d in zip(rs, days)])
    return {"gross": g, "notional": nt, "fills": sum(r["n_fills"] for r in rs),
            "orders": sum(r["n_orders"] for r in rs),
            "break_even_fee_bps": 1e4 * g / nt if nt else float("nan"), "markout_1s": mo,
            "worst_day": min(r["gross_pnl"] for r in rs)}


def choose_threshold(EV, MID, DS, scores, train_days, size, max_inv, latency_ms, queue_model,
                     quantiles=(0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99), min_activity=0.10):
    """Pick the |score| threshold on TRAIN days only.

    Objective: the highest break-even fee (gross PnL per unit notional, in bps), among
    thresholds that still keep at least `min_activity` of always-quote's fills. Gross PnL itself
    is the wrong objective: with a losing passive quote it is maximised by never trading,
    which is what the first tuning in `make backtest` drifted to.
    """
    s_abs = np.concatenate([np.abs(scores[d][np.isfinite(scores[d])]) for d in train_days])
    kw = dict(latency_ms=latency_ms, queue_model=queue_model)
    base = run_days(EV, MID, DS, train_days, size, max_inv, strategy=0, **kw)
    rows = []
    for q in quantiles:
        thr = float(np.quantile(s_abs, q))
        r = run_days(EV, MID, DS, train_days, size, max_inv, signals=scores, strategy=2,
                     signal_thr=thr, **kw)
        rows.append({"quantile": q, "thr": thr, **r,
                     "fills_vs_always": r["fills"] / max(base["fills"], 1)})
    grid = pd.DataFrame(rows)
    ok = grid[grid["fills_vs_always"] >= min_activity]
    if ok.empty:
        raise RuntimeError("no threshold keeps enough activity; lower min_activity")
    best = ok.loc[ok["break_even_fee_bps"].idxmax()]
    return float(best["thr"]), grid, base


def evaluate(EV, MID, DS, scores, test_days, thr, size, max_inv, latencies=(25, 50, 100, 200),
             queue_models=(0, 1, 2), placebo_shift_bins=36_000, rule: dict | None = None):
    """Always quote vs. ML cancel vs. ML placebo (score shifted by an hour: same cancel
    rate and time structure, no information) vs. optional threshold rule {imb_thr, flow_thr}."""
    QN = {0: "touch (optimistic)", 1: "prorata", 2: "pessimistic"}
    shifted = {d: np.roll(scores[d], placebo_shift_bins) for d in test_days}
    rows = []
    for qm in queue_models:
        for lat in latencies:
            kw = dict(latency_ms=lat, queue_model=qm)
            variants = [("always quote", dict(strategy=0)),
                        ("ML cancel", dict(strategy=2, signals=scores, signal_thr=thr)),
                        ("ML placebo (score shifted 1 h)",
                         dict(strategy=2, signals=shifted, signal_thr=thr))]
            if rule is not None:
                variants.append(("imbalance/flow rule", dict(strategy=1, **rule)))
            for name, extra in variants:
                r = run_days(EV, MID, DS, test_days, size, max_inv, **extra, **kw)
                rows.append({"strategy": name, "queue_model": QN[qm], "latency_ms": lat, **r})
    return pd.DataFrame(rows)


def fills_by_danger(res: dict, score: np.ndarray, mid_grid: np.ndarray, day_start_ms: float,
                    horizon_s: float = 1.0, grid_ms: int = 100, n_groups: int = 5) -> pd.DataFrame:
    """Does the score separate toxic fills from harmless ones among the fills actually made?

    danger = -side * score: a buy fill (side +1) is endangered by a falling mid (score < 0).
    Fills are split into equal-count groups by danger; for each group the mean per-unit
    markout (maker's PnL if marked `horizon_s` later, bps of the fill price) is returned.
    The score used is the one of the grid bin that contains the fill (known before it).
    """
    t = res["fill_t"] - day_start_ms
    b = (t // grid_ms).astype(int)
    idx = ((t + horizon_s * 1000) // grid_ms - 1).astype(int)
    ok = (b >= 0) & (b < len(score)) & (idx >= 0) & (idx < len(mid_grid))
    ok &= np.isfinite(score[np.clip(b, 0, len(score) - 1)])
    side, px, q = res["fill_side"][ok], res["fill_px"][ok], res["fill_qty"][ok]
    danger = -side * score[b[ok]]
    mo = side * (mid_grid[idx[ok]] - px) / px * 1e4
    grp = pd.qcut(pd.Series(danger).rank(method="first"), n_groups, labels=False)
    df = pd.DataFrame({"danger": danger, "markout_bps": mo, "qty": q, "group": grp})
    out = df.groupby("group").apply(
        lambda g: pd.Series({"fills": len(g), "danger_mean": g["danger"].mean(),
                             "markout_bps": np.average(g["markout_bps"], weights=g["qty"])}),
        include_groups=False)
    return out.reset_index()


def priority_experiment(EV, MID, DS, scores, test_days, thr, size, max_inv, latencies=(0, 50),
                        queue_models=(0, 1, 2), placebo_shift_bins=36_000, rule=None):
    """Is the score's value lost to queue priority? Same signal, two ways of acting on it:
    'cancel' (really cancel, re-post at the back of the queue) and 'pause' (counterfactual:
    keep the place in the queue, just refuse fills while the signal is on). Queue model 0 ignores
    the queue, so cancel and pause must coincide there (a check on the experiment)."""
    QN = {0: "touch (optimistic)", 1: "prorata", 2: "pessimistic"}
    shifted = {d: np.roll(scores[d], placebo_shift_bins) for d in test_days}
    sets = [("ML", dict(strategy=2, signals=scores, signal_thr=thr)),
            ("placebo", dict(strategy=2, signals=shifted, signal_thr=thr))]
    if rule is not None:
        sets.append(("imbalance/flow rule", dict(strategy=1, **rule)))
    rows = []
    for qm in queue_models:
        for lat in latencies:
            kw = dict(latency_ms=lat, queue_model=qm)
            r = run_days(EV, MID, DS, test_days, size, max_inv, strategy=0, **kw)
            rows.append({"signal": "-", "action": "always quote", "queue_model": QN[qm],
                         "latency_ms": lat, **r})
            for name, extra in sets:
                for action, kp in (("cancel", False), ("pause (keeps queue place)", True)):
                    r = run_days(EV, MID, DS, test_days, size, max_inv, keep_priority=kp,
                                 **extra, **kw)
                    rows.append({"signal": name, "action": action, "queue_model": QN[qm],
                                 "latency_ms": lat, **r})
    return pd.DataFrame(rows)
