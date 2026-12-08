"""Pipeline behind `mmsim ml-features | ml-train | ml-backtest` and the notebook.

  ml-features   events -> feature/label grids per day          (data/ml/features-<day>.npz)
  ml-train      walk-forward LightGBM, scores per day          (data/ml/score-<day>.npy, reports/ml_*.csv)
  ml-backtest   threshold on train days, replay on test days   (reports/ml_backtest_*.csv, figure)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import binance as bn
from . import features as ft
from . import mlsignal as ms

REPORTS = Path("reports")
ML_DIR = Path("data/ml")
DEFAULT_DAYS = ["2024-03-26", "2024-03-27", "2024-03-28", "2024-03-29", "2024-03-30"]


def _day_start(proc_dir: Path, day: str) -> float:
    return float(pd.read_pickle(proc_dir / f"ETHUSDT-{day}.pkl")["day_start_ms"])


def load_events_day(day: str, raw_dir: Path, proc_dir: Path):
    """(events, 100 ms mid grid, day start ms) for one day; needs `mmsim binance` first."""
    paths = {k: bn.download(k, "ETHUSDT", day, raw_dir) for k in bn.KINDS}
    ev = bn.load_replay_events(paths["bookTicker"], paths["aggTrades"])
    d = pd.read_pickle(proc_dir / f"ETHUSDT-{day}.pkl")
    return ev, (d["bid100"] + d["ask100"]) / 2, float(d["day_start_ms"])


def build_features(days=DEFAULT_DAYS, raw="data/binance/raw", proc="data/binance",
                   out_dir=ML_DIR, grid_ms=100, horizon_ms=1000) -> pd.DataFrame:
    """Build and save features for each day (one day of events in memory at a time)."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for day in days:
        ev, _, ds = load_events_day(day, Path(raw), Path(proc))
        f = ft.build_day(ev, ds, grid_ms, horizon_ms)
        del ev
        np.savez(out / f"features-{day}.npz", X=f["X"], y=f["y"],
                 grid_ms=grid_ms, horizon_ms=horizon_ms, names=np.array(f["names"]))
        ok = np.isfinite(f["X"]).all(axis=1)
        lab = ok & np.isfinite(f["y"])
        row = {"day": day, "bins": len(f["y"]), "complete_feature_rows": int(ok.sum()),
               "labelled_rows": int(lab.sum()), "flat_rate": float((f["y"][lab] == 0).mean()),
               "up_share_of_moves": float((f["y"][lab & (f["y"] != 0)] > 0).mean())}
        for name in ("imb", "micro_bps", "flow_imb_1s", "ret_1s_bps"):
            row[f"auc_{name}"] = ft.direction_auc(f["y"][lab],
                                                  f["X"][lab, ft.FEATURE_NAMES.index(name)])
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    df = pd.DataFrame(rows)
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "ml_features_sanity.csv", index=False)
    return df


def load_features(days, feats_dir=ML_DIR) -> dict:
    out = {}
    for d in days:
        z = np.load(Path(feats_dir) / f"features-{d}.npz")
        out[d] = {"X": z["X"], "y": z["y"]}
    return out


def train(days=DEFAULT_DAYS, n_train=3, feats_dir=ML_DIR, out_dir=ML_DIR, stride=5,
          n_trees=ms.N_TREES):
    """Walk-forward training. Saves scores per day, metrics and importance."""
    feats = load_features(days, feats_dir)
    scores, metrics, imp = ms.walk_forward(feats, days, n_train, stride, n_trees=n_trees)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for d, s in scores.items():
        np.save(out / f"score-{d}.npy", s)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    metrics.to_csv(REPORTS / "ml_train_metrics.csv", index=False)
    imp.to_csv(REPORTS / "ml_feature_importance.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(metrics)); w = 0.2
    for i, (col, lab) in enumerate([("auc_model", "LightGBM"), ("auc_imb", "imbalance alone"),
                                    ("auc_micro_bps", "microprice alone"),
                                    ("auc_flow_imb_1s", "signed flow 1 s")]):
        ax[0].bar(x + (i - 1.5) * w, metrics[col] - 0.5, w, bottom=0.5, label=lab)
    ax[0].axhline(0.5, color="grey", lw=0.8)
    ax[0].set_xticks(x, [f"{d[5:]}\n{r.split()[0]}" for d, r in zip(metrics["day"], metrics["role"])])
    ax[0].set_ylabel("AUC, direction over the next second"); ax[0].legend(fontsize=8)
    m = imp.mean().sort_values()
    ax[1].barh(m.index, m.values); ax[1].set_xlabel("share of gain (mean over models)")
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "ml_train.png", dpi=130)
    return scores, metrics, imp


def _rule_from_tuning() -> dict | None:
    p = REPORTS / "backtest_tuning.csv"
    if not p.exists():
        return None
    t = pd.read_csv(p)
    b = t.loc[t["gross"].idxmax()]
    return {"imb_thr": float(b["imb_thr"]), "flow_thr": float(b["flow_thr"])}


def backtest(days=DEFAULT_DAYS, n_train=3, raw="data/binance/raw", proc="data/binance",
             scores_dir=ML_DIR, size=1.0, max_inv=5.0, tune_latency=50.0,
             latencies=(25, 50, 100, 200)):
    EV, MID, DS = {}, {}, {}
    for d in days:
        EV[d], MID[d], DS[d] = load_events_day(d, Path(raw), Path(proc))
    scores = {d: np.load(Path(scores_dir) / f"score-{d}.npy") for d in days}
    train_days, test_days = days[:n_train], days[n_train:]
    thr, grid, base = ms.choose_threshold(EV, MID, DS, scores, train_days, size, max_inv,
                                          tune_latency, queue_model=1)
    grid.to_csv(REPORTS / "ml_backtest_threshold_grid.csv", index=False)
    rule = _rule_from_tuning()
    res = ms.evaluate(EV, MID, DS, scores, test_days, thr, size, max_inv, latencies=latencies,
                      rule=rule)
    res.to_csv(REPORTS / "ml_backtest_results.csv", index=False)
    (REPORTS / "ml_backtest_summary.json").write_text(json.dumps(
        {"train_days": train_days, "test_days": test_days, "threshold_abs_score": thr,
         "rule": rule, "tuned_at": {"queue_model": 1, "latency_ms": tune_latency}}, indent=2))
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(f"threshold |score| > {thr:.4f} chosen on train days (out-of-fold scores)")
    print(grid[["quantile", "thr", "gross", "fills", "fills_vs_always",
                "break_even_fee_bps"]].round(3).to_string(index=False))
    show = res[res["latency_ms"] == tune_latency][["strategy", "queue_model", "gross", "fills",
                                                    "notional", "break_even_fee_bps",
                                                    "markout_1s", "worst_day"]]
    print(f"\ntest days {test_days}, latency {tune_latency:g} ms")
    print(show.round(3).to_string(index=False))
    sub = res[res["latency_ms"] == tune_latency]
    fig, ax = plt.subplots(figsize=(9, 4))
    names = list(dict.fromkeys(sub["strategy"])); qms = list(dict.fromkeys(sub["queue_model"]))
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        v = [float(sub[(sub["strategy"] == n) & (sub["queue_model"] == q)]["break_even_fee_bps"].iloc[0])
             for q in qms]
        ax.bar(np.arange(len(qms)) + (i - (len(names) - 1) / 2) * w, v, w, label=n)
    ax.axhline(0, color="grey", lw=0.8); ax.set_xticks(range(len(qms)), qms)
    ax.set_ylabel("gross PnL per notional (bps)\n= break-even fee, higher is better")
    ax.set_title(f"Test days, latency {tune_latency:g} ms"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "ml_backtest.png", dpi=130)
    return thr, grid, res


def priority(days=DEFAULT_DAYS, n_train=3, raw="data/binance/raw", proc="data/binance",
             scores_dir=ML_DIR, size=1.0, max_inv=5.0):
    """Counterfactual: does keeping the queue place when the signal fires recover its value?
    Uses the threshold that `backtest` chose on the train days."""
    summ = json.loads((REPORTS / "ml_backtest_summary.json").read_text())
    thr = float(summ["threshold_abs_score"]); rule = summ.get("rule")
    test_days = days[n_train:]
    EV, MID, DS = {}, {}, {}
    for d in test_days:
        EV[d], MID[d], DS[d] = load_events_day(d, Path(raw), Path(proc))
    scores = {d: np.load(Path(scores_dir) / f"score-{d}.npy") for d in test_days}
    res = ms.priority_experiment(EV, MID, DS, scores, test_days, thr, size, max_inv, rule=rule)
    res.to_csv(REPORTS / "ml_priority_experiment.csv", index=False)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(f"test days {test_days}, threshold |score| > {thr:.4f}")
    print(res[["signal", "action", "queue_model", "latency_ms", "gross", "fills", "notional",
               "break_even_fee_bps", "markout_1s"]].round(3).to_string(index=False))
    return res
