from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace as dc_replace
from datetime import date, timedelta
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from pathlib import Path

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .metrics import summarize
from .sim import SimParams, as_strategy, simulate, symmetric_strategy
from . import binance as bn
from . import calibrate as cal
from . import microcal as mc
from .adaptive import MarkoutAdaptiveAS, half_life_to_decay
from .eodhd import EodhdClient, find_key
from .regime_study import STRATEGIES as REGIME_STRATEGIES
from .regime_study import run_study
from . import backtest as bt
from .microstudy import load_params, relative_grids, run_micro_study, sign_check
from .study import evaluate, summarise, tune
from .sweep import best_gamma, gamma_sweep, informed_exposure

REPORTS = Path("reports")


PARAM_FIELDS = ("s0", "sigma", "T", "dt", "gamma", "k", "A")


def run(paths: int, seed: int, q_max: int | None, pi: float, rho: float,
        horizon: int, params_json: str | None = None) -> None:
    ref = SimParams()
    if params_json:
        loaded = json.loads(Path(params_json).read_text())["sim_params"]
        ref = SimParams(**{k: loaded[k] for k in PARAM_FIELDS if k in loaded})
    p = dc_replace(ref, q_max=q_max, pi_informed=pi, rho=rho, horizon_steps=horizon)
    as_res = simulate(p, as_strategy(p), paths, seed)
    # Symmetric baseline quotes the same average spread as the AS strategy
    # actually quoted, so the comparison is about inventory skew, not spread width.
    sym_res = simulate(p, symmetric_strategy(as_res.avg_spread / 2), paths, seed)
    results = {"avellaneda_stoikov": as_res, "symmetric_same_spread": sym_res}

    table = summarize(results)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    table.to_csv(REPORTS / "summary.csv")
    print(table.round(3).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, r in results.items():
        ax[0].hist(r.wealth, bins=50, alpha=0.55, label=name)
        ax[1].hist(r.inventory, bins=range(-15, 16), alpha=0.55, label=name)
    ax[0].set_title("Final wealth"); ax[1].set_title("Final inventory")
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "distributions.png", dpi=130)

    tr = as_res.trace
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(tr["t"], tr["mid"], label="mid", lw=1)
    ax[0].plot(tr["t"], tr["bid"], label="bid", lw=0.7)
    ax[0].plot(tr["t"], tr["ask"], label="ask", lw=0.7)
    ax[0].legend(fontsize=8); ax[0].set_title("AS quotes, example path")
    ax[1].step(tr["t"], tr["q"], where="post"); ax[1].set_ylabel("inventory")
    ax[1].set_xlabel("time")
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "example_path.png", dpi=130)


def sweep(paths: int, seed: int, pis: list[float], gammas: list[float],
          utility: float, rho: float, horizon: int) -> None:
    base = SimParams(rho=rho, horizon_steps=horizon)
    grid = gamma_sweep(base, pis, gammas, paths, seed, utility)
    best = best_gamma(grid, "ce")
    exposure = informed_exposure(base, pis, paths, seed)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    grid.to_csv(REPORTS / "informed_sweep.csv", index=False)
    best.to_csv(REPORTS / "informed_best_gamma.csv", index=False)
    exposure.to_csv(REPORTS / "informed_exposure.csv", index=False)
    print("best gamma by certainty equivalent (utility risk aversion "
          f"{utility}, rho={rho}, horizon={horizon} steps):")
    print(best[["pi", "gamma", "ce", "mean_wealth", "avg_spread", "markout_per_fill"]]
          .round(3).to_string(index=False))
    print("\nexposure at gamma=%.2f:" % base.gamma)
    print(exposure.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    for pi, sub in grid.groupby("pi"):
        line, = ax.plot(sub["gamma"], sub["ce"], marker="o", ms=3, label=f"pi={pi:g}")
        top = sub.loc[sub["ce"].idxmax()]
        ax.plot(top["gamma"], top["ce"], marker="*", ms=14, color=line.get_color())
    ax.set_xscale("log"); ax.set_xlabel("gamma (quoting parameter)")
    ax.set_ylabel(f"certainty equivalent (risk aversion {utility})")
    ax.set_title("AS quoting: best gamma vs. informed share (star = best)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "informed_ce_vs_gamma.png", dpi=130)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(exposure["pi"], exposure["as_mean_wealth"], marker="o", label="AS")
    ax[0].plot(exposure["pi"], exposure["sym_mean_wealth"], marker="o", label="symmetric")
    ax[0].set_xlabel("informed share pi"); ax[0].set_title("Mean final wealth")
    ax[0].legend(fontsize=8)
    ax[1].plot(exposure["pi"], exposure["as_markout"], marker="o", label="AS")
    ax[1].plot(exposure["pi"], exposure["sym_markout"], marker="o", label="symmetric")
    ax[1].set_xlabel("informed share pi"); ax[1].set_title("Markout per fill (our favour)")
    fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "informed_exposure.png", dpi=130)


def adaptive(paths: int, tune_seed: int, eval_seeds: list[int], pis: list[float],
             base_gamma: float, utility: float, rho: float, horizon: int) -> None:
    base = SimParams(gamma=base_gamma, rho=rho, horizon_steps=horizon)
    gammas = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]
    widths = [0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3, 0.4]
    thetas = [0.5, 1, 1.5, 2, 3, 4, 6]
    tuned = tune(base, pis, gammas, widths, thetas, paths, tune_seed, utility)
    per_seed = evaluate(base, pis, tuned, eval_seeds, paths, utility)
    summ = summarise(per_seed)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    per_seed.to_csv(REPORTS / "adaptive_per_seed.csv", index=False)
    summ.to_csv(REPORTS / "adaptive_summary.csv", index=False)
    (REPORTS / "adaptive_tuned.json").write_text(json.dumps(
        {"gamma": {str(k): v for k, v in tuned["gamma"].items()},
         "width": {str(k): v for k, v in tuned["width"].items()},
         "theta": tuned["theta"],
         "theta_mean_ce": {str(k): v for k, v in tuned["theta_mean_ce"].items()}}, indent=1))
    print(f"tuned on seed {tune_seed}, evaluated on seeds {eval_seeds} (base gamma {base_gamma}):")
    print("theta (one value for all pi):", tuned["theta"],
          "| mean CE by theta:", {k: round(v, 2) for k, v in tuned["theta_mean_ce"].items()})
    print("oracle gamma:", tuned["gamma"], "\noracle widening:", tuned["width"])
    cols = ["pi", "ce_blind", "gain_oracle_gamma", "gain_oracle_widening", "gain_adaptive",
            "gain_adaptive_sd", "pi_hat", "mean_addon"]
    print(summ[cols].round(2).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, label in [("oracle_gamma", "oracle gamma (knows pi)"),
                        ("oracle_widening", "oracle widening (knows pi)"),
                        ("adaptive", "adaptive, markout-based (does not know pi)")]:
        ax.errorbar(summ["pi"], summ[f"gain_{name}"], yerr=summ[f"gain_{name}_sd"],
                    marker="o", capsize=3, label=label)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("informed share pi"); ax.set_ylabel("CE gain over blind AS")
    ax.set_title("Out-of-sample gain over a maker tuned for clean flow")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "adaptive_gain.png", dpi=130)

    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.errorbar(summ["pi"], summ["pi_hat"], yerr=summ["pi_hat_sd"], marker="o", capsize=3,
                label="mean estimate at T")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.set_xlabel("true informed share pi"); ax.set_ylabel("estimated pi_hat")
    ax.set_title("Markout-based estimate of pi"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "adaptive_pi_hat.png", dpi=130)


def regime(paths: int, tune_seed: int, eval_seeds: list[int], durations: list[float],
           toxic_fraction: float, pi_low: float, pi_high: float, base_gamma: float,
           utility: float, rho: float, horizon: int) -> None:
    base = SimParams(gamma=base_gamma, rho=rho, horizon_steps=horizon)
    widths = [0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.2, 0.3]
    thetas = [0.5, 1, 2, 3, 4]
    half_lives = [5, 10, 20, 40, 80, float("inf")]
    summ, per_seed, tuned = run_study(base, durations, toxic_fraction, pi_low, pi_high,
                                      widths, thetas, half_lives, paths, tune_seed,
                                      eval_seeds, utility)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    summ.to_csv(REPORTS / "regime_summary.csv", index=False)
    per_seed.to_csv(REPORTS / "regime_per_seed.csv", index=False)
    (REPORTS / "regime_tuned.json").write_text(json.dumps(
        {str(d): {k: (None if v == float("inf") else v) for k, v in tv.items()}
         for d, tv in tuned.items()}, indent=1))
    print(f"regime: pi {pi_low} <-> {pi_high}, toxic fraction {toxic_fraction}; tuned on seed "
          f"{tune_seed}, evaluated on {eval_seeds}")
    print("tuned (None half_life = no forgetting):")
    for d, tv in tuned.items():
        print(f"  toxic duration {d}: {tv}")
    cols = ["toxic_duration"] + [f"gain_{s}" for s in REGIME_STRATEGIES[1:]]
    print("\nCE gain over blind AS:")
    print(summ[cols].round(2).to_string(index=False))
    print("\nestimator tracking (pi_hat when toxic / calm, correlation with true pi):")
    print(summ[["toxic_duration", "pi_hat_toxic_cum", "pi_hat_calm_cum", "corr_cum",
                "pi_hat_toxic_frg", "pi_hat_calm_frg", "corr_frg"]].round(2)
          .to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 4.4))
    labels = {"static_widening": "static widening (knows mean pi)",
              "adaptive_cumulative": "adaptive, no forgetting",
              "adaptive_forgetting": "adaptive, forgetting",
              "oracle_lagged": "oracle, true pi delayed by horizon",
              "oracle_timing": "oracle, true pi now"}
    for s, lab in labels.items():
        ax.errorbar(summ["toxic_duration"], summ[f"gain_{s}"], yerr=summ[f"gain_{s}_sd"],
                    marker="o", capsize=3, label=lab,
                    ls="--" if s.startswith("oracle") else "-")
    ax.axhline(0, color="grey", lw=0.8); ax.set_xscale("log")
    ax.axvline(horizon, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("mean toxic duration (steps, log); dotted line = markout delay")
    ax.set_ylabel("CE gain over blind AS")
    ax.set_title(f"Switching informed share ({pi_low:g} <-> {pi_high:g})")
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "regime_gain.png", dpi=130)

    d_ex = 40 if 40 in tuned else durations[len(durations) // 2]
    tv = tuned[d_ex]
    from .sim import RegimeParams
    from dataclasses import replace as _replace
    p = _replace(base, regime=RegimeParams.from_duration(d_ex, toxic_fraction, pi_low, pi_high))
    cum = MarkoutAdaptiveAS(p, tv["theta_cumulative"])
    frg = MarkoutAdaptiveAS(p, tv["theta_forgetting"], decay=half_life_to_decay(tv["half_life"]))
    r_c = simulate(p, cum, 200, eval_seeds[0])
    r_f = simulate(p, frg, 200, eval_seeds[0])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.step(r_c.trace["t"], r_c.trace["pi"], where="post", color="k", label="true pi")
    ax.plot(r_c.trace["t"], r_c.diagnostics["pi_hat_path0_t"], label="pi_hat, no forgetting")
    ax.plot(r_f.trace["t"], r_f.diagnostics["pi_hat_path0_t"],
            label=f"pi_hat, forgetting (half-life {tv['half_life']:g})")
    ax.set_xlabel("time"); ax.set_ylabel("informed share")
    ax.set_title(f"One path, mean toxic duration {d_ex} steps"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "regime_tracking.png", dpi=130)


def calibrate(symbols: list[str], start: str, end: str, config: str | None, cache: str,
              spread_bps: float) -> None:
    client = EodhdClient(find_key(config), cache)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    rows, profiles, acs = [], {}, {}
    for sym in symbols:
        raw = client.intraday(sym, "5m", start, end)
        eod = client.eod(sym, start)
        if raw.empty:
            print(f"{sym}: no intraday data in {start}..{end}, skipped")
            continue
        bars = cal.clean_bars(raw)
        dropped = len(raw) - len(bars)
        rets = cal.intraday_returns(bars)
        mean_price = float(bars["close"].mean())
        dv = cal.daily_variance(rets)
        sigma_log = float(np.sqrt(dv.mean()))
        sigma100 = cal.sigma_per_day(rets, 100.0)
        ac = cal.autocorrelations(rets, 5)
        vrs = {q: cal.variance_ratio(rets, q) for q in (2, 6, 12)}
        roll = cal.roll_spread_relative(rets, mean_price)
        cs_d = cal.corwin_schultz_daily(eod[eod["date"] >= start])
        cs_i = cal.corwin_schultz_intraday(bars)
        # The spread proxies disagree by 10x or more (see the table), so the spread used for
        # the simulator is an explicit INPUT, not something this code claims to estimate.
        calib = cal.calibrated_params(100.0, sigma100, spread_bps * 1e-4)
        days = bars["dt"].dt.normalize().nunique()
        row = {"symbol": sym, "days": days, "bars_per_day": len(bars) / days,
               "bars_dropped_nan": dropped,
               "mean_price": mean_price, "sigma_intraday_pct_per_day": 100 * sigma_log,
               "sigma_for_s0_100": sigma100,
               "autocorr_lag1": ac[1], "VR2": vrs[2][0], "VR6": vrs[6][0], "VR12": vrs[12][0],
               "roll_bps": 1e4 * roll, "cs_daily_bps": 1e4 * cs_d, "cs_intraday_bps": 1e4 * cs_i,
               "mean_daily_volume": float(bars.groupby(bars["dt"].dt.normalize())["volume"]
                                          .sum().mean())}
        if calib is not None:
            sp, info = calib
            row.update({"calib_gamma": sp.gamma, "calib_k": sp.k,
                        "spread_assumed_bps": spread_bps})
            row.update({f"calib_{k}": v for k, v in
                        cal.dimensionless_scale(sp).items()})
            (REPORTS / f"calibration_{sym.split('.')[0]}.json").write_text(json.dumps(
                {"symbol": sym, "window": [start, end],
                 "sim_params": {k: getattr(sp, k) for k in PARAM_FIELDS},
                 "choices_not_estimates": ["gamma", "k", "A", "spread"],
                 "spread_source": "assumed by the user (--spread-bps), not measured",
                 "spread_bps_assumed": spread_bps, **info}, indent=1))
        rows.append(row)
        profiles[sym] = cal.vol_profile(rets)
        acs[sym] = ac
    table = pd.DataFrame(rows).set_index("symbol")
    table.to_csv(REPORTS / "calibration_summary.csv")
    pd.set_option("display.width", 220)
    print(f"EODHD calls over the network this run: {client.network_calls} (rest from cache)")
    print(table.T.round(4).to_string())
    d = cal.dimensionless_scale(SimParams())
    print("\nsimulator defaults for comparison:",
          {k: round(v, 3) for k, v in d.items()}, "| sigma(default) = 2.0 at s0=100")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    for sym, prof in profiles.items():
        ax.plot(prof.index, prof.values, marker="o", ms=3, label=sym)
    ax.set_xlabel("time of day (UTC), 30-min buckets"); ax.set_ylabel("share of daily variance")
    ax.set_title("Intraday volatility profile (5-minute returns)")
    ax.tick_params(axis="x", rotation=60); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "calibration_vol_profile.png", dpi=130)


def binance_cal(symbol: str, days: list[str], raw: str, proc: str, d_lo_ticks: float,
                d_hi: float, n_boot: int, sim_T: float, sim_dt: float) -> None:
    raw_dir, proc_dir = Path(raw), Path(proc)
    proc_dir.mkdir(parents=True, exist_ok=True)
    D = {}
    for day in days:
        pkl = proc_dir / f"{symbol}-{day}.pkl"
        if not pkl.exists():
            paths = {k: bn.download(k, symbol, day, raw_dir) for k in bn.KINDS}
            pd.to_pickle(bn.process_day(paths["bookTicker"], paths["aggTrades"]), pkl)
        D[day] = pd.read_pickle(pkl)  # our own file, written by process_day above
    tick = mc.tick_size(next(iter(D.values())))
    grid = tick * (np.arange(0, 80) + 0.5)
    d_lo = d_lo_ticks * tick
    H = [0.2, 0.5, 1, 2, 5, 10, 60]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)

    per_day, blocks, frames, mids = [], [], [], {}
    for day, d in D.items():
        ev = mc.event_distance(d["events"])
        mid = mc.mid_grid(d)
        mids[day] = {"mid": mid}
        b = mc.block_counts(ev, d["day_start_ms"], grid)
        blocks.append(b)
        tot = b.sum(0)
        fits = [mc.fit_exponential(grid, tot[s], 86400, d_lo, d_hi) for s in (0, 1)]
        sg = mc.sigma_per_sqrt_s(mid)
        per_day.append({"day": day, "events_per_s": len(ev) / 86400,
                        "mid": float(mid.mean()), "sigma": sg["sigma"],
                        "autocorr_1s": sg["autocorr_lag1"], "VR30": sg["VR30"], "VR60": sg["VR60"],
                        "spread_time_weighted": float((d["ask100"] - d["bid100"]).mean()),
                        "stale_pct": 100 * float(ev["stale"].mean()),
                        "A_per_side": float(np.mean([f.A for f in fits])),
                        "k": float(np.mean([f.k for f in fits])),
                        "fit_r2": min(f.r2 for f in fits)})
        m = mc.markouts(ev, mid, d["day_start_ms"], H)
        f = pd.concat([ev[["time_ms", "dist", "stale", "taker_buy"]], m], axis=1)
        f["day"] = day
        f["hour"] = ((f["time_ms"] - d["day_start_ms"]) // mc.HOUR_MS).astype(int)
        frames.append(f)
    pdy = pd.DataFrame(per_day)
    pdy.to_csv(REPORTS / "binance_per_day.csv", index=False)
    allb = np.concatenate(blocks)
    secs = 86400.0 * len(D)
    tot = allb.sum(0)
    fits = [mc.fit_exponential(grid, tot[s], secs, d_lo, d_hi) for s in (0, 1)]
    A, k = float(np.mean([f.A for f in fits])), float(np.mean([f.k for f in fits]))
    boot = mc.bootstrap_fit(allb, grid, d_lo, d_hi, n_boot=n_boot)
    windows = {}
    for lo, hi in [(d_lo, 0.2), (d_lo, 0.4), (d_lo, 0.6), (3 * d_lo, 0.4)]:
        ff = [mc.fit_exponential(grid, tot[s], secs, lo, hi) for s in (0, 1)]
        windows[f"[{lo:.3f},{hi:.2f}]"] = {"A": float(np.mean([x.A for x in ff])),
                                           "k": float(np.mean([x.k for x in ff]))}
    sigma = float(np.sqrt(np.mean(pdy["sigma"] ** 2)))
    s0 = float(pdy["mid"].mean())
    M = pd.concat(frames, ignore_index=True)
    M = M[~M["stale"]]
    d_qs = [tick * x for x in (0.5, 1.5, 2.5, 4.5, 7.5, 10.5, 15.5, 25.5, 40.5, 60.5)]
    net = mc.net_pnl_table(M, secs, d_qs, [1, 10, 60])
    net.to_csv(REPORTS / "binance_net_pnl.csv", index=False)

    # calibrated simulator (seconds): CHOICES are gamma, T, dt; A, k, sigma, s0 are measured
    gamma = mc.gamma_for_ratio(k, sigma, sim_T)
    from .model import optimal_spread
    avg_spread = float(np.mean(optimal_spread(gamma, sigma, k, np.linspace(0, sim_T, 100))))
    d_star = avg_spread / 2
    sel = M[M["dist"] >= d_star]
    target_move = float(sel["m_2"].mean())  # move over 2 s, when ~90% of the 10 s move is there
    c1 = sigma * np.sqrt(2 / np.pi)  # informed edge per sqrt(second) at pi=1, rho=1
    h_match = (target_move / c1) ** 2
    data_net = mc.net_pnl_table(M, secs, [d_star], [1, 10, 60]).iloc[0].to_dict()
    hourly = mc.hourly_toxicity(M, mids, 2, d_star)
    hourly.to_csv(REPORTS / "binance_hourly_toxicity.csv", index=False)
    hr = hourly["ratio"]
    ac = float(np.corrcoef(hr.iloc[1:], hr.iloc[:-1])[0, 1])
    summary = {
        "symbol": symbol, "days": days, "tick": tick, "fit_window_usdt": [d_lo, d_hi],
        "A_per_side_per_s": A, "A_ci95": list(boot["A_ci"]), "k_per_usdt": k,
        "k_ci95": list(boot["k_ci"]), "fit_window_sensitivity": windows,
        "sigma_per_sqrt_s": sigma, "mid_price": s0,
        "spread_time_weighted": float(pdy["spread_time_weighted"].mean()),
        "touch_rate_per_s_both_sides": float(tot[:, 0].sum() / secs),
        "sim": {"s0": s0, "sigma": sigma, "T": sim_T, "dt": sim_dt, "gamma": gamma,
                "k": k, "A": A, "avg_AS_spread": avg_spread},
        "informed_match": {"quote_half_spread": d_star, "target_move_2s": target_move,
                           "pi": 1.0, "rho": 1.0, "horizon_s": h_match,
                           "note": "pi and horizon are not separately identified; below this "
                                   "horizon even pi=1 cannot reach the measured move, at it only "
                                   "pi=1 does, longer horizons would allow pi<1"},
        "data_net_at_quote_distance": data_net,
        "hourly_toxicity": {"mean": float(hr.mean()), "sd": float(hr.std()),
                            "lag1_autocorr": ac, "share_gt_1": float((hr > 1).mean()),
                            "n_hours": int(len(hr))}}
    (REPORTS / "binance_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (REPORTS / "calibration_ETHUSDT_micro.json").write_text(json.dumps({
        "symbol": symbol, "window": [days[0], days[-1]],
        "sim_params": {"s0": s0, "sigma": sigma, "T": sim_T, "dt": sim_dt, "gamma": gamma,
                       "k": k, "A": A},
        "informed": {"pi": 1.0, "rho": 1.0, "horizon_steps": int(round(h_match / sim_dt))},
        "choices_not_estimates": ["gamma", "T", "dt", "pi (not identified apart from horizon)"]},
        indent=1, default=float))

    pd.set_option("display.width", 220)
    print(f"{symbol} {days[0]}..{days[-1]} ({len(D)} days), tick {tick}")
    print(pdy.round(3).to_string(index=False))
    print(f"\npooled per-side: A = {A:.3f}/s (95% CI {boot['A_ci'][0]:.2f}-{boot['A_ci'][1]:.2f}), "
          f"k = {k:.2f}/USDT (95% CI {boot['k_ci'][0]:.2f}-{boot['k_ci'][1]:.2f})")
    print("fit-window sensitivity:", {w: (round(v['A'], 2), round(v['k'], 2))
                                      for w, v in windows.items()})
    print(f"sigma = {sigma:.3f} USDT/sqrt(s), mid {s0:.0f}, time-weighted spread "
          f"{summary['spread_time_weighted']:.4f}")
    print("\nnet PnL of a two-sided maker at distance d_q (touch logic, no queue/fees):")
    print(net.round(4).to_string(index=False))
    print(f"\ncalibrated sim (seconds): gamma {gamma:.4f}, avg AS spread {avg_spread:.3f} "
          f"(half {d_star:.3f}); measured move at that distance over 2 s = {target_move:.3f}; "
          f"pi=1,rho=1 matches it with horizon {h_match:.2f} s")
    print("hourly toxicity ratio (1 = fully informed):", {k_: round(v, 3) for k_, v in
          summary["hourly_toxicity"].items()})

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for day, b in zip(days, blocks):
        t_ = b.sum(0)
        ax[0].semilogy(grid, (t_[0] + t_[1]) / 2 / 86400, lw=1, label=day)
    xs = np.linspace(d_lo, d_hi, 50)
    ax[0].semilogy(xs, A * np.exp(-k * xs), "k--", label=f"fit A={A:.2f}, k={k:.1f}")
    ax[0].axvline(d_lo, color="grey", ls=":")
    ax[0].set_xlabel("distance from mid (USDT)"); ax[0].set_ylabel("events/s per side reaching d")
    ax[0].set_title("Touch intensity (dotted: fit starts)"); ax[0].legend(fontsize=7)
    for h in (1, 10, 60):
        ax[1].plot(net["d_q"], net[f"net_per_fill_{h}s"], marker="o", ms=3, label=f"h={h}s")
    ax[1].axhline(0, color="grey", lw=0.8); ax[1].set_xscale("log")
    ax[1].set_xlabel("quote distance d_q (USDT)"); ax[1].set_ylabel("net PnL per fill (USDT)")
    ax[1].set_title("Passive maker: earn d_q, then mark to mid"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(REPORTS / "figures" / "binance_calibration.png", dpi=130)


def micro_study(params_json: str, paths: int, tune_seed: int, eval_seeds: list[int],
                pis: list[float], utility: float) -> None:
    base, meta = load_params(params_json)
    summ_json = json.loads((REPORTS / "binance_summary.json").read_text())
    d_star = summ_json["informed_match"]["quote_half_spread"]
    data_net = summ_json["data_net_at_quote_distance"]
    pd.set_option("display.width", 220)
    print(f"calibrated base: sigma {base.sigma:.3f}, A {base.A:.3f}, k {base.k:.2f}, gamma "
          f"{base.gamma:.4f}, T {base.T:g}s, dt {base.dt:g}s, informed horizon "
          f"{base.horizon_steps} steps = {base.horizon_steps * base.dt:.1f}s")
    sc = sign_check(base, meta["informed"]["pi"], paths, eval_seeds[0])
    sc.to_csv(REPORTS / "micro_sign_check.csv", index=False)
    print("\nsign check (AS quotes, calibrated scale):")
    print(sc.round(4).to_string(index=False))
    print(f"data: net per fill for a maker at the same distance (d_q={d_star:.3f}): "
          f"{data_net['net_per_fill_1s']:.3f} (1s), {data_net['net_per_fill_10s']:.3f} (10s)")

    summ, per_seed, tuned = run_micro_study(base, d_star, pis, paths, tune_seed, eval_seeds,
                                            utility)
    summ.to_csv(REPORTS / "micro_adaptive_summary.csv", index=False)
    per_seed.to_csv(REPORTS / "micro_adaptive_per_seed.csv", index=False)
    (REPORTS / "micro_tuned.json").write_text(json.dumps(
        {"gamma": {str(k): v for k, v in tuned["gamma"].items()},
         "width": {str(k): v for k, v in tuned["width"].items()},
         "theta": tuned["theta"]}, indent=1))
    print(f"\nadaptive vs benchmarks at calibrated scale (tuned seed {tune_seed}, eval {eval_seeds}); "
          f"theta {tuned['theta']}")
    print("oracle gamma:", {k: round(v, 4) for k, v in tuned["gamma"].items()})
    print("oracle widening (USDT):", {k: round(v, 3) for k, v in tuned["width"].items()})
    cols = ["pi", "ce_blind", "ce_oracle_gamma", "ce_oracle_widening", "ce_adaptive",
            "gain_adaptive", "gain_adaptive_sd", "pi_hat", "mean_addon"]
    print(summ[cols].round(3).to_string(index=False))


def backtest_cmd(days: list[str], n_train: int, raw: str, proc: str, size: float,
                 max_inv: float, latencies: list[float], tune_latency: float,
                 fees: list[float], n_placebo: int) -> None:
    raw_dir, proc_dir = Path(raw), Path(proc)
    EV, MID, DS = {}, {}, {}
    for day in days:
        paths = {k: bn.download(k, "ETHUSDT", day, raw_dir) for k in bn.KINDS}
        EV[day] = bn.load_replay_events(paths["bookTicker"], paths["aggTrades"])
        d = pd.read_pickle(proc_dir / f"ETHUSDT-{day}.pkl")  # our own file from `mmsim binance`
        MID[day] = (d["bid100"] + d["ask100"]) / 2
        DS[day] = d["day_start_ms"]
    train, test = days[:n_train], days[n_train:]
    QN = {0: "touch (optimistic)", 1: "prorata", 2: "pessimistic"}

    def total(day_list, **kw):
        rs = [bt.run_replay(EV[d], size=size, max_inv=max_inv, day_start_ms=DS[d], **kw)
              for d in day_list]
        g = sum(r["gross_pnl"] for r in rs)
        nt = sum(r["notional"] for r in rs)
        mo = np.nanmean([bt.fill_markouts(r, MID[d], DS[d], 1.0) for r, d in zip(rs, day_list)])
        return {"gross": g, "notional": nt, "fills": sum(r["n_fills"] for r in rs),
                "orders": sum(r["n_orders"] for r in rs),
                "break_even_fee_bps": 1e4 * g / nt if nt else float("nan"),
                "markout_1s": mo,
                "worst_day": min(r["gross_pnl"] for r in rs),
                "max_abs_inventory_end": max(abs(r["final_inventory"]) for r in rs)}

    # ---- walk-forward tuning of the signal thresholds on the training days only
    imb_grid = [0.3, 0.5, 0.7, 0.9, 2.0]            # 2.0 = imbalance signal off
    flow_grid = [1.0, 3.0, 10.0, 30.0, np.inf]      # inf = flow signal off
    tune_rows = []
    for imb in imb_grid:
        for fl in flow_grid:
            r = total(train, latency_ms=tune_latency, queue_model=1, strategy=1,
                      imb_thr=imb, flow_thr=fl)
            tune_rows.append({"imb_thr": imb, "flow_thr": fl, **r})
    tune = pd.DataFrame(tune_rows)
    tune.to_csv(REPORTS / "backtest_tuning.csv", index=False)
    best = tune.loc[tune["gross"].idxmax()]
    imb_b, fl_b = float(best["imb_thr"]), float(best["flow_thr"])
    print(f"train days {train} | test days {test} | size {size} ETH, max inventory {max_inv}")
    print(f"tuned on train only (queue model 1, latency {tune_latency:g} ms): "
          f"imbalance threshold {imb_b}, flow threshold {fl_b}  "
          f"(train gross {best['gross']:.0f}; always-quote train gross "
          f"{total(train, latency_ms=tune_latency, queue_model=1, strategy=0)['gross']:.0f})")

    rows = []
    for split, dl in (("train", train), ("test", test)):
        for qm in (0, 1, 2):
            for lat in latencies:
                for name, kw in (("always quote", dict(strategy=0)),
                                 ("cancel on signal", dict(strategy=1, imb_thr=imb_b,
                                                           flow_thr=fl_b))):
                    r = total(dl, latency_ms=lat, queue_model=qm, **kw)
                    rows.append({"split": split, "strategy": name, "queue_model": QN[qm],
                                 "latency_ms": lat, **r})
    out = pd.DataFrame(rows)
    for f in fees:
        out[f"net_at_fee_{f:g}bps"] = out["gross"] - f * 1e-4 * out["notional"]
    out.to_csv(REPORTS / "backtest_results.csv", index=False)

    # ---- placebo baseline on the test days (fills decoupled from the book)
    shifts = [3600, 7200, 14400][:n_placebo]
    prow = []
    for name, kw in (("always quote", dict(strategy=0)),
                     ("cancel on signal", dict(strategy=1, imb_thr=imb_b, flow_thr=fl_b))):
        for qm in (0, 1, 2):
            g = []
            for sh in shifts:
                gs = 0.0
                for d in test:
                    pev = bt.placebo_events(EV[d], MID[d], DS[d], sh * 1000.0)
                    gs += bt.run_replay(pev, size=size, max_inv=max_inv, latency_ms=tune_latency,
                                        queue_model=qm, day_start_ms=DS[d], **kw)["gross_pnl"]
                g.append(gs)
            prow.append({"strategy": name, "queue_model": QN[qm], "placebo_gross_mean": np.mean(g),
                         "placebo_gross_sd": np.std(g, ddof=1) if len(g) > 1 else float("nan")})
    plc = pd.DataFrame(prow)
    plc.to_csv(REPORTS / "backtest_placebo.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = ["strategy", "queue_model", "latency_ms", "gross", "fills", "notional",
            "break_even_fee_bps", "markout_1s", "worst_day"]
    for split in ("train", "test"):
        print(f"\n=== {split} days: gross PnL in USDT (no fees), break-even maker fee in bps "
              f"(negative = a rebate is needed) ===")
        print(out[out["split"] == split][show].round(3).to_string(index=False))
    print("\n=== placebo on the test days, latency %g ms (fills decoupled from book and price "
          "moves; remaining loss = latency / stale-quote cost) ===" % tune_latency)
    print(plc.round(0).to_string(index=False))

    # ---- figure: equity curves on the test days, queue model 1
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, kw in (("always quote", dict(strategy=0)),
                     ("cancel on signal", dict(strategy=1, imb_thr=imb_b, flow_thr=fl_b))):
        eq = []
        for d in test:
            r = bt.run_replay(EV[d], size=size, max_inv=max_inv, latency_ms=tune_latency,
                              queue_model=1, day_start_ms=DS[d], **kw)
            e = r["equity"]
            eq.append(e - e[0] if len(e) else e)
        base = 0.0; xs = []; ys = []
        for e in eq:
            xs.append(np.arange(len(e)) / 60.0 + (xs[-1][-1] + 1 / 60 if xs else 0))
            ys.append(e + base); base = ys[-1][-1]
        ax.plot(np.concatenate(xs), np.concatenate(ys), label=name)
    ax.axhline(0, color="grey", lw=0.8); ax.set_xlabel("hours across the test days")
    ax.set_ylabel("gross equity (USDT, no fees)")
    ax.set_title(f"Replay backtest, queue model 1, latency {tune_latency:g} ms")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(REPORTS / "figures" / "backtest_equity.png", dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(prog="mmsim")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="compare AS vs symmetric quoting")
    r.add_argument("--paths", type=int, default=2000)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--q-max", type=int, default=None)
    r.add_argument("--pi", type=float, default=0.0, help="informed share of flow")
    r.add_argument("--rho", type=float, default=1.0, help="informed signal accuracy")
    r.add_argument("--horizon", type=int, default=10, help="informed look-ahead, steps")
    r.add_argument("--params-json", default=None,
                   help="calibration_<symbol>.json from `mmsim calibrate`: use its price scale")
    w = sub.add_parser("sweep", help="best gamma vs. informed share")
    w.add_argument("--paths", type=int, default=10000)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--pis", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    w.add_argument("--gammas", type=float, nargs="+",
                   default=[0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5])
    w.add_argument("--utility", type=float, default=0.1, help="CE risk aversion")
    w.add_argument("--rho", type=float, default=1.0)
    w.add_argument("--horizon", type=int, default=10)
    d = sub.add_parser("adaptive", help="markout-based widening vs. oracle benchmarks")
    d.add_argument("--paths", type=int, default=10000)
    d.add_argument("--tune-seed", type=int, default=1)
    d.add_argument("--eval-seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    d.add_argument("--pis", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    d.add_argument("--base-gamma", type=float, default=0.03)
    d.add_argument("--utility", type=float, default=0.1)
    d.add_argument("--rho", type=float, default=1.0)
    d.add_argument("--horizon", type=int, default=10)
    g = sub.add_parser("regime", help="switching informed share: adaptive vs benchmarks")
    g.add_argument("--paths", type=int, default=10000)
    g.add_argument("--tune-seed", type=int, default=1)
    g.add_argument("--eval-seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    g.add_argument("--durations", type=float, nargs="+", default=[10, 20, 40, 80],
                   help="mean toxic duration in steps")
    g.add_argument("--toxic-fraction", type=float, default=0.25)
    g.add_argument("--pi-low", type=float, default=0.1)
    g.add_argument("--pi-high", type=float, default=0.8)
    g.add_argument("--base-gamma", type=float, default=0.03)
    g.add_argument("--utility", type=float, default=0.1)
    g.add_argument("--rho", type=float, default=1.0)
    g.add_argument("--horizon", type=int, default=10)
    c = sub.add_parser("calibrate", help="price scale and spread proxies from EODHD bars")
    c.add_argument("--symbols", nargs="+", default=["EUNL.XETRA", "XDWD.XETRA", "EUN5.XETRA"])
    c.add_argument("--start", default=str(date.today() - timedelta(days=365)))
    c.add_argument("--end", default=str(date.today()))
    c.add_argument("--config", default=None, help="config.yaml with eodhd_api_key "
                   "(default: $EODHD_API_KEY, else nearest config.yaml)")
    c.add_argument("--cache", default="data/raw")
    c.add_argument("--spread-bps", type=float, default=5.0,
                   help="ASSUMED quoted spread in bps of price used to set k and gamma; the "
                        "bar-based proxies are too unreliable to pick it. Replace with a "
                        "quoted spread you have observed")
    b = sub.add_parser("binance", help="A, k, adverse selection from Binance quotes+trades")
    b.add_argument("--symbol", default="ETHUSDT")
    b.add_argument("--days", nargs="+", default=["2024-03-26", "2024-03-27", "2024-03-28",
                                                 "2024-03-29", "2024-03-30"])
    b.add_argument("--raw", default="data/binance/raw")
    b.add_argument("--processed", default="data/binance")
    b.add_argument("--d-lo-ticks", type=float, default=2.5,
                   help="start of the exponential fit, in ticks from the mid")
    b.add_argument("--d-hi", type=float, default=0.4, help="end of the fit window (USDT)")
    b.add_argument("--boot", type=int, default=500)
    b.add_argument("--sim-T", type=float, default=300.0)
    b.add_argument("--sim-dt", type=float, default=0.2)
    m = sub.add_parser("micro-study", help="informed-flow studies at the Binance-calibrated scale")
    m.add_argument("--params-json", default="reports/calibration_ETHUSDT_micro.json")
    m.add_argument("--paths", type=int, default=3000)
    m.add_argument("--tune-seed", type=int, default=1)
    m.add_argument("--eval-seeds", type=int, nargs="+", default=[100, 101, 102])
    m.add_argument("--pis", type=float, nargs="+", default=[0.0, 0.25, 0.5, 0.75, 1.0])
    m.add_argument("--utility", type=float, default=0.1)
    k_ = sub.add_parser("backtest", help="L1 queue-aware replay backtest on Binance data")
    k_.add_argument("--days", nargs="+", default=["2024-03-26", "2024-03-27", "2024-03-28",
                                                  "2024-03-29", "2024-03-30"])
    k_.add_argument("--train", type=int, default=3, help="first N days are used for tuning")
    k_.add_argument("--raw", default="data/binance/raw")
    k_.add_argument("--processed", default="data/binance")
    k_.add_argument("--size", type=float, default=1.0, help="quote size in ETH")
    k_.add_argument("--max-inv", type=float, default=5.0)
    k_.add_argument("--latencies", type=float, nargs="+", default=[25.0, 50.0, 100.0, 200.0])
    k_.add_argument("--tune-latency", type=float, default=50.0)
    k_.add_argument("--fees", type=float, nargs="+", default=[2.0, 0.0, -1.0],
                    help="illustrative maker fees in bps of notional; check your own tier")
    k_.add_argument("--placebo", type=int, default=3)
    f_ = sub.add_parser("ml-features", help="features and labels per day (no model training)")
    f_.add_argument("--days", nargs="+", default=None)
    t_ = sub.add_parser("ml-train", help="walk-forward LightGBM training; saves scores per day")
    t_.add_argument("--days", nargs="+", default=None)
    t_.add_argument("--train", type=int, default=3, help="first N days are train days")
    t_.add_argument("--stride", type=int, default=5, help="use every N-th 100 ms bin to train")
    t_.add_argument("--trees", type=int, default=200)
    mb_ = sub.add_parser("ml-backtest", help="replay backtest with the model's cancel signal")
    mb_.add_argument("--days", nargs="+", default=None)
    mb_.add_argument("--train", type=int, default=3)
    mb_.add_argument("--tune-latency", type=float, default=50.0)
    pr_ = sub.add_parser("ml-priority", help="counterfactual: pause instead of cancel (keeps queue place)")
    pr_.add_argument("--days", nargs="+", default=None)
    pr_.add_argument("--train", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "ml-priority":
        from . import mlpipeline as mp
        mp.priority(a.days or mp.DEFAULT_DAYS, a.train)
    elif a.cmd in ("ml-features", "ml-train", "ml-backtest"):
        from . import mlpipeline as mp
        days = a.days or mp.DEFAULT_DAYS
        if a.cmd == "ml-features":
            mp.build_features(days)
        elif a.cmd == "ml-train":
            _, metrics, _ = mp.train(days, a.train, stride=a.stride, n_trees=a.trees)
            print(metrics.round(4).to_string(index=False))
        else:
            mp.backtest(days, a.train, tune_latency=a.tune_latency)
    elif a.cmd == "backtest":
        backtest_cmd(a.days, a.train, a.raw, a.processed, a.size, a.max_inv, a.latencies,
                     a.tune_latency, a.fees, a.placebo)
    elif a.cmd == "micro-study":
        micro_study(a.params_json, a.paths, a.tune_seed, a.eval_seeds, a.pis, a.utility)
    elif a.cmd == "binance":
        binance_cal(a.symbol, a.days, a.raw, a.processed, a.d_lo_ticks, a.d_hi, a.boot,
                    a.sim_T, a.sim_dt)
    elif a.cmd == "calibrate":
        calibrate(a.symbols, a.start, a.end, a.config, a.cache, a.spread_bps)
    elif a.cmd == "run":
        run(a.paths, a.seed, a.q_max, a.pi, a.rho, a.horizon, a.params_json)
    elif a.cmd == "regime":
        regime(a.paths, a.tune_seed, a.eval_seeds, a.durations, a.toxic_fraction, a.pi_low,
               a.pi_high, a.base_gamma, a.utility, a.rho, a.horizon)
    elif a.cmd == "adaptive":
        adaptive(a.paths, a.tune_seed, a.eval_seeds, a.pis, a.base_gamma, a.utility,
                 a.rho, a.horizon)
    elif a.cmd == "sweep":
        sweep(a.paths, a.seed, a.pis, a.gammas, a.utility, a.rho, a.horizon)


if __name__ == "__main__":
    main()
