from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import crosscheck, db, quality
from .analysis import market
from .battery.backtest import annualise, run_backtest
from .battery.optimizer import Battery
from .config import FIG_DIR
from .ingest.energy_charts import _month_chunks

log = logging.getLogger("depower")


def _month_done(con, start: str, end: str, source: str) -> bool:
    """A month counts as ingested if it ended before today and has (nearly) complete load-forecast rows."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    if e >= pd.Timestamp.today().normalize():
        return False  # current month is still growing: always refresh
    expected_hours = ((e - s).days + 1) * 24
    n = con.execute(
        "SELECT count(*) FROM generation WHERE source=? AND kind='forecast' AND psr='solar' "
        "AND ts_utc >= ? AND ts_utc < ?",
        [source, s.to_pydatetime(), (e + pd.Timedelta(days=1)).to_pydatetime()],
    ).fetchall()[0][0]
    return n >= 0.95 * expected_hours


def cmd_ingest(a: argparse.Namespace) -> None:
    con = db.connect()
    if a.source == "energy_charts":
        from .ingest import energy_charts as src

        def fetch(s, e):
            return (src.fetch_day_ahead_prices(s, e), src.fetch_public_power(s, e),
                    src.fetch_public_power_forecast(s, e))
    else:
        from .ingest import entsoe as src

        def fetch(s, e):
            return src.fetch_day_ahead_prices(s, e), src.fetch_wind_solar(s, e), None

    # ENTSO-E has ~40 s fixed latency per request, so it is fetched in larger batches than Energy-Charts.
    per = a.chunk_months or (3 if a.source == "entsoe" else 1)
    singles = list(_month_chunks(a.start, a.end))
    failed: list[tuple[str, str]] = []
    months = [(singles[k][0], singles[min(k + per, len(singles)) - 1][1]) for k in range(0, len(singles), per)]
    for i, (s, e) in enumerate(months, 1):
        group = [m for m in singles if s <= m[0] <= e]
        if not a.force and all(_month_done(con, ms, me, a.source) for ms, me in group):
            log.info("[%d/%d] %s..%s already ingested, skipping (use --force to refetch)", i, len(months), s[:7], e[:7])
            continue
        # Fetch everything for the month first, then write: a month is either complete or absent.
        try:
            prices, gen, gen2 = fetch(s, e)
        except Exception as exc:  # one bad batch must not lose the others; report at the end
            log.error("[%d/%d] %s..%s FAILED: %s: %s", i, len(months), s[:7], e[:7], type(exc).__name__, str(exc)[:200])
            failed.append((s[:7], e[:7]))
            continue
        n1 = db.upsert(con, "day_ahead_price", prices)
        n2 = db.upsert(con, "generation", gen) + (db.upsert(con, "generation", gen2) if gen2 is not None else 0)
        log.info("[%d/%d] %s..%s: %d price rows, %d generation rows", i, len(months), s[:7], e[:7], n1, n2)

    if failed:
        log.error("%d batch(es) failed: %s. Re-run the same command; finished batches are skipped.",
                  len(failed), ", ".join(f"{x}..{y}" for x, y in failed))

    # quality report, per source (the same timestamp legitimately exists once per source)
    for src_name, res in con.execute(
        "SELECT DISTINCT source, resolution_min FROM day_ahead_price ORDER BY 1, 2"
    ).fetchall():
        df = con.execute(
            "SELECT ts_utc FROM day_ahead_price WHERE source=? AND resolution_min=? ORDER BY ts_utc",
            [src_name, res],
        ).df()
        gaps = quality.find_gaps(df["ts_utc"], res)
        dups = quality.count_duplicates(df["ts_utc"])
        log.info("price [%s] %d-min: %d rows, %d gaps (%d steps missing), %d dups", src_name, res, len(df),
                 len(gaps), int(gaps["missing_steps"].sum()) if len(gaps) else 0, dups)
    if failed:
        raise SystemExit(1)


def _load_prices(con, source: str = "energy_charts") -> pd.DataFrame:
    df = con.execute(
        "SELECT ts_utc, resolution_min, price_eur_mwh FROM day_ahead_price WHERE source=? ORDER BY ts_utc",
        [source],
    ).df()
    if df.empty:
        raise SystemExit("No price data in the database yet. Run `make ingest` first (and check it finished without errors).")
    return df


def cmd_analyze(a: argparse.Namespace) -> None:
    con = db.connect()
    prices = _load_prices(con)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    neg = market.negative_price_hours(prices, "YS")
    neg.index = neg.index.year
    print("Negative-price hours per year:\n", neg.to_string())
    last_ts = pd.to_datetime(prices["ts_utc"], utc=True).max().tz_convert("Europe/Berlin")
    labels = [str(y) for y in neg.index]
    if last_ts.dayofyear < 365:
        labels[-1] = f"{neg.index[-1]}\n(to {last_ts:%b} {last_ts.day})"
    ax = neg.plot.bar(title="Hours with negative day-ahead price (DE-LU)")
    ax.set_xticklabels(labels, rotation=0)
    ax.set_xlabel("year"); ax.set_ylabel("hours")
    plt.tight_layout(); plt.savefig(FIG_DIR / "negative_hours.png", dpi=150); plt.close()

    solar = con.execute(
        "SELECT ts_utc, mw FROM generation WHERE psr='solar' AND kind='actual' AND source='energy_charts'"
    ).df()
    hourly_p = quality.to_hourly(prices, "price_eur_mwh")
    hourly_s = quality.to_hourly(solar, "mw")
    cap = market.solar_capture_rate(hourly_p, hourly_s, "MS")
    print("Capture rate (last 12 months):\n", cap.tail(12).round(2).to_string())
    cap_plot = cap.iloc[:-1] if last_ts.day < 25 else cap  # drop a barely started last month
    ax = cap_plot["capture_rate"].plot(title="Solar capture rate, complete months (generation-weighted / baseload price)")
    ax.axhline(1.0, color="grey", lw=0.8); ax.set_ylabel("ratio"); ax.set_xlabel("month")
    plt.tight_layout(); plt.savefig(FIG_DIR / "capture_rate.png", dpi=150); plt.close()

    spread = market.daily_spread(prices)
    ax = spread.rolling(30).mean().plot(title="Daily max-min price spread, 30-day mean")
    ax.set_ylabel("EUR/MWh"); ax.set_xlabel("date")
    plt.tight_layout(); plt.savefig(FIG_DIR / "daily_spread.png", dpi=150); plt.close()


def cmd_backtest(a: argparse.Namespace) -> None:
    from .battery.backtest import summarise

    con = db.connect()
    prices = _load_prices(con)
    suffix = ""
    if a.hourly:
        # Like-for-like across the 60 -> 15 min switch: average everything to hourly before optimising.
        prices = quality.to_hourly(prices, "price_eur_mwh").assign(resolution_min=60)
        suffix = "_hourly"
    daily_price = (
        prices.assign(day=pd.to_datetime(prices["ts_utc"], utc=True).dt.tz_convert("Europe/Berlin").dt.date)
        .groupby("day")["price_eur_mwh"].mean()
    )
    rows, yearly, monthly = [], [], []
    for hours in (1, 2, 4):
        bat = Battery(power_mw=10, energy_mwh=10 * hours, round_trip_eff=a.eff, max_cycles_per_day=a.cycles)
        bt = run_backtest(prices, bat)
        ann = annualise(bt, bat)
        ratio = bt["naive7_eur"].sum() / bt.loc[bt["naive7_eur"].notna(), "perfect_eur"].sum()
        rows.append({"duration_h": hours, "perfect_eur_per_mw_yr": ann["perfect_eur"],
                     "naive7_eur_per_mw_yr": ann["naive7_eur"], "naive7_share_of_perfect": ratio})

        y = summarise(bt, bat, "YS", daily_price)
        y.index = y.index.year.astype(str)
        # Sensitivity: split the latest (partial) year at the start of its price spike.
        last = bt.index.max().year
        cut = pd.Timestamp(f"{last}-10-01").date()
        start = pd.Timestamp(f"{last}-01-01").date()
        for label, sub in ((f"{last} Jan-Sep", bt[(bt.index >= start) & (bt.index < cut)]),
                           (f"{last} Oct-", bt[bt.index >= cut])):
            if len(sub):
                y.loc[label] = summarise(sub, bat, "YS", daily_price).iloc[0]
        y.insert(0, "duration_h", hours)
        yearly.append(y)
        m = summarise(bt, bat, "MS", daily_price)
        m.insert(0, "duration_h", hours)
        monthly.append(m)

    out = pd.DataFrame(rows)
    print("Overall (whole history):")
    print(out.round(2).to_string(index=False))
    yearly = pd.concat(yearly)
    show = yearly.assign(perfect_k=yearly["perfect_eur_mw_yr"] / 1e3, naive7_k=yearly["naive7_eur_mw_yr"] / 1e3)
    print("\nBy year (k EUR per MW per year, annualised from mean daily revenue):")
    print(show[["duration_h", "days", "mean_price", "perfect_k", "naive7_k", "naive_share", "naive_days_used"]]
          .round(2).to_string())
    monthly = pd.concat(monthly)
    out_dir = FIG_DIR.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / f"backtest_summary{suffix}.csv", index=False)
    yearly.to_csv(out_dir / f"backtest_by_year{suffix}.csv")
    monthly.to_csv(out_dir / f"backtest_by_month{suffix}.csv")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m2 = monthly[(monthly["duration_h"] == 2) & (monthly["days"] >= 25)]  # annualising a partial month misleads
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(m2.index, m2["perfect_eur_mw_yr"] / 1e3, width=25, label="perfect foresight", alpha=0.5)
    ax.bar(m2.index, m2["naive7_eur_mw_yr"] / 1e3, width=25, label="naive (same weekday last week)")
    ax.set_ylabel("k EUR / MW / year (annualised)")
    ax.set_title("Battery arbitrage by month (complete months), 2 h battery, 1 cycle/day, day-ahead only")
    ax.legend()
    plt.tight_layout(); plt.savefig(FIG_DIR / f"battery_monthly{suffix}.png", dpi=150); plt.close()


def cmd_sensitivity(a: argparse.Namespace) -> None:
    from .battery.sensitivity import BASE_CYCLES, BASE_EFF, BASE_HOURS, marginal_value, run_grid

    con = db.connect()
    prices = _load_prices(con)
    suffix = "_native"
    if not a.native:
        prices = quality.to_hourly(prices, "price_eur_mwh").assign(resolution_min=60)
        suffix = ""
    grid = run_grid(prices)
    out_dir = FIG_DIR.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out_dir / f"sensitivity{suffix}.csv", index=False)

    allp = grid[grid["period"] == "all"]
    cyc = allp[allp["eff"] == BASE_EFF]
    for col, title in (("naive_k", "Naive strategy"), ("perfect_k", "Perfect foresight")):
        print(f"\n{title}: k EUR/MW/year, whole history (rows: cycles/day, columns: duration h; efficiency {BASE_EFF:.0%})")
        print(cyc.pivot(index="cycles", columns="duration_h", values=col).round(1).to_string())
    print("\nMean full cycles actually used per day (perfect foresight):")
    print(cyc.pivot(index="cycles", columns="duration_h", values="full_cycles_day").round(2).to_string())

    eff = allp[(allp["duration_h"] == BASE_HOURS) & (allp["cycles"] == BASE_CYCLES)].sort_values("eff")
    print(f"\nEfficiency sweep ({BASE_HOURS} h, {BASE_CYCLES:g} cycle/day), k EUR/MW/year:")
    print(eff[["eff", "perfect_k", "naive_k", "naive_share"]].round(3).to_string(index=False))

    mv = marginal_value(grid)
    print(f"\nValue of extra cycles ({BASE_HOURS} h battery, perfect foresight), EUR per MWh discharged:")
    print(mv.round(1).to_string(index=False))

    yr = grid[(grid["period"] != "all") & (grid["duration_h"] == BASE_HOURS) & (grid["eff"] == BASE_EFF)]
    print(f"\nNaive strategy by year, {BASE_HOURS} h battery, k EUR/MW/year, by cycle limit:")
    print(yr.pivot(index="cycles", columns="period", values="naive_k").round(1).to_string())

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for h, g in cyc.groupby("duration_h"):
        axes[0].plot(g["cycles"], g["naive_k"], marker="o", label=f"{h} h")
    axes[0].set(xlabel="max cycles per day", ylabel="k EUR / MW / year", title="Naive strategy vs cycle limit")
    axes[0].legend()
    axes[1].plot(eff["eff"] * 100, eff["naive_k"], marker="o", label="naive")
    axes[1].plot(eff["eff"] * 100, eff["perfect_k"], marker="o", label="perfect")
    axes[1].set(xlabel="round-trip efficiency (%)", ylabel="k EUR / MW / year", title=f"Efficiency sweep ({BASE_HOURS} h, {BASE_CYCLES:g} cycle/day)")
    axes[1].legend()
    plt.tight_layout(); plt.savefig(FIG_DIR / f"sensitivity{suffix}.png", dpi=150); plt.close()


def cmd_forecast(a: argparse.Namespace) -> None:
    from .battery.optimizer import Battery
    from .forecast import features as F
    from .forecast.model import walk_forward
    from .forecast.strategy import accuracy, common_days, evaluate, paired_block_bootstrap, summarise_periods

    con = db.connect()
    df = F.build_features(F.load_frame(con))
    log.info("walk-forward training from %s (monthly retrain, expanding window)", a.first_test)
    preds = {
        "naive7": df["lag168"],
        "avg7": df["avg7"],
        "model_lags": walk_forward(df, F.FEATURE_SETS["lags_only"], a.first_test),
        "model_full": walk_forward(df, F.FEATURE_SETS["full"], a.first_test),
    }
    n_days = len(common_days(df, preds))
    log.info("%d days are complete for every strategy (all strategies are compared on exactly these days)", n_days)

    out_dir = FIG_DIR.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    all_rows, fig_data = [], {}
    for cycles in (float(c) for c in a.cycles.split(",")):
        bat = Battery(power_mw=10, energy_mwh=10 * a.hours, round_trip_eff=a.eff, max_cycles_per_day=cycles)
        rev, pts = evaluate(df, preds, bat)
        tab = summarise_periods(rev, bat.power_mw)
        names = list(preds)
        print(f"\n=== {a.hours} h battery, {cycles:g} cycle(s)/day, efficiency {a.eff:.0%}: k EUR/MW/year (share of perfect) ===")
        show = pd.DataFrame({"days": tab["days"], "perfect": tab["perfect_k"].round(1)})
        for n in names:
            show[n] = tab[f"{n}_k"].round(1).astype(str) + " (" + (tab[f"{n}_share"] * 100).round(0).astype(int).astype(str) + "%)"
        print(show.to_string())
        for x, y in (("model_full", "avg7"), ("model_full", "model_lags"), ("model_lags", "avg7")):
            r = paired_block_bootstrap(rev[x], rev[y])
            k = 365 / bat.power_mw / 1e3
            print(f"  {x} - {y}: {r['mean'] * k:+.1f} k EUR/MW/yr  (95% CI {r['lo'] * k:+.1f} .. {r['hi'] * k:+.1f}, {r['n']} days)")
        tab.insert(0, "cycles", cycles)
        all_rows.append(tab)
        fig_data[cycles] = tab
        if cycles == 1.0 or "acc" not in locals():
            acc = accuracy(pts, names)
    print("\n=== Price forecast accuracy on the common days, EUR/MWh ===")
    print(acc.round(2).to_string())
    pd.concat(all_rows).to_csv(out_dir / "forecast_revenue.csv")
    acc.to_csv(out_dir / "forecast_accuracy.csv")

    first = next(iter(fig_data.values()))
    labels = [i for i in first.index if i != "all"]
    fig, axes = plt.subplots(1, len(fig_data), figsize=(6 * len(fig_data), 4), squeeze=False)
    for ax, (cy, tab) in zip(axes[0], fig_data.items()):
        t = tab.loc[labels]
        w = 0.2
        for k, n in enumerate(list(preds)):
            ax.bar([i + (k - 1.5) * w for i in range(len(labels))], t[f"{n}_share"] * 100, w, label=n)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=20)
        ax.set_ylim(0, 100); ax.set_ylabel("% of perfect-foresight revenue"); ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"{a.hours} h battery, {cy:g} cycle/day")
        ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    plt.tight_layout(); plt.savefig(FIG_DIR / "forecast_strategies.png", dpi=150); plt.close()


def cmd_robustness(a: argparse.Namespace) -> None:
    """How much of the forecast strategy's edge survives when the wind/solar forecast is unavailable or worse?"""
    from .battery.optimizer import Battery
    from .forecast import features as F
    from .forecast.model import walk_forward
    from .forecast.strategy import accuracy, common_days, evaluate, paired_block_bootstrap, summarise_periods

    con = db.connect()
    frame = F.load_frame(con)
    df = F.build_features(frame)
    noise_levels = [float(x) for x in a.noise.split(",")]
    preds = {"naive7": df["lag168"], "avg7": df["avg7"]}
    preds["persist"] = walk_forward(df, F.FEATURE_SETS["persist"], a.first_test)
    preds["load_only"] = walk_forward(df, F.FEATURE_SETS["load_only"], a.first_test)
    for k in noise_levels:
        dfk = F.build_features(frame, noise_k=k, seed=0)
        preds[f"full_noise{k:g}"] = walk_forward(dfk, F.FEATURE_SETS["full"], a.first_test)
    preds["full"] = walk_forward(df, F.FEATURE_SETS["full"], a.first_test)
    order = ["naive7", "avg7", "persist", "load_only"] + [f"full_noise{k:g}" for k in noise_levels] + ["full"]
    preds = {n: preds[n] for n in order}
    log.info("%d days complete for every variant", len(common_days(df, preds)))

    out_dir = FIG_DIR.parent
    rows_all = []
    for cycles in (float(c) for c in a.cycles.split(",")):
        bat = Battery(power_mw=10, energy_mwh=10 * a.hours, round_trip_eff=a.eff, max_cycles_per_day=cycles)
        rev, pts = evaluate(df, preds, bat)
        tab = summarise_periods(rev, bat.power_mw)
        k = 365 / bat.power_mw / 1e3
        res = pd.DataFrame({n: tab[f"{n}_share"] * 100 for n in order}).T.round(1)
        print(f"\n=== Share of perfect-foresight revenue (%), {a.hours} h, {cycles:g} cycle/day, eff {a.eff:.0%} ===")
        print(res.to_string())
        print("\nDifference vs avg7, k EUR/MW/yr over all days (95% block-bootstrap CI):")
        for n in order:
            if n in ("avg7",):
                continue
            r = paired_block_bootstrap(rev[n], rev["avg7"])
            print(f"  {n:<14} {r['mean'] * k:+6.1f}  ({r['lo'] * k:+.1f} .. {r['hi'] * k:+.1f})")
        res.insert(0, "cycles", cycles)
        rows_all.append(res)
        if "acc" not in locals():
            acc = accuracy(pts, order)
    print("\nHourly price error on the common days (EUR/MWh):")
    print(acc.round(2).to_string())
    pd.concat(rows_all).to_csv(out_dir / "forecast_robustness.csv")
    acc.to_csv(out_dir / "forecast_robustness_accuracy.csv")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    first = rows_all[0]
    fig, ax = plt.subplots(figsize=(9, 4))
    vals = first["all"]
    bars = ax.bar(vals.index, vals.values, color=["#999", "#999"] + ["#4c78a8"] * (len(vals) - 2))
    ax.bar_label(bars, fmt="%.1f", fontsize=9, label_type="center", color="white")
    ax.axhline(vals["avg7"], color="k", lw=0.8, ls="--", label=f"avg7 baseline ({vals['avg7']:.1f} %)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("% of perfect-foresight revenue")
    ax.set_title("Forecast strategy under weaker wind/solar information (1 cycle/day)")
    plt.xticks(rotation=25); plt.tight_layout()
    plt.savefig(FIG_DIR / "forecast_robustness.png", dpi=150); plt.close()


def cmd_crosscheck(a: argparse.Namespace) -> None:
    con = db.connect()
    out = crosscheck.run(con)
    print(out)
    (FIG_DIR.parent / "crosscheck.md").write_text(out)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="depower")
    sub = ap.add_subparsers(required=True)

    i = sub.add_parser("ingest"); i.set_defaults(fn=cmd_ingest)
    i.add_argument("--source", choices=["energy_charts", "entsoe"], default="energy_charts")
    i.add_argument("--start", default="2023-01-01")
    i.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))
    i.add_argument("--chunk-months", type=int, default=0, help="months per request batch (default: 1, or 3 for entsoe)")
    i.add_argument("--force", action="store_true", help="refetch months that are already in the database")

    an = sub.add_parser("analyze"); an.set_defaults(fn=cmd_analyze)

    c = sub.add_parser("crosscheck"); c.set_defaults(fn=cmd_crosscheck)

    sv = sub.add_parser("sensitivity"); sv.set_defaults(fn=cmd_sensitivity)
    sv.add_argument("--native", action="store_true", help="use native 15-min prices instead of hourly-averaged")

    f = sub.add_parser("forecast"); f.set_defaults(fn=cmd_forecast)
    f.add_argument("--first-test", default="2024-01-01")
    f.add_argument("--cycles", default="1,2", help="comma-separated cycle limits to evaluate")
    f.add_argument("--hours", type=int, default=2)
    f.add_argument("--eff", type=float, default=0.90)

    rb = sub.add_parser("robustness"); rb.set_defaults(fn=cmd_robustness)
    rb.add_argument("--first-test", default="2024-01-01")
    rb.add_argument("--cycles", default="1", help="comma-separated cycle limits")
    rb.add_argument("--noise", default="0.5,1,2", help="extra wind/solar forecast noise levels (x forecast error std)")
    rb.add_argument("--hours", type=int, default=2)
    rb.add_argument("--eff", type=float, default=0.90)

    b = sub.add_parser("backtest"); b.set_defaults(fn=cmd_backtest)
    b.add_argument("--eff", type=float, default=0.90, help="round-trip efficiency")
    b.add_argument("--cycles", type=float, default=1.0, help="max full cycles per day")
    b.add_argument("--hourly", action="store_true", help="average 15-min prices to hourly first (like-for-like over time)")

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
