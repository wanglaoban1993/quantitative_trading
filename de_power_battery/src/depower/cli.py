from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import db, quality
from .analysis import market
from .battery.backtest import annualise, run_backtest
from .battery.optimizer import Battery
from .config import FIG_DIR

log = logging.getLogger("depower")


def cmd_ingest(a: argparse.Namespace) -> None:
    con = db.connect()
    if a.source == "energy_charts":
        from .ingest import energy_charts as src
        n1 = db.upsert(con, "day_ahead_price", src.fetch_day_ahead_prices(a.start, a.end))
        n2 = db.upsert(con, "generation", src.fetch_public_power(a.start, a.end))
        n2 += db.upsert(con, "generation", src.fetch_public_power_forecast(a.start, a.end))
    else:
        from .ingest import entsoe as src
        n1 = db.upsert(con, "day_ahead_price", src.fetch_day_ahead_prices(a.start, a.end))
        n2 = db.upsert(con, "generation", src.fetch_wind_solar(a.start, a.end))
    log.info("upserted %d price rows, %d generation rows", n1, n2)

    # quality report
    for res in (60, 15):
        df = con.execute(
            "SELECT ts_utc FROM day_ahead_price WHERE resolution_min=? ORDER BY ts_utc", [res]
        ).df()
        if df.empty:
            continue
        gaps = quality.find_gaps(df["ts_utc"], res)
        dups = quality.count_duplicates(df["ts_utc"])
        log.info("price %d-min: %d rows, %d gaps (%d steps missing), %d dups",
                 res, len(df), len(gaps), int(gaps["missing_steps"].sum()) if len(gaps) else 0, dups)


def _load_prices(con, source: str = "energy_charts") -> pd.DataFrame:
    return con.execute(
        "SELECT ts_utc, resolution_min, price_eur_mwh FROM day_ahead_price WHERE source=? ORDER BY ts_utc",
        [source],
    ).df()


def cmd_analyze(a: argparse.Namespace) -> None:
    con = db.connect()
    prices = _load_prices(con)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    neg = market.negative_price_hours(prices, "YS")
    neg.index = neg.index.year
    print("Negative-price hours per year:\n", neg.to_string())
    ax = neg.plot.bar(title="Hours with negative day-ahead price (DE-LU)")
    ax.set_xlabel("year"); ax.set_ylabel("hours")
    plt.tight_layout(); plt.savefig(FIG_DIR / "negative_hours.png", dpi=150); plt.close()

    solar = con.execute(
        "SELECT ts_utc, mw FROM generation WHERE psr='solar' AND kind='actual' AND source='energy_charts'"
    ).df()
    hourly_p = quality.to_hourly(prices, "price_eur_mwh")
    hourly_s = quality.to_hourly(solar, "mw")
    cap = market.solar_capture_rate(hourly_p, hourly_s, "MS")
    print("Capture rate (last 12 months):\n", cap.tail(12).round(2).to_string())
    ax = cap["capture_rate"].plot(title="Solar capture rate (generation-weighted / baseload price)")
    ax.axhline(1.0, color="grey", lw=0.8); ax.set_ylabel("ratio")
    plt.tight_layout(); plt.savefig(FIG_DIR / "capture_rate.png", dpi=150); plt.close()

    spread = market.daily_spread(prices)
    ax = spread.rolling(30).mean().plot(title="Daily max-min price spread, 30-day mean")
    ax.set_ylabel("EUR/MWh")
    plt.tight_layout(); plt.savefig(FIG_DIR / "daily_spread.png", dpi=150); plt.close()


def cmd_backtest(a: argparse.Namespace) -> None:
    con = db.connect()
    prices = _load_prices(con)
    rows = []
    for hours in (1, 2, 4):
        bat = Battery(power_mw=10, energy_mwh=10 * hours, round_trip_eff=a.eff, max_cycles_per_day=a.cycles)
        bt = run_backtest(prices, bat)
        ann = annualise(bt, bat)
        ratio = bt["naive7_eur"].sum() / bt.loc[bt["naive7_eur"].notna(), "perfect_eur"].sum()
        rows.append({"duration_h": hours, "perfect_eur_per_mw_yr": ann["perfect_eur"],
                     "naive7_eur_per_mw_yr": ann["naive7_eur"], "naive7_share_of_perfect": ratio})
    out = pd.DataFrame(rows)
    print(out.round(2).to_string(index=False))
    FIG_DIR.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FIG_DIR.parent / "backtest_summary.csv", index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="depower")
    sub = ap.add_subparsers(required=True)

    i = sub.add_parser("ingest"); i.set_defaults(fn=cmd_ingest)
    i.add_argument("--source", choices=["energy_charts", "entsoe"], default="energy_charts")
    i.add_argument("--start", default="2023-01-01")
    i.add_argument("--end", default=pd.Timestamp.today().strftime("%Y-%m-%d"))

    an = sub.add_parser("analyze"); an.set_defaults(fn=cmd_analyze)

    b = sub.add_parser("backtest"); b.set_defaults(fn=cmd_backtest)
    b.add_argument("--eff", type=float, default=0.90, help="round-trip efficiency")
    b.add_argument("--cycles", type=float, default=1.0, help="max full cycles per day")

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
