# German power market: data pipeline, solar cannibalisation, battery arbitrage

Reproducible pipeline and analysis for the DE-LU bidding zone.

1. **Pipeline**: pulls day-ahead prices and generation into DuckDB, with data-quality checks (gaps, duplicates, DST days, the 60→15-minute product switch on 2025-10-01).
2. **Market analysis**: negative-price hours, solar capture rate (cannibalisation), daily price spread.
3. **Battery dispatch backtest**: day-ahead arbitrage as a linear program; perfect-foresight upper bound vs. a naive "same weekday last week" forecast.

> Results below are placeholders until you run the full history. Do not quote numbers you have not produced.

## Quick start

```bash
make setup          # venv + dependencies
make test
make ingest         # Energy-Charts, no key needed (default 2023-01-01 → today)
make analyze        # figures -> reports/figures/
make backtest       # table   -> reports/backtest_summary.csv
```

ENTSO-E (needed for wind/solar *forecasts*, i.e. the optional forecast-error module): copy `.env.example` to `.env`, add the token, then `python -m depower.cli ingest --source entsoe`.

## Layout

```
src/depower/
  ingest/        energy_charts.py (tested live), entsoe.py (needs token, untested), netztransparenz.py (TODO reBAP)
  db.py          DuckDB schema + upsert; all timestamps UTC
  quality.py     gaps, duplicates, DST day length, hourly harmonisation, cross-source check
  analysis/market.py     negative hours, capture rate, daily spread
  battery/optimizer.py   single-day LP (scipy HiGHS)
  battery/backtest.py    rolling daily backtest, two strategies
  cli.py         ingest | analyze | backtest
tests/           battery LP with hand-computed revenues, DST/duration-weighting checks
```

## Method notes

- **Time handling**: stored in UTC; "a day" is a *local* day (23/25 h on DST changes). Negative hours are weighted by step duration so 60-min and 15-min data are comparable. Capture rate is computed on hourly-averaged data for the same reason.
- **Capture rate** = generation-weighted mean price / time-weighted mean price. Below 1 means solar sells below baseload.
- **Battery model**: efficiency split symmetrically, throughput limit in full cycles/day, SoC returns to its start value each day.

## Limitations (state these in interviews)

- Day-ahead prices only: no intraday, FCR, aFRR. Intraday continuous price data is not freely available, so this is a conservative lower bound for a real asset, not a trading return.
- No trading costs, degradation cost, market impact, or grid fees. Perfect-foresight is an unachievable bound.
- Energy-Charts solar "actual" may include estimated self-consumption/feed-in conventions; cross-check against ENTSO-E before drawing strong conclusions.
- Energy-Charts flags the endpoints used as deprecated; check for the successor API if calls fail.

## Roadmap

- [x] Ingest, storage, quality checks, tests
- [ ] Run full history (2023→today), review figures, write 3–4 findings here
- [ ] Cross-check prices Energy-Charts vs ENTSO-E (`quality.cross_check`)
- [ ] Sensitivity: efficiency, duration (1/2/4 h), cycle limit; add a model-based price forecast as third strategy
- [ ] Optional D: reBAP ingest + forecast-error cost for a hypothetical 100 MW PV portfolio
- [ ] `git init`, push, add the CV bullet with real numbers
