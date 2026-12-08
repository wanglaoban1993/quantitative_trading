# German power market: data pipeline, solar cannibalisation, battery arbitrage

Reproducible pipeline and analysis for the DE-LU bidding zone.

1. **Pipeline**: pulls day-ahead prices and generation into DuckDB, with data-quality checks (gaps, duplicates, DST days, the 60→15-minute product switch on 2025-10-01).
2. **Market analysis**: negative-price hours, solar capture rate (cannibalisation), daily price spread.
3. **Battery dispatch backtest**: day-ahead arbitrage as a linear program; perfect-foresight upper bound vs. a naive "same weekday last week" forecast.

> Numbers in the Results section come from running the full history (2023-01 to 2026-12-08). Re-run before quoting them.

## Key findings

- **Data quality**: Energy-Charts and ENTSO-E day-ahead prices agree on all 65,667 compared points (0.00 % differ by more than 0.01 EUR/MWh); ENTSO-E is missing one full day (2026-11-21).
- **Cannibalisation**: the solar capture rate falls to 0.26 in April 2026 and is close to 1.0 in winter. Negative-price hours rose from 301 (2023) to 575 (2025).
- **Battery arbitrage** (day-ahead only, 2 h battery, 1 cycle/day, hourly prices): a naive forecast earns about 42 k EUR/MW/year in 2023 and about 80 k in Jan-Sep 2026. The cycle limit matters: allowing 2 cycles/day adds about 28 %.
- **Forecast strategy**: a walk-forward gradient-boosting price forecast reaches up to 93 % of perfect-foresight revenue vs 89 % for a 7-day average, but only because of the same-day wind/solar forecast input. Without it the model is worse than the 7-day average, and the regulation does not guarantee that forecast exists before the auction.

## Quick start

```bash
make setup          # venv + dependencies
make test
make ingest         # Energy-Charts, no key needed (default 2023-01-01 → today)
make analyze        # figures -> reports/figures/
make backtest       # table   -> reports/backtest_summary.csv
make forecast       # forecast-driven strategy vs baselines -> reports/forecast_*.csv
make robustness     # forecast strategy with weaker wind/solar information
make crosscheck     # needs ENTSO-E data, see below -> reports/crosscheck.md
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

## Results (battery backtest, day-ahead only)

10 MW / 20 MWh (2 h), 90 % round-trip efficiency, at most 1 full cycle per day, prices averaged to hourly so that
years before and after the 2025-10-01 switch to 15-minute products are comparable
(`python -m depower.cli backtest --hourly`). Revenue in k EUR per MW of power per year, annualised from the mean daily revenue.

| period | mean price (EUR/MWh) | perfect foresight | naive (same weekday last week) | naive / perfect |
|---|---|---|---|---|
| 2023 | 95 | 53.0 | 41.8 | 79 % |
| 2024 | 79 | 62.5 | 49.9 | 80 % |
| 2025 | 89 | 71.3 | 57.9 | 81 % |
| 2026 Jan-Sep | 108 | 94.0 | 79.7 | 85 % |
| 2026 Oct-Dec 8 | 218 | 86.5 | 65.0 | 74 % |

- Revenue tracks price *spread*, not price *level*: 2024 had the lowest mean price but higher revenue than 2023.
- Using native 15-minute prices instead of hourly adds about 7 % to perfect-foresight revenue in 2026 (101 vs 94 for Jan-Sep), so part of the apparent jump in 2026 is the finer product, not the market. The rise from 2025 to 2026 is still about +30 % like-for-like.
- In the very high-price period from October 2026, revenue did not rise, and the naive strategy lost more ground (74 % of perfect): high and volatile prices are harder to forecast with a weekly lag.
- Sensitivity to cycle limit, efficiency and duration: see next section.

## Sensitivity (`make sensitivity` -> reports/sensitivity.csv, figures/sensitivity.png)

Whole history 2023-2026, hourly-averaged prices, 10 MW battery, k EUR per MW per year. Base case = 2 h, 1 cycle/day, 90 % efficiency.

Naive strategy by cycle limit and duration:

| cycles/day | 1 h | 2 h | 4 h |
|---|---|---|---|
| 0.5 | 16.8 | 33.6 | 63.6 |
| 1.0 | 28.8 | 56.4 | 103.3 |
| 1.5 | 35.0 | 66.7 | 113.5 |
| 2.0 | 38.7 | 72.0 | 115.4 |
| 3.0 | 38.7 | 71.9 | 115.2 |

- The 1-cycle base case is conservative: allowing 2 cycles/day raises the naive result by about 28 % (2 h: 56 -> 72). Beyond 2 cycles nothing changes: the day-ahead curve has two usable peaks. A 4 h battery uses only about 1.6 cycles/day because power, not energy, becomes the limit.
- Value of extra cycles (2 h, perfect foresight, EUR per extra MWh discharged): 75 for the 1st-to-1.0, then 30, 18, 3. If your degradation cost per MWh of throughput exceeds those figures, the extra cycles do not pay. This is why a cycle limit or a degradation cost belongs in the model.
- Efficiency: each 5 percentage points are worth about 3-4 k EUR per MW per year (about 6 %) for a 2 h battery. The naive/perfect ratio stays near 80 % across efficiencies.
- The year-by-year ranking (2023 < 2024 < 2025 < 2026) is the same for every cycle limit.

## Model-based price forecast strategy (`make forecast` -> reports/forecast_*.csv, figures/forecast_strategies.png)

Third strategy: forecast tomorrow's 24 hourly prices, optimise the battery on the forecast, settle at actual prices.

- **Model**: gradient boosting (scikit-learn `HistGradientBoostingRegressor`, fixed parameters, no tuning on the test period). Target is the price minus yesterday's mean price, which keeps it robust to level shifts such as late 2026. Walk-forward: for every calendar month the model is retrained using only earlier days.
- **Timing rule (no look-ahead)**: the forecast for day D uses prices up to D-1 and the day-ahead wind, solar and load forecasts for day D. Tests in `tests/test_forecast.py` shock day D's prices and future months' prices and check that no feature or earlier prediction changes.
- **Strategies compared on exactly the same 1,073 days (2024-01-01 to 2026-12-07)**: `naive7` (same hour last week), `avg7` (same-hour mean of the last 7 days), `model_lags` (model with price history only), `model_full` (adds wind/solar/load forecasts and residual load).

2 h battery, 1 cycle/day, 90 % efficiency, k EUR per MW per year (share of perfect foresight):

| period | perfect | naive7 | avg7 | model_lags | model_full |
|---|---|---|---|---|---|
| 2024 | 62.5 | 50.1 (80 %) | 54.5 (87 %) | 53.8 (86 %) | 57.3 (92 %) |
| 2025 | 71.3 | 57.9 (81 %) | 62.6 (88 %) | 61.7 (87 %) | 66.8 (94 %) |
| 2026 Jan-Sep | 94.0 | 79.8 (85 %) | 86.4 (92 %) | 83.3 (89 %) | 89.0 (95 %) |
| 2026 Oct- | 86.5 | 64.1 (74 %) | 74.0 (86 %) | 66.0 (76 %) | 77.7 (90 %) |
| all | 75.1 | 61.2 (82 %) | 66.6 (89 %) | 64.8 (86 %) | 69.9 (93 %) |

With 2 cycles/day the ranking is identical (all days: naive7 85 %, avg7 91 %, model_lags 89 %, model_full 93 % of perfect).

Hourly price error on the same days (EUR/MWh): MAE naive7 37.2, avg7 30.6, model_lags 25.9, model_full 15.4. After removing each day's mean (the part arbitrage uses): 22.8, 18.8, 17.3, 12.1.

Paired block bootstrap (7-day blocks), difference in k EUR/MW/year, 1 cycle/day:
- model_full vs avg7: +3.3 (95 % CI +2.3 to +4.1)
- model_full vs model_lags: +5.1 (+4.0 to +5.9)
- model_lags vs avg7: -1.8 (-2.6 to -0.8)

Findings:
- The gain comes from **fundamentals**, not from the machine-learning model itself: with price history only, the model is *worse* than a plain 7-day average. Adding wind, solar and load forecasts cuts the hourly error nearly in half.
- The advantage holds in every year and is largest in the volatile regime from October 2026 (90 % vs 86 % for avg7, 74 % for naive7).
- Even the best forecast leaves about 7 % of the perfect-foresight revenue on the table.

Caveats specific to this section:
- The wind/solar/load inputs are published day-ahead forecasts. The EU transparency regulation does not guarantee that wind/solar forecasts exist before the auction (see next section), so `model_full` is an **upper bound** that assumes a forecast of at least that quality is in hand by about 12:00 on D-1.
- One run with fixed parameters and one feature set; no hyperparameter search, but also no confirmation on a second market or period.
- Public holidays, fuel and carbon prices are not modelled (gas and carbon drive the price level, which this setup only gets through yesterday's mean).
- Still day-ahead only, hourly prices, no trading or degradation costs.

## Timing check and robustness (`make robustness` -> reports/forecast_robustness.csv, figures/forecast_robustness.png)

**What the regulation says** (Commission Regulation (EU) No 543/2013, as-adopted text; the day-ahead auction closes at 12:00 CET):

| input | deadline | before the auction? |
|---|---|---|
| total load forecast (Art. 6) | "no later than two hours before the gate closure of the day-ahead market" | yes |
| wind and solar forecast (Art. 14) | "no later than 18.00 Brussels time, one day before actual delivery" | **not guaranteed**: up to 6 h after gate closure |

I could not establish when German TSOs actually publish their wind/solar forecast in practice. I read the UK legislation.gov.uk copy of the regulation (its revised version words the Art. 14 times as 5 p.m. / 7 a.m.); I did not check the current EU consolidated text. Verify on EUR-Lex before quoting the exact clock times.

**So the question became: how much of the edge survives without a same-day wind/solar forecast?** Same 1,073 days, 2 h battery, 1 cycle/day, share of perfect-foresight revenue; all variants obey the timing rule (actuals are lagged 48 h because the afternoon of D-1 has not happened yet at the auction):

| variant | all | 2024 | 2025 | 2026 Jan-Sep | 2026 Oct- | vs avg7, k EUR/MW/yr (95 % CI) |
|---|---|---|---|---|---|---|
| naive7 | 81.5 | 80.2 | 81.1 | 84.9 | 74.1 | -5.4 (-6.5 .. -4.2) |
| avg7 (baseline) | 88.8 | 87.2 | 87.8 | 91.9 | 85.6 | |
| persist: no forecasts, lagged actuals only | 86.6 | 85.3 | 87.1 | 89.7 | 75.3 | -1.7 (-2.4 .. -0.7) |
| load_only: load forecast + lagged wind/solar actuals | 85.8 | 85.3 | 85.9 | 89.1 | 73.2 | -2.2 (-3.1 .. -1.3) |
| full, wind/solar forecast + extra noise 0.5x | 92.6 | 91.8 | 92.9 | 94.3 | 87.1 | +2.9 (+2.0 .. +3.7) |
| full, extra noise 1x (error std x1.41) | 91.5 | 90.5 | 91.5 | 93.0 | 88.6 | +2.0 (+1.2 .. +2.7) |
| full, extra noise 2x (error std x2.24) | 89.0 | 88.6 | 88.4 | 91.2 | 82.7 | +0.1 (-0.6 .. +1.0) |
| full, published forecast as-is | 93.2 | 91.7 | 93.7 | 94.7 | 89.8 | +3.3 (+2.3 .. +4.1) |

Noise = AR(1) (phi 0.9) added to the wind and solar forecasts, with std equal to k times the published forecast's own error std. This is a simulation of a weaker forecaster, not a real one.

Conclusions:
- **Without a same-day wind/solar forecast the model loses to the plain 7-day average** (persist and load_only are significantly below avg7). The whole edge comes from that one input.
- **The edge is robust to a noticeably worse forecast**: with the error std 1.4x the published one it still beats avg7 by about 2 k EUR/MW/yr; it vanishes at about 2.2x.
- A lower price error is not the same as more revenue: `persist` has a lower hourly MAE than avg7 (25.8 vs 30.6 EUR/MWh) but earns less, because arbitrage depends on the within-day shape and on the timing of peaks.
- Practical reading: the strategy is only as good as the wind/solar forecast available at about 12:00 on D-1. In this setup the forecast input, not the price model, is the central asset.

## Data validation (`make crosscheck` -> reports/crosscheck.md)

Energy-Charts and ENTSO-E were loaded side by side and compared point by point (2023-01 to 2026-12):

- Day-ahead prices: 65,667 matching timestamps, 0.00 % differ by more than 0.01 EUR/MWh. One full day (96 quarter-hours) is missing in ENTSO-E and present in Energy-Charts.
- Day-ahead wind/solar forecasts: mean ratio 0.99-1.00, correlation >= 0.9999.
- Actuals: correlation >= 0.9995, level 2-4 % lower in Energy-Charts for solar and onshore wind.
- Agreement of the two sources shows the pipeline parses correctly and each source is internally consistent. It does not by itself explain why prices rose sharply in late 2026.

## Limitations

- Day-ahead prices only: no intraday, FCR, aFRR. Intraday continuous price data is not freely available, so this is a conservative lower bound for a real asset, not a trading return.
- No trading costs, degradation cost, market impact, or grid fees. Perfect-foresight is an unachievable bound.
- Energy-Charts "actual" generation sits slightly below ENTSO-E's (solar about 3.7 % lower on average), most likely a definition difference. Ratios such as the capture rate are barely affected; absolute MW values are.
- Energy-Charts flags the endpoints used as deprecated; check for the successor API if calls fail.

## Data sources and licences

- Energy-Charts API (Fraunhofer ISE): prices and generation, CC BY 4.0, price data attributed to "Bundesnetzagentur | SMARD.de". Attribution is required if you reuse the data.
- ENTSO-E Transparency Platform: used under its terms of use via a personal API token (`.env`, git-ignored). Downloaded data is stored locally in `data/` and is not part of this repository.

## Roadmap

- [x] Ingest, storage, quality checks, tests
- [ ] Run full history (2023→today), review figures, write 3–4 findings here
- [x] Cross-check prices and generation Energy-Charts vs ENTSO-E
- [x] Sensitivity: efficiency, duration (1/2/4 h), cycle limit
- [x] Model-based price forecast as a third strategy (walk-forward, leakage-tested)
- [x] Check when wind/solar/load forecasts are legally published, and test the strategy without them
- [ ] Optional D: reBAP ingest + forecast-error cost for a hypothetical 100 MW PV portfolio
