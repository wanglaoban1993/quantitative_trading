# Market-making simulator: Avellaneda–Stoikov vs. symmetric quoting

A small, tested simulator of one market maker quoting a bid and an ask around a mid price. It compares the inventory-aware quotes of Avellaneda & Stoikov (2008), *High-frequency trading in a limit order book*, with a fixed symmetric spread of the same average width.

The repository has two parts: a stylised simulator (Avellaneda–Stoikov plus informed order flow, markout-based widening and regime switching, calibrated to EODHD bars and Binance data) a Level-1 queue-aware replay backtest on recorded Binance ETHUSDT quotes and trades, and a LightGBM cancel signal tested inside that backtest. Neither is a claim about real-market profitability: on the tested days every passive quoting variant loses money before fees, and the learned signal adds only a small edge (see the backtest and LightGBM sections).

![architecture](docs/architecture.png)

A one-page summary for readers in a hurry is in [docs/one_page_summary.md](docs/one_page_summary.md); the diagram is drawn by `docs/make_architecture.py`.

## Quick start

```bash
make setup    # venv + dependencies
make test
make run      # AS vs symmetric, 2000 paths -> reports/summary.csv, figures
make sweep    # informed-flow study, 10000 paths -> reports/informed_*.csv, figures
make adaptive # markout-based maker vs. oracles -> reports/adaptive_*.csv/json, figures
make regime   # switching informed share -> reports/regime_*.csv/json, figures
make calibrate  # price scale + spread proxies from EODHD bars (needs an EODHD key)
make binance    # A, k, adverse selection from Binance quotes + trades (public data, no key)
make ml-features  # features/labels for the ML cancel signal; then ml-train, ml-backtest (needs lightgbm)
make backtest   # L1 replay backtest, walk-forward, queue bounds + placebo (needs make binance first)
make micro-study  # the informed-flow studies at the Binance-calibrated scale
```

## Model

- Mid price: arithmetic Brownian motion, `dS = σ dW`.
- A quote at distance `d` from mid fills with intensity `λ(d) = A·exp(−k·d)`; per step the fill probability is `1 − exp(−λ·dt)`. Bid and ask can both fill in one step (one unit each).
- AS quotes: reservation price `r = s − q·γ·σ²·(T−t)`, full spread `δ = γσ²(T−t) + (2/γ)·ln(1+γ/k)`. Quote distances are clipped at 0, so the maker never quotes through the mid.
- Baseline: fixed half-spread each side, set to the average spread the AS strategy actually quoted. The comparison is therefore about inventory skew, not spread width.
- **Informed flow** (optional, `pi_informed`, `rho`, `horizon_steps`): a fraction `π` of order flow comes from traders who know the sign of the mid move over the next `horizon_steps` steps (correct with probability `ρ`). They buy when the signal says up and sell when it says down. Uninformed flow has intensity `(1−π)·A·e^{−kd}` per side; informed flow has `2π·A·e^{−kd}` on one side per step, so the average total intensity per side stays `A·e^{−kd}` and `π` changes the *composition* of flow, not (to first order) its volume. The maker's quoting formula never knows `π`.
- Both strategies run on **common random numbers** (same price paths, same fill draws).
- Wealth at `T` = cash + inventory marked to the final mid. Optional `--q-max` inventory limit.

Default parameters follow the paper's example: `s0=100, σ=2, T=1, dt=0.005, γ=0.1, k=1.5, A=140`.

## Result (seed 0, 2000 paths)

| | mean wealth | std wealth | std final inventory | mean fills |
|---|---|---|---|---|
| Avellaneda–Stoikov | 57.2 | 6.4 | 3.0 | 85.6 |
| Symmetric, same spread | 60.9 | 12.9 | 8.1 | 81.7 |

Same qualitative picture as the paper: AS gives up a little mean profit for roughly half the wealth variance and much tighter inventory. Reproduce with `make run`. The differences are from one seed; a confidence interval over several seeds is on the Roadmap.

## Informed flow: how the best γ moves (`make sweep`)

Question: if a growing share of flow is informed, how should the maker's `γ` change? `γ` is the one knob of the AS formula that widens the spread (and strengthens the inventory skew). Each cell below is a full AS run; the best `γ` maximises the certainty equivalent (exponential utility, risk aversion 0.1, same for every cell). Seed 0, 10000 paths, `ρ=1`, horizon 10 steps (0.05 time units; the mid moves about 0.45 over that horizon, against a half-spread of about 0.7).

| informed share π | best γ | CE at best γ | markout per fill | CE gain vs. keeping γ=0.03 |
|---|---|---|---|---|
| 0.0 | 0.03 | 57.0 | 0.00 | 0.0 |
| 0.2 | 0.05 | 52.0 | −0.05 | 0.15 |
| 0.4 | 0.07 | 46.6 | −0.09 | 0.9 |
| 0.6 | 0.10 | 40.2 | −0.14 | 2.0 |
| 0.8 | 0.15 | 32.3 | −0.19 | 3.6 |

What this shows, and what it does not:

- **Direction is robust:** the best `γ` rises monotonically with `π`, i.e. a maker facing more adverse selection should quote wider and skew harder.
- **The size of the effect depends on the informed traders' horizon.** At a 3-step horizon the best `γ` barely moves (0.03 to 0.05 at π=0.8); at 40 steps it goes from 0.03 to 0.20 at π=0.8 (single run each, not in the tables above).
- **Re-tuning `γ` recovers only a small part of the loss.** Going from π=0 to π=0.8 costs about 25 of CE; the best re-tuned `γ` wins back about 3.6. `γ` is a weak lever against adverse selection. Detecting or avoiding informed flow, or widening the spread directly, would be the stronger lever (not implemented).
- **Open point:** at π=0 the best `γ` is about 0.03, not the 0.1 one might expect from the utility's risk aversion. The CE curve is flat there and I have not explained the gap; the AS closed form is an approximation, and the discretisation and quote clipping are possible reasons. Treat the absolute `γ` values with caution; the trend across `π` is the finding.
- Single seed; no confidence intervals yet.

## A maker that estimates π from its own markouts and widens (`make adaptive`)

`adaptive.py`. The maker only sees a fill's markout `horizon` steps after the fill (the simulator enforces this, and a test checks it). From the matured markouts it estimates the informed share, `π̂ = clip(−m̂/c, 0, 1)`, where `c = (2ρ−1)·σ·√(h·dt)·√(2/π)` is the expected loss per informed fill (checked against simulation: at π=1 the measured markout is −0.351 vs. `c` = 0.357). `m̂` is shrunk toward 0 with a prior of 20 fills. It then pushes both quotes away from the mid by `θ·π̂·c` on top of the AS quotes and inventory skew. The maker is told `ρ` and the horizon; it is not told `π`.

Comparison (all start from `γ=0.03`, the best γ for clean flow). Oracles and `θ` are tuned on seed 1; everything is evaluated on seeds 100–104 (10000 paths each), so gains are out-of-sample. **Oracles know π; the adaptive maker does not and uses one `θ` for every π.** `θ=2` was selected (mean CE by θ: 0.5 → 45.1, 1 → 45.6, 2 → 46.0, 4 → 44.9, 6 → 42.4).

CE gain over blind AS (mean over 5 eval seeds; ± is the sd across seeds):

| π | blind CE | oracle γ | oracle widening | adaptive | adaptive / oracle widening | mean π̂ |
|---|---|---|---|---|---|---|
| 0.0 | 57.0 | 0.00 | 0.20 | 0.03 ± 0.04 | n/a | 0.04 |
| 0.2 | 51.8 | 0.16 | 0.58 | 0.33 ± 0.02 | 57% | 0.13 |
| 0.4 | 45.7 | 0.87 | 1.39 | 1.06 ± 0.06 | 76% | 0.25 |
| 0.6 | 38.1 | 2.18 | 3.02 | 2.56 ± 0.17 | 85% | 0.39 |
| 0.8 | 28.3 | 3.99 | 6.51 | 5.51 ± 0.46 | 85% | 0.53 |

What this shows, and what it does not:

- **Widening beats re-tuning γ**, and the adaptive maker beats the oracle-γ benchmark from π=0.2 up even though it does not know π. At high π it captures about 85% of what the best constant widening (which does know π) would give.
- **The gain is small next to the damage.** At π=0.8 informed flow costs about 29 of CE (57.0 clean vs. 28.3 blind). The adaptive maker wins back 5.5, about 19%. Symmetric widening cannot avoid being picked off; it only prices the loss in. Beating that needs information about the *direction* of the next move, which this maker does not have.
- **It does not cost much when there is no informed flow:** +0.03 at π=0 (noise in `m̂` causes a mean widening of 0.03, which is harmless here).
- **`π̂` is biased low by about a third** (about 0.65 of the true value at every π). The first-order link `m = −π·c` ignores that the fill probability saturates and that informed fills concentrate on one side. I report the bias rather than correct it. `θ=2`, not the Glosten–Milgrom value 1, may be compensating; I have not tested that explanation.
- **`π̂` as a number needs `c`, but the quotes do not.** `θ·π̂·c = θ·(−m̂)`, so `c` (and hence a wrong belief about `ρ` or the horizon in the *formula*) cancels while `π̂ < 1`. A test checks this. What the maker does need right is the delay with which markouts become visible, which here is the true horizon by construction.
- That study uses a constant π. With a π that switches between calm and toxic the picture changes; see the next section.

## Informed share that switches between calm and toxic (`make regime`)

`RegimeParams` in `sim.py`: π follows a two-state Markov chain, calm π=0.1 ↔ toxic π=0.8, long-run toxic fraction 25% (mean π 0.275). The variable is the **mean toxic duration** in steps (10, 20, 40, 80; one path has 200 steps). A markout is visible only 10 steps after the fill, so a toxic episode much shorter than that is over before any markout-based estimate can see it. The estimator now has an exponential forgetting factor (half-life in steps; no forgetting reproduces the previous cumulative estimate exactly, a test checks it).

Strategies, all starting from γ=0.03. Parameters are tuned **per scenario** on seed 1 and evaluated on seeds 100–104 (10000 paths each):

- *static widening*: constant widening tuned for the mixture. It knows the average π, not when the toxic episodes happen.
- *adaptive, no forgetting* and *adaptive, forgetting*: the markout-based maker; (θ, half-life) tuned.
- *oracle, true π delayed*: **benchmark.** Knows the true π exactly but as it was 10 steps ago, the delay a markout estimate suffers.
- *oracle, true π now*: **benchmark.** Knows the true current π. No real maker can do this.

CE gain over blind AS (mean over 5 eval seeds; sd across seeds in the CSV):

| mean toxic duration | static widening | adaptive, no forgetting | adaptive, forgetting | oracle, delayed | oracle, now |
|---|---|---|---|---|---|
| 10 | 1.14 | 0.76 | 0.77 | 0.75 | 1.74 |
| 20 | 1.37 | 1.00 | 1.03 | 1.39 | 2.04 |
| 40 | 1.71 | 1.30 | 1.42 | 1.99 | 2.40 |
| 80 | 2.53 | 2.35 | 2.20 | 3.17 | 3.40 |

How well the estimate tracks the regime (adaptive with forgetting; true π is 0.8 when toxic, 0.1 when calm):

| mean toxic duration | π̂ when toxic | π̂ when calm | correlation with true π |
|---|---|---|---|
| 10 | 0.12 | 0.11 | 0.04 |
| 20 | 0.14 | 0.11 | 0.12 |
| 40 | 0.15 | 0.08 | 0.28 |
| 80 | 0.18 | 0.07 | 0.43 |

What this shows, and what it does not:

- **A markout estimate is a poor regime detector.** When toxic it reads about 0.15 against a true 0.8, and barely separates toxic from calm (correlation 0.04 to 0.43). Compare the constant-π case, where it reached about 0.65 of the true value: here the evidence from calm periods dilutes it, and each fill's markout is very noisy (std about 0.45 against an informed edge of 0.36).
- **Delay and noise both cost, and the delay dominates for short episodes.** At a 10-step toxic duration the delayed oracle gains 0.75, *less* than the static widening (1.14): stale information is worse than knowing nothing about timing. At 40 and 80 steps the delay costs 0.4 and 0.2 (delayed oracle vs. oracle now), but the adaptive makers sit a further 0.6 to 1.0 below the delayed oracle. That gap is noise in the estimate, not delay.
- **Forgetting does not clearly help.** Gains over the cumulative estimate: about 0 at durations 10 and 20, +0.12 at 40, −0.15 at 80, each within a seed-to-seed spread of roughly 0.1 to 0.25. The half-life grid is coarse (5, 10, 20, 40, 80, ∞).
- **A constant widening tuned to the average toxicity beats both adaptive makers at every duration here.** The margin over the better of the two adaptive makers shrinks from 0.37 (duration 10) to 0.18 (duration 80), where it is about the size of the seed spread. The regime timing *is* valuable (oracle now: +1.7 to +3.4), but a markout-based maker cannot get at it.
- **This comparison favours the static maker**: it is tuned in-sample to exactly this mixture. If the average toxicity itself drifted from day to day, a fixed widening would be mis-tuned and the adaptive maker might come out ahead. I have **not** tested that.
- The oracles' best θ is 1 in every scenario (the Glosten–Milgrom value), while the adaptive makers need θ of 2 to 3. This fits the earlier guess that θ>1 compensates for π̂ being biased low, but it is evidence, not proof.
- One scenario family: π 0.1 ↔ 0.8, 25% toxic, ρ=1, horizon 10. A faster signal (order-flow imbalance, trade size, a news flag) would be the natural way to reach the value the oracle shows; none is modelled.

## Calibration against real ETF bars (`make calibrate`)

`eodhd.py` and `calibrate.py`. Data: EODHD 5-minute and daily bars for three XETRA ETFs over 252 trading days (2025-12-07 to 2026-12-07): EUNL (iShares Core MSCI World), XDWD (Xtrackers MSCI World, same index, other issuer) and EUN5 (iShares EUR corporate bond). The key is read from `$EODHD_API_KEY` or the nearest `config.yaml`; it is never printed, never written to the cache (`data/raw/`, git-ignored), and error messages are built without the request URL (tests check all three).

**What bars can and cannot give.** They are OHLCV only: no quotes, trades or order book. They support price volatility and random-walk checks. They cannot identify fills, queue position, adverse selection, the informed share, or the fill intensity `A` and decay `k`.

| | EUNL | XDWD | EUN5 (bond) |
|---|---|---|---|
| intraday vol, % per day (within-day only) | 0.61 | 0.62 | 0.26 |
| bars per day (full day = 103) | 102.1 | 82.4 | 50.6 |
| lag-1 autocorrelation of 5-min returns | +0.009 | −0.000 | **−0.297** |
| variance ratio VR(12) (1 = random walk) | 0.97 | 0.95 | **0.41** |
| Roll spread, bps | undefined | 0.45 | 3.97 |
| Corwin–Schultz, daily bars, bps | 16.1 | 14.8 | 6.2 |
| Corwin–Schultz, 5-min bars, bps | 1.3 | 0.27 | 0.085 |

What this shows, and what it does not:

- **σ.** The simulator's default `σ=2` at price 100 is 2% per day. The equity ETFs show about 0.6%, the bond ETF about 0.26%: the default is roughly 3 to 8 times too high.
- **Random walk.** For the equity ETFs the Brownian-motion assumption holds well at 5 minutes (autocorrelation about 0, VR near 1). For the bond ETF it is badly wrong: strong mean reversion at 5 minutes. Consistent with bid-ask bounce and thin trading (half of its 5-minute intervals have no trade), but I did not separate those causes, and returns across empty intervals mix different time spans.
- **Spread is not identified from bars.** The proxies disagree by more than a factor of 10 for the same ETF (EUNL: 16 bps vs. 1.3 bps; Roll undefined because the autocovariance is positive). I do not trust any of them as a measurement, so **the spread used for calibrated parameters is an explicit input** (`--spread-bps`, default 5, an assumption flagged as such in the output JSON). Replace it with a quoted spread you have actually observed.
- **Intraday volatility is not U-shaped for the equity ETFs.** It spikes at 13:30 to 14:30 UTC (US data releases and the US open; both ETFs track a US-heavy index). Buckets are in UTC, so winter and summer time are mixed and the spikes are blurred. The simulator assumes constant σ.
- **Data quality.** EODHD returns all-NaN rows for intervals without trades (186 for EUNL, 5147 for XDWD, 13175 for EUN5 out of about 26000). A first version that did not drop them silently lost returns and misreported σ and the autocorrelation (for EUN5: lag-1 −0.16 instead of −0.30). Fixed, with tests.

Calibrated parameters (`reports/calibration_<SYMBOL>.json`, price level 100; EUNL: `σ=0.607`, assumed spread 5 bps → `γ=0.036`, `k=46.2`). **Only σ comes from the data.** `γ` is scaled to keep the same inventory-skew-to-spread ratio as the paper setting, `k` is solved so the average AS spread equals the assumed spread, and `A` is left at 140 because it cannot be estimated from bars. Use with `python -m mmsim.cli run --params-json reports/calibration_EUNL.json`. At this scale AS still beats the symmetric quoter on inventory and variance (final inventory std 3.0 vs. 8.0, wealth std 0.92 vs. 3.46), but that is a weak check: `γ` and `k` were rescaled to keep the structure. PnL levels are meaningless while `A` is uncalibrated.

**The most important consequence: the informed-flow results do not transfer quantitatively.** The informed trader's expected edge per trade, `c`, relative to the maker's half-spread:

| | `c` / half-spread, horizon 10 steps (25 min) | horizon 1 step (2.5 min) |
|---|---|---|
| paper-scale defaults | 0.48 | n/a |
| EUNL, assumed 5 bps spread | 4.3 | 1.4 |
| EUN5, assumed 5 bps spread | 1.9 | 0.6 |

At the data's volatility and an assumed 5 bps spread, a trader who knows the next 25 minutes takes several half-spreads per trade; even a 2.5-minute horizon (one simulator step) is already comparable to the spread. So the informed-flow, adaptive-widening and regime findings above hold as *structural, qualitative* results (best γ rises with π, widening beats re-tuning γ, markout estimates are slow and noisy). Their *sizes* were measured in a world where the edge is half the half-spread, and should not be quoted for real ETFs. Making them realistic needs a time step of seconds and trade-level data to calibrate the informed horizon and share.

## Binance quotes and trades: fill intensity and adverse selection (`make binance`, `make micro-study`)

`binance.py`, `microcal.py`, `microstudy.py`. Public data from data.binance.vision, USD-M futures, **ETHUSDT, 2024-03-26 to 2024-03-30** (five days, 2.7M taker orders, about 46M quote updates). No key. Each file is checked against the SHA-256 Binance publishes; symbol, day and file kind are validated before building a URL; bookTicker is processed in a streaming pass.

**Availability limit:** bookTicker history ends 2024-03-30 (aggTrades continues to 2025-02-18). This is early-2024 ETH, not today's market, and one asset over five days.

**Method.** One row per *taker order* (aggTrades rows in the same millisecond and side are merged: a sweep through several price levels is one event), joined to the best bid/ask strictly before it. `λ(d)` is the number of events per second per side that reached at least `d` from the mid. This is a **touch intensity**: it ignores queue position (bookTicker has only the top of the book), so real fill rates are lower by an unknown factor. 0.4% of events traded inside the recorded spread (quote timestamp lagging the trade); they are excluded.

| | |
|---|---|
| tick / typical spread | 0.01 USDT, 1 tick for 97% of events |
| volatility σ | 0.322 USDT/√s pooled (0.20 to 0.42 by day) |
| 1-second returns | lag-1 autocorrelation +0.06 to +0.11, VR(30) = 1.15 to 1.21: mild momentum, not a random walk |
| fill intensity, per side | `A` = 0.895/s (95% CI 0.77 to 1.08), `k` = 8.96/USDT (95% CI 8.37 to 9.59) |
| day-to-day | `k` stable (8.2 to 9.4); `A` varies 3.7× with activity (0.38 to 1.39) |

- **`λ(d)` is not a single exponential.** Near the touch the rate falls off a cliff (3.1 events/s per side at the touch, 0.9/s one tick further out), so the fit starts 2.5 ticks out and `A` is an extrapolation to `d = 0`. Beyond that the log-rate is convex (heavier tail than exponential): `k` is 11.3 if the fit stops at 0.2 USDT and 7.6 if it runs to 0.6. The bootstrap interval (resampling hours) captures sampling error only; **the model-form uncertainty in `k` is larger**.

**Adverse selection.** A maker quoting both sides at distance `d_q` is filled by every event that reaches `d_q`. It earns `d_q`, then its inventory is marked to the mid `h` seconds later. Net per fill = `d_q − E[mid move in the taker's direction | event reached d_q]`. No queue, no fees, no rebates:

| quote distance `d_q` (USDT) | fills/s/side | net per fill, 1 s | net per fill, 10 s | net per fill, 60 s |
|---|---|---|---|---|
| 0.005 (touch) | 3.1 | −0.112 | −0.127 | −0.129 |
| 0.025 | 0.81 | −0.296 | −0.334 | −0.320 |
| 0.105 | 0.31 | −0.270 | −0.295 | −0.277 |
| 0.255 | 0.088 | −0.220 | −0.224 | −0.205 |
| 0.605 | 0.019 | −0.173 | −0.111 | −0.064 |

- **Net PnL is negative at every distance** in this sample and at every horizon (1, 10, 60 s). Per-day checks (at `d_q` = 0.105 and 0.405) are negative on all five days, and including or excluding the mis-timed events changes nothing noticeable (checked by distance bucket). A quote only gets filled when price runs through it, and then the mid ends well beyond the fill price.
- **The move is mostly immediate**: for events reaching 4.5 to 14.5 ticks, of the 10-second move 63% is there after 0.2 s and 87% after 1 s. It looks like one-off price impact, not information leaking slowly.
- **What this does not say:** that market making on ETH futures loses money. Real makers earn from queue priority, rebates, and cancelling when they see a sweep coming. None of that is in the data used here or in the model.
- **Toxicity is persistent but slow.** Per hour, fills reaching the AS quote distance move the mid about 1.4 times what a trader with exact foresight over 2 s would earn (hourly mean 1.44, sd 0.49, lag-1 autocorrelation 0.65, 83% of hours above 1). It varies over hours, not over seconds. The fast-switching scenarios in the regime study above are much faster than anything seen here; the estimator's weakness there may matter less for this kind of slow drift. **Not tested.**

**Calibrated simulator** (`reports/calibration_ETHUSDT_micro.json`): `s0=3558`, `σ=0.322`, `A=0.895`, `k=8.96` measured; time in seconds, `T=300 s`, `dt=0.2 s`. **Choices, not estimates:** `γ=0.0022` (skew per unit inventory relative to the spread matches the paper setting), `T`, `dt`, and the informed parameters. The data identify only the size of the post-trade move at the quote distance (0.415 USDT over 2 s at `d=0.129`); `π=1, ρ=1` with a 2.6 s foresight horizon reproduces it. `π` and the horizon are not separately identified: for any foresight horizon below 2.6 s even `π=1` cannot reach a move this large (at 2 s it would need `π≈1.14`); at 2.6 s only `π=1` does; a longer horizon would allow `π<1`, but the move is mostly complete within 1 s, which argues against that.

**Sign check** (same AS quotes, calibrated scale, seed 100, 3000 paths): in the model's own world (exogenous fills, `π=0`) it earns **+19.6 per 300 s, +0.112 per fill**. With the measured toxicity it loses **−44.3 per 300 s, −0.278 per fill**, against **−0.265 (1 s) and −0.284 (10 s)** measured directly in the data at the same quote distance. *The exogenous-fill Avellaneda–Stoikov model gets the sign of the profit wrong here.*

**The earlier adaptive-widening study at this scale** (tuned on seed 1, evaluated on seeds 100 to 102, 3000 paths; CE gain over blind AS):

| π | blind CE | oracle γ | oracle widening | adaptive | adaptive gain |
|---|---|---|---|---|---|
| 0.00 | 15.3 | 16.1 | 15.3 | 11.0 | −4.4 |
| 0.25 | −0.2 | 6.0 | 4.3 | 2.5 | +2.6 |
| 0.50 | −17.0 | 0.7 | 0.0 | −1.5 | +15.5 |
| 0.75 | −36.0 | −1.7 | 0.0 | −3.0 | +33.0 |
| 1.00 | −59.5 | −4.8 | 0.0 | −4.1 | +55.5 |

- **At the measured toxicity (`π≈1`) no quoting policy of this family makes money.** The best widening is the largest in the grid, which means "never trade" (CE 0). The adaptive maker still loses 4.1, but avoids 93% of the blind maker's loss (59.5).
- **Several comparisons here are limited by the grid and I do not draw conclusions from them.** For `π ≥ 0.75` the best `γ` and the best widening sit at the edge of their grids, and the width grid is coarse. In particular I cannot say whether re-tuning `γ` or widening is better at this scale; at paper scale widening won, here the order is mixed.
- **Noise in `π̂` is much more expensive here**: at `π=0` the adaptive maker loses 4.4 (about 28% of the blind CE). With `k = 9/USDT`, a small spurious widening cuts fills a lot (a 0.074 widening halves them), while at paper scale (`k = 1.5`) it cost almost nothing. How much adaptation costs depends on `k` times the typical widening, so it is scale-dependent.
- Informed flow here is independent of the quote distance. In the data, toxicity rises with distance for near-touch events, so this overstates toxicity for touch quotes and understates it for deep ones.
- The measured move is front-loaded (63% in 0.2 s); the model's informed trader with a fixed foresight horizon gains in proportion to the horizon. The levels match at one horizon, the *shape* of the markout curve does not.

## Replay backtest on Binance L1 data (`make backtest`)

This is a real backtest in the narrow sense: a strategy that only sees data up to time *t* quotes against recorded ETHUSDT best bid/ask and trades, and the PnL comes from replaying the recorded events (not from a fill model with a made-up intensity). Engine: `src/mmsim/backtest.py` (numba), command: `mmsim backtest`.

**What it does.** One resting 1 ETH bid and ask at the touch, inventory limit 5 ETH, latency on post/cancel/replace, 2024-03-26..28 for tuning, 2024-03-29..30 for out-of-sample evaluation. Two strategies: *always quote*, and *cancel on signal* (pull the quote when book imbalance exceeds `imb_thr` against us or the decayed signed taker flow exceeds `flow_thr`). Thresholds are tuned on the training days only (grid 5×5, queue model 1, 50 ms). Fills use three bounds on queue position: 0 = filled as soon as the price is touched (optimistic), 1 = pro-rata queue depletion inferred from size changes, 2 = pessimistic (only trades at our price that exceed the queue ahead). The truth lies between 0 and 2; with L1 data only it cannot be pinned down.

**What it does not model.** Depth beyond the touch, our own market impact, order-ID-level queue position (L1 has no cancel/trade attribution), exchange fees and rebates (applied after the fact as `net = gross − fee·notional`; the "break-even fee" column is the maker fee at which net PnL is zero, negative = a rebate is needed), funding/borrow, and anything about 5 days not generalising to other regimes.

### Results (test days, 50 ms latency, gross PnL in USDT, no fees)

| strategy | queue model | gross PnL | fills | notional | break-even fee |
|---|---|---:|---:|---:|---:|
| always quote | 0 optimistic | −29,780 | 532,943 | 729 M | −0.41 bps |
| always quote | 1 prorata | −32,880 | 165,688 | 383 M | −0.86 bps |
| always quote | 2 pessimistic | −31,888 | 130,837 | 342 M | −0.93 bps |
| cancel on signal | 0 optimistic | −930 | 172,744 | 199 M | −0.05 bps |
| cancel on signal | 1 prorata | −3,433 | 14,524 | 43 M | −0.80 bps |
| cancel on signal | 2 pessimistic | −3,566 | 11,479 | 36 M | −0.99 bps |

Full grid (queue model × latency 25/50/100/200 ms × train/test) is in `reports/backtest_results.csv`, tuning grid in `reports/backtest_tuning.csv`, placebo in `reports/backtest_placebo.csv`, equity curves in `reports/figures/backtest_equity.png`.

### What to conclude (and what not to)

1. **Neither strategy makes money gross of fees on these two days under any queue model or latency tested.** Both have a worst-day loss; the 1 s markout per fill is negative everywhere (−0.02 to −0.33 bps). Passive touch quoting on ETHUSDT in this sample is adverse-selected, which agrees with the micro-study and with the AS-vs-real-data result above.
2. **The signal strategy mostly trades less, it does not trade better.** Under the realistic queue models (1 and 2) its break-even fee per unit notional is −0.80/−0.99 bps versus −0.86/−0.93 for always quote: no improvement in edge per dollar, only ~10× less volume and therefore ~10× smaller absolute loss. Only under the optimistic touch model does the signal look useful (−0.41 → −0.05 bps), and that is the model whose fill credit is least trustworthy. Every cell of the tuning grid has a break-even between −0.94 and −1.04 bps at queue model 1, and the tuner picked the grid edge (`imb_thr` 0.3, `flow_thr` 1), i.e. "cancel as much as possible". That is a volume knob, not a discovered signal.
3. **Only a fee rebate of about 0.8–1 bp (queue models 1–2) turns this into a positive-PnL strategy**, and that depends on an exchange tier that this project does not verify; check your own fee schedule. The gap between queue models is a factor of ~2 in break-even, so a real queue-position estimate (L2/L3 data, or own-order experiments) matters more than any further signal tuning.
4. **Placebo.** Re-anchoring shifted trades to the local mid (so fills carry no information about the next move) gives −0.4k…−3.3k for always-quote and +1.7k…+4.3k for cancel-on-signal, versus −30k…−33k and −1k…−3.6k on the real data. So the real losses are ~10× larger than the engine's own latency/stale-quote artefact for always-quote; for the signal strategy the real result is ~5k below its placebo, i.e. the adverse selection it still suffers is of that size. The placebo is a sanity bound, not a clean counterfactual.
5. **Sample caveats.** Five consecutive days in one week, one symbol, one regime. Test is two days; the day-level results differ by up to a factor 2 (see `worst_day`). Nothing here is evidence of a tradeable strategy, and no claim about live profitability should be drawn from it.

A learned cancel signal is tested in the next section; it does not change these conclusions.

## LightGBM cancel signal (`make ml-features`, `make ml-train`, `make ml-backtest`)

**Status: trained and evaluated once on the five days (train 03-26..28, test 03-29..30). Results below; they are a first pass on two test days, not a settled finding.**

Why: the threshold rule in the replay backtest only reduced volume; it did not improve the edge per notional. A learned short-horizon signal is the natural next test, and it has a clear failure mode to check (a score that predicts well but does not survive 50 ms latency).

**Data and labels** (`features.py`). A 100 ms grid over the day. The features of bin *g* use only events before the bin starts (a test checks that changing later events leaves earlier rows untouched): spread in ticks, best-level imbalance, log size, microprice minus mid, past mid change over 0.1/1/10/60 s, realised volatility over 10/60 s, signed taker flow and volume over 1/10 s, trade and quote-update counts, change of imbalance over 1 s. The label is the sign of the mid change over the next second: down, unchanged or up. About half to three quarters of 1-second windows are unchanged on this data (47% on 03-26, 74% on 03-30), so that is its own class. Single-feature direction AUCs *among windows where the mid moved* are 0.77 to 0.87 for imbalance and 0.60 to 0.64 for signed flow; this conditions on a future outcome, so it is not a tradability number.

**Model and protocol** (`mlsignal.py`). 3-class LightGBM (fixed, conservative hyperparameters, 200 trees, every 5th bin), score `s = P(up) − P(down)`. Train days get out-of-fold scores (the model that scores a day never saw it); test days are scored by a model trained on earlier days only. The cancel threshold on `|s|` is chosen on the train days by break-even fee per notional, subject to keeping at least 10% of always-quote's fills (gross PnL is the wrong objective because never trading wins). Evaluation on the two test days: always quote, ML cancel, ML placebo (score shifted by one hour), and the earlier imbalance/flow rule, over three queue models and four latencies.

### Results

**The model is not better than one raw feature.** Direction AUC among windows where the mid moved (this conditions on a future outcome, so it is not a tradability number):

| day | role | LightGBM | imbalance alone | microprice alone | signed flow 1 s |
|---|---|---:|---:|---:|---:|
| 03-26 | train (out-of-fold) | 0.7805 | 0.7751 | 0.7732 | 0.6048 |
| 03-27 | train (out-of-fold) | 0.7738 | 0.7662 | 0.7625 | 0.6071 |
| 03-28 | train (out-of-fold) | 0.7994 | 0.7959 | 0.7951 | 0.6091 |
| 03-29 | test | 0.8318 | 0.8281 | 0.8268 | 0.6228 |
| 03-30 | test | 0.8680 | 0.8663 | 0.8655 | 0.6362 |

The gain over best-imbalance is 0.002 to 0.008 AUC. Among the 10% strongest scores on the test days the mid moved the way the score said in 62% and 55% of windows, the other way in 6% and 4%, and not at all in 32% and 41%.

**Replay backtest, test days, latency 50 ms** (threshold `|s| > 0.317`, chosen on the train days' out-of-fold scores). Break-even fee = gross PnL per unit notional in bps; higher is better:

| strategy | queue 0 optimistic | queue 1 pro-rata | queue 2 pessimistic | fills (queue 1) |
|---|---:|---:|---:|---:|
| always quote | −0.409 | −0.858 | −0.933 | 165,688 |
| ML cancel | −0.294 | −0.838 | −0.939 | 103,986 |
| ML placebo (score shifted 1 h) | −0.409 | −0.897 | −0.963 | 134,285 |
| imbalance/flow rule | −0.047 | −0.796 | −0.989 | 14,524 |

Gross PnL falls from −32.9k to −21.8k USDT (queue 1), but that is mostly 37% fewer fills. Per unit notional the ML cancel is within 0.02 bps of always-quote in queue models 1 and 2, and 0.06 (queue 1) and 0.02 (queue 2) bps better than its placebo. On the train days the edge is flat across the whole threshold grid (−0.959 to −0.976 bps), so the chosen threshold rests on differences of about 0.01 bps and should not be read as tuned.

**But the score does rank the fills that actually happen.** Always-quote fills on the test days, split into five equal groups by how endangered the score says the filled side is (mean 1 s markout in bps of price, queue 1 / queue 2; the pattern is the same on both days, `reports/ml_fills_by_danger.csv`):

| group (safest to most endangered) | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| markout, queue 1 | −0.43 | −0.63 | −0.76 | −0.82 | −0.94 |
| markout, queue 2 | −0.56 | −0.77 | −0.84 | −0.87 | −0.95 |

What this says, and what it does not:

1. **The signal separates toxic fills from less toxic ones, but no group is profitable.** Even the safest fifth of fills loses 0.4 to 0.6 bps in the next second. A fill happens when the price trades through the quote, so almost every fill is followed by a move against the maker; a ranking does not change that sign.
2. **Cancelling by the score should help more than the backtest shows; the queue-priority experiment below explains most of that.**
3. **The model adds almost nothing over imbalance.** A depth-5 book (not available here) or a different target (the size of the move, not its sign) might change that; this data cannot say.
4. **Two test days, one asset, one week, no confidence intervals.** The fill-ranking pattern is consistent on both days; the 0.02 to 0.06 bps differences in the backtest table are well inside what two days can resolve.

### Is the signal's value lost to queue priority? (`make ml-priority`)

A cancelled quote is re-posted at the back of the queue. To measure what that costs, the engine has a **counterfactual** (`keep_priority=True`): instead of cancelling, the signal only *pauses* the side. A paused order refuses fills but keeps its place in the queue, which keeps advancing. No exchange offers this, so it is an upper bound on what any cancel rule could keep, not a strategy. Same threshold, same scores, test days, latency 50 ms, break-even fee in bps (higher is better), `reports/ml_priority_experiment.csv`:

| | queue 1 pro-rata | queue 2 pessimistic |
|---|---:|---:|
| always quote | −0.858 | −0.933 |
| ML cancel | −0.838 | −0.939 |
| ML pause (keeps queue place) | −0.786 | −0.876 |
| placebo cancel (score shifted 1 h) | −0.897 | −0.963 |
| placebo pause | −0.852 | −0.928 |
| imbalance/flow rule, cancel | −0.796 | −0.989 |
| imbalance/flow rule, pause | −0.517 | −0.682 |

- **Losing queue priority costs about 0.04 to 0.06 bps** for the ML rule (pause minus cancel: +0.052 and +0.063) and about 0.03 to 0.05 for the placebo. Cancelling on an uninformative score (it removes about 19% of the fills) is itself worse than never cancelling (placebo cancel vs. always quote: −0.039 and −0.030), and pausing at random is neutral (+0.006 and +0.005).
- **The signal's own value is about 0.06 to 0.07 bps** and does not depend on how it is acted on: ML minus placebo is +0.059 (cancel) and +0.066 (pause) in queue 1, +0.024 and +0.052 in queue 2. With cancelling, the priority cost eats most of it, which is why the ML cancel is only 0.02 bps above always-quote. The fill ranking above predicted about +0.11 bps from dropping the two most endangered fifths; free priority gives +0.07, cancelling gives +0.02. So the "unexplained gap" is mostly priority, not latency (at latency 0 the pause gain is no larger: +0.054 vs. always quote in queue 1) and not noise.
- **It does not change the sign.** Even with free priority every row is negative: about 0.8 to 0.9 bps of rebate is still needed. Queue model 0 ignores the queue, and there pause and cancel nearly coincide (−0.312 vs. −0.294), as they should.
- **The old imbalance/flow rule is hit much harder** because it cancels almost always: free priority would move it from −0.80/−0.99 to −0.52/−0.68 bps (and from 14,524 to 40,612 fills in queue 1). This is not a fair comparison with the ML rule, since the two cancel very different shares of the time; I did not equalise the cancel rates.
- **Not tested:** the staleness of the 100 ms score bin (up to 100 ms before use, on top of the latency), and queue-position uncertainty itself (the three models bracket it).

**Run it** (about 1 minute for features, a few minutes for training on a 20-core CPU, no GPU):

```bash
pip install -e ".[ml,notebook]"        # lightgbm (+ jupyter for the notebook)
python -m mmsim.cli ml-features        # features and labels, writes data/ml/features-*.npz
python -m mmsim.cli ml-train           # walk-forward LightGBM, writes scores and reports/ml_train_*.csv
python -m mmsim.cli ml-backtest        # replay with the signal, writes reports/ml_backtest_*.csv
python -m mmsim.cli ml-priority        # counterfactual: pause instead of cancel (reads the saved scores)
```

or open `notebooks/ml_signal.ipynb`, which runs the same steps cell by cell.

**Environment.** All projects in `quantitative_trading/` share one conda environment (`conda env create -f ../environment.yml`, then `conda activate quant`; see the README one level up), and the notebook uses its `quant` kernel. A different PyPI package is also called `mmsim` (a maze simulator); do not install this project into an environment that already has it.

## Layout

```
src/mmsim/
  model.py     closed-form AS reservation price, spread, quote distances
  sim.py       vectorised simulation over paths, common random numbers
  metrics.py   summary table
  sweep.py     (π, γ) grid, certainty equivalent, best γ per π, exposure curves
  adaptive.py  markout-based π estimate and widening; static widening wrapper
  study.py     tune on one seed, evaluate on others: blind / oracle γ / oracle widening / adaptive
  regime_study.py  switching π: static / adaptive (± forgetting) / delayed and instant oracles
  eodhd.py     EODHD client with response cache; key handling that never leaks it
  calibrate.py bars -> σ, random-walk checks, Roll / Corwin-Schultz proxies, calibrated SimParams
  binance.py   data.binance.vision download (checksum-verified), streaming bookTicker/aggTrades processing
  microcal.py  touch intensity fit + bootstrap, markouts, net PnL by quote distance, hourly toxicity
  microstudy.py  calibrated SimParams from JSON; sign check; adaptive study with relative grids
  backtest.py  L1 replay engine (numba): queue models 0/1/2, latency, inventory limit, signal cancel,
               post-hoc fees, fill markouts, placebo; build_events merges quotes and trades
  features.py  100 ms grid features and labels from events, direction AUC
  mlsignal.py  3-class LightGBM, walk-forward scores, threshold choice, evaluation
  mlpipeline.py ml-features / ml-train / ml-backtest and the notebook use this
  cli.py       run | sweep | adaptive | regime | calibrate | binance | micro-study | backtest | ml-features | ml-train | ml-backtest -> reports/
notebooks/     ml_signal.ipynb (features -> training -> backtest, cell by cell)
docs/          architecture.png (+ make_architecture.py), one_page_summary.md
tests/         formulas against hand-computed values, accounting parity, inventory limit,
               no-fill case, AS vs. symmetric inventory control; informed flow: markout
               sign, ρ=0.5 gives no adverse selection, volume invariance, CE formula;
               adaptive: markouts revealed only after the horizon, θ=0 equals plain AS,
               estimate rises with π, widening invariant to assumed ρ;
               regime: stationary fraction and duration, old streams unchanged, degenerate
               regime equals constant π, decay=1 equals cumulative, oracle lag behaves,
               the markout-based maker cannot peek at the true π;
               calibrate: estimators recover known σ / autocorrelation / bounce on synthetic bars,
               missing-bar handling, k solver round trip, key never in errors or cache;
               microcal: fit recovers known A and k, bootstrap covers the truth, markouts have no
               look-ahead, informed strength recovered, hourly toxicity filters by distance, URL validation;
               microstudy: parameter loading, sign flip of the profit under measured toxicity;
               backtest: event ordering, queue and latency behaviour, inventory limit, signal cancel,
               fee accounting, markouts without look-ahead, placebo, score-driven cancel, the pause counterfactual
               (the `backtest` CLI wiring itself, i.e. data loading and report writing, is untested);
               features: values on a steady book, warm-up, no look-ahead in features, labels, AUC;
               mlsignal: walk-forward never trains on the future or on the scored day, NaN handling, an oracle
               score must beat always-quote and a shifted oracle must not, fill-level danger ranking
```

## What this model leaves out (on purpose, for now)

- The simulator has no order book, queue position, or tick size (the replay backtest has top-of-book queue bounds, see its section).
- Informed flow is simple: a fixed share with a fixed-horizon signal, stationary through the day, no toxic-flow bursts around news. Regime switching is a two-state chain with one parameter set; slow drift of the average toxicity is untested.
- The widening is symmetric: the maker learns *how much* flow is informed, never *which side* the next informed trade is on.
- The simulator has no fees, rebates, or latency (the backtest has latency and post-hoc fees).
- With EODHD bars `A` is assumed and `k`, `γ` are matched to an assumed spread. With Binance data `A`, `k`, σ are measured (ETH, five days of early 2024), `γ` is still a choice.
- The backtest knows queue position only as bounds (L1 has no order IDs), has no depth beyond the touch, no market impact and no real fee schedule. Rebates are what a real maker earns from, and the backtest shows the passive touch quote loses about 0.8–1 bp per unit notional without one.
- Volatility is constant within a day; real equity ETFs show US-news spikes (see calibration).
- Informed flow does not depend on the quote distance and has a fixed foresight horizon; the measured markout curve is front-loaded and distance-dependent.

## Roadmap

1. Several seeds and confidence intervals on both studies; a sweep over the informed horizon.
2. ~~Informed flow~~, ~~markout-based widening~~ and ~~regime switching~~ done (see above). Open on this thread: a slowly drifting average toxicity (where the adaptive maker might beat a fixed widening). A faster signal (order-flow imbalance, then a LightGBM score) was tried in the replay backtest; see below.
3. Queue position: partly done as bounds in the L1 backtest. A tighter estimate needs depth, not just top of book (Binance `bookDepth` is percent-depth snapshots; full L2 is not in the public files used here). An L2 replay would narrow the gap between the optimistic and pessimistic queue models (about a factor 2 in break-even fee).
4. ~~Calibrate `A`, `k` and the informed move from trade and quote data~~ done for ETHUSDT (early 2024). Open: more symbols and periods; toxicity that depends on quote distance; a maker that cancels on a sweep or on order-flow imbalance (done in the backtest as a threshold rule and as a LightGBM score: both cut volume more than loss per notional, and a counterfactual shows that re-posting at the back of the queue costs about 0.05 bps).
5. ETF quoting around an NAV/index signal, closer to the EIX use case.
6. Rewrite the matching or quoting core in Rust or C++ and compare against the Python version.
7. Backtest follow-ups: more days and symbols, a walk-forward over a rolling window rather than one 3/2 split, a test for the `backtest` CLI, and an L2 queue model.
8. LightGBM follow-ups: a target that is the size of the move rather than its sign; more days and a rolling window with confidence intervals; depth features (needs L2 data); a cancel scheme that does not give up queue priority (needs depth, since the only such option here is a counterfactual); equalising the cancel rate when comparing the ML rule with the threshold rule.
