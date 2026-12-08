# Market making on ETHUSDT: simulator, calibration and replay backtest

**Question.** If some of the flow a market maker faces is informed, how should it quote, and does a passive quote on real data make money? I built the answer in two layers and kept the negative result.

![architecture](architecture.png)

## What I built

1. **Simulator.** Avellaneda–Stoikov quotes with informed order flow (share π, foresight horizon), a maker that estimates π from its own delayed markouts and widens its spread, and a two-state calm/toxic regime. Studies tune on one seed and evaluate on held-out seeds, with oracle benchmarks (known π, known timing).
2. **Calibration.** EODHD bars gave σ and showed which quantities bars cannot identify (spread, fills). Binance ETHUSDT quotes and trades (5 days, 2.7 M taker orders) gave the fill intensity λ(d) = A·e^(−kd): A = 0.90/s, k = 9.0/USDT, σ = 0.32 USDT/√s, with bootstrap intervals.
3. **Replay backtest.** A numba engine replays recorded best bid/ask and trades against one 1 ETH quote per side. It models latency, an inventory limit, cancel-on-signal, and three queue bounds (optimistic, pro-rata, pessimistic). Tuned on 3 days, tested on 2.

## What I found

| Result | Number |
|---|---|
| Exogenous-fill AS model, per 300 s | **+19.6** in its own world, **−44.3** with measured toxicity (data: −0.27 per fill, same distance) |
| Widening vs. re-tuning γ (simulator, π = 0.8) | adaptive widening wins back ~19% of the loss from informed flow, more than the best re-tuned γ |
| Markout estimate of π | biased low (~0.65×) and a poor regime detector (correlation 0.04–0.43 with true π) |
| Backtest, test days, no fees | **negative in every queue model and latency**; always-quote −30k to −33k USDT, break-even fee −0.4 to −0.9 bps |
| Cancel-on-signal | ~10× less volume and loss, but the same loss per notional (−0.8 to −1.0 bps) under realistic queues |
| Placebo (fills decoupled from price moves) | −0.4k to −3.3k vs. −30k real: the loss is the data's adverse selection, not an engine artefact |

Passive touch quoting here needs roughly a 0.8–1 bp rebate to break even. I have not verified any real fee schedule.

## What I checked

Markouts have no look-ahead (tested); 99 unit tests; results reproduce exactly from `make test && make backtest`; downloads are SHA-256-verified; API keys never reach logs or caches. Bugs I found and fixed along the way: silently dropped NaN bars biased σ and autocorrelation, a toxicity statistic that ignored its distance filter (0.38 vs. the correct 1.44), and an invalid first placebo.

## Limits

One symbol, five days of early 2024, two test days. L1 data only: queue position is a bound (factor ~2 between models), no depth, no market impact. The spread was an assumption for the ETF bars. The `backtest` command itself has no test. Nothing here shows a profitable strategy.

## Next

L2 depth for a tighter queue model; more days and symbols with rolling walk-forward; a directional signal (not just cancel) so the maker avoids the side about to be hit.

*Code, tests and full write-up: `README.md`; reproduce with `make setup && make binance && make backtest`.*
