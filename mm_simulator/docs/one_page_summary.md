# Market making on ETHUSDT: simulator, replay backtest and a learned cancel signal

**Question.** If part of the flow a market maker faces is informed, how should it quote, and does a passive quote on real data make money? I built a simulator, calibrated it on Binance data, replayed recorded quotes and trades against a passive maker, and tested a LightGBM signal in that replay. On the tested data the answer is no, and I kept that result.

![architecture](architecture.png)

## What I built

1. **Simulator.** Avellaneda–Stoikov quotes with informed flow (share π), a maker that estimates π from its own delayed markouts and widens, and a calm/toxic regime switch. Tuned on one seed, evaluated on others, with oracle benchmarks.
2. **Calibration.** Bars cannot identify spread or fills. Binance ETHUSDT quotes and trades (5 days, 2.7 M taker orders) gave λ(d) = A·e^(−kd) with A = 0.90/s, k = 9.0/USDT, σ = 0.32 USDT/√s, with bootstrap intervals.
3. **Replay backtest.** A numba engine replays best bid/ask and trades against a 1 ETH quote per side, with latency, inventory limit, three queue bounds and placebo baselines. Tuned on 3 days, tested on 2.
4. **ML signal.** 3-class LightGBM (mid down / unchanged / up in 1 s) on 17 L1 features, trained walk-forward, used to cancel the endangered side.

## What I found

| Result | Number |
|---|---|
| Exogenous-fill AS model, per 300 s | **+19.6** in its own world, **−44.3** with measured toxicity (data: −0.27 per fill at the same distance) |
| Adaptive widening (simulator, π = 0.8) | wins back ~19% of the loss from informed flow, more than re-tuning γ; its π estimate is biased low (~0.65×) |
| Backtest, test days, no fees | **negative in every queue model and latency**; always-quote −30k to −33k USDT, break-even fee −0.4 to −0.9 bps |
| LightGBM signal | AUC 0.83–0.87, only 0.002–0.008 above imbalance alone. It ranks real fills (safest fifth −0.43 bps at 1 s, most endangered −0.94) but **no group is profitable**; cancelling by it gains +0.02 bps per notional |
| Why so little? (counterfactual keeping queue place) | re-posting at the back of the queue costs ~0.05 bps; with free priority the gain is +0.07 bps, still negative overall |
| Placebo (fills decoupled from price moves) | −0.4k to −3.3k vs. −30k real: the loss is adverse selection in the data, not an engine artefact |

Passive touch quoting here needs roughly a 0.8–1 bp rebate to break even. I have not verified any real fee schedule.

## What I checked

118 unit tests. Features use only events before each bin (tested); walk-forward never sees the scored day or the future (tested); an oracle score must beat always-quote and a shifted one must not (tested). Results reproduce from `make test && make backtest`. Bugs found and fixed: NaN bars that biased σ, a toxicity statistic that ignored its distance filter (0.38 vs. 1.44), an invalid first placebo, a tuning objective that preferred "never trade", and a label that conditioned on a future move.

## Limits

One symbol, five days of early 2024, two test days, no confidence intervals on the ML and priority results. L1 data only: queue position is a bound (factor ~2 between models), no depth, no market impact. The pause counterfactual does not exist on a real exchange. The CLI wiring (data loading, report writing) is untested. Nothing here shows a profitable strategy.

## Next

L2 depth for a tighter queue model and better features; a move-size target; more days and symbols with confidence intervals; a cancel scheme that keeps queue priority.

*Full write-up and code: `README.md`. Reproduce: `make setup && make binance && make backtest`; ML part: `make ml-features ml-train ml-backtest`.*
