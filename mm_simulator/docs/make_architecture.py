"""Draw docs/architecture.png (run: .venv/bin/python docs/make_architecture.py)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).with_name("architecture.png")
C = {"data": "#DCE9F7", "calib": "#E3F1E0", "model": "#FBEBCF", "bt": "#F6DCDC",
     "find": "#EFEFEF", "edge": "#44505C", "ink": "#1F2933"}

fig, ax = plt.subplots(figsize=(16, 9.2))
ax.set_xlim(0, 16); ax.set_ylim(0, 9.2); ax.axis("off")


def box(x0, y0, x1, y1, title, lines, color):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color, ec=C["edge"], lw=1.2))
    ax.text(x0 + 0.18, y1 - 0.2, title, fontsize=11.5, fontweight="bold", color=C["ink"], va="top")
    ax.text(x0 + 0.18, y1 - 0.62, "\n".join(lines), fontsize=9, color=C["ink"], va="top",
            linespacing=1.45)


def arrow(p, q, label=None, dy=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.5, color=C["edge"]))
    if label:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12 + dy, label, fontsize=9, ha="center",
                color=C["edge"], style="italic")


ax.text(0.3, 8.95, "Market-making research stack: simulator, L1 replay backtest and ML cancel signal", fontsize=16,
        fontweight="bold", color=C["ink"], va="top")
for x, t in ((2.05, "DATA"), (6.05, "CALIBRATION / LOADING"), (10.25, "MODEL / ENGINE"), (14.3, "FINDING")):
    ax.text(x, 8.35, t, fontsize=10, color=C["edge"], ha="center", fontweight="bold")

# column 1: data  (x 0.3-3.8)
box(0.3, 6.35, 3.8, 7.95, "EODHD bars", ["XETRA ETFs, 5-min + daily", "OHLCV only, 252 days", "NaN bars cleaned"], C["data"])
box(0.3, 0.95, 3.8, 5.35, "Binance public data", ["ETHUSDT futures, 2024-03-26..30",
    "bookTicker: best bid/ask + sizes", "aggTrades: taker orders", "SHA-256 verified downloads",
    "2.7 M taker orders,", "~46 M quote updates", "", "train: 03-26..28", "test:   03-29..30"], C["data"])

# column 2  (x 4.3-7.8)
box(4.3, 6.35, 7.8, 7.95, "calibrate.py", ["sigma, random-walk checks", "Roll / Corwin-Schultz: spread", "not identified from bars", "-> sigma to the simulator"], C["calib"])
box(4.3, 3.65, 7.8, 5.35, "microcal.py", ["touch intensity A, k (bootstrap CI)", "markouts, net PnL by distance", "hourly toxicity", "-> A, k, sigma to the simulator"], C["calib"])
box(4.3, 0.95, 7.8, 2.65, "backtest.build_events", ["merge quotes + trades by time", "trades before quotes at ties", "6.7-12 M events per day"], C["calib"])

# column 3  (x 8.3-12.2)
box(8.3, 5.3, 12.2, 7.95, "Stylised simulator (mmsim)",
    ["model.py: Avellaneda-Stoikov quotes", "sim.py: informed flow (pi, rho,", "   horizon), regime switching",
     "adaptive.py: markout estimate of pi,", "   spread widening", "study.py: tune / evaluate on seeds,", "   oracle benchmarks"], C["model"])
box(8.3, 3.35, 12.2, 4.95, "ML cancel signal", ["features.py: 17 features, 100 ms grid", "mlsignal.py: 3-class LightGBM,",
    "walk-forward, out-of-fold scores"], C["model"])
box(8.3, 0.95, 12.2, 2.65, "Replay engine (numba)", ["queue models 0/1/2, latency,", "inventory limit, signal cancel,",
    "pause counterfactual, placebo"], C["bt"])

# column 4  (x 12.7-15.9)
box(12.7, 5.3, 15.9, 7.95, "Simulator findings",
    ["Best gamma rises with pi;", "widening beats re-tuning gamma", "",
     "Exogenous-fill AS gets the profit", "sign wrong: +19.6 vs -44.3", "per 300 s with measured toxicity"], C["find"])
box(12.7, 3.35, 15.9, 4.95, "ML finding", ["Ranks fills, but gains ~0.07 bps;", "queue-priority loss ~0.05 bps;", "still needs a rebate"], C["find"])
box(12.7, 0.95, 15.9, 2.65, "Backtest finding", ["Passive touch quote loses", "before fees in every queue model",
    "and latency; ~0.8-1 bp rebate", "needed to break even"], C["find"])

# arrows
arrow((3.8, 7.15), (4.3, 7.15))
arrow((3.8, 4.5), (4.3, 4.5))
arrow((3.8, 1.8), (4.3, 1.8))
arrow((7.8, 7.15), (8.3, 7.15))
arrow((7.8, 5.0), (8.3, 6.0))
arrow((7.8, 2.3), (8.3, 3.9))
arrow((7.8, 1.8), (8.3, 1.8))
arrow((10.25, 3.35), (10.25, 2.65))
arrow((12.2, 6.6), (12.7, 6.6))
arrow((12.2, 4.15), (12.7, 4.15))
arrow((12.2, 1.8), (12.7, 1.8))

# footer
ax.add_patch(FancyBboxPatch((0.3, 0.1), 15.6, 0.55, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="white", ec=C["edge"], lw=1.0, ls="--"))
ax.text(8.1, 0.375, "Method: tune on train, evaluate out of sample  |  common random numbers  |  oracle and placebo "
        "benchmarks  |  118 tests, secrets never logged", fontsize=10, ha="center", va="center", color=C["ink"])
fig.savefig(OUT, dpi=140, bbox_inches="tight", facecolor="white")
print("wrote", OUT)
