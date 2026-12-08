# quantitative_trading

| folder | what |
|---|---|
| `de_power_battery/` | German power market data pipeline, price and solar analysis, battery dispatch backtest (package `depower`) |
| `mm_simulator/` | Market-making simulator, calibration and L1 replay backtest, LightGBM cancel signal (package `mmsim`) |

## One shared environment

```bash
cd /home/tianqi/Projects/quantitative_trading
conda env create -f environment.yml
conda activate quant
python -m ipykernel install --user --name quant --display-name "quant"   # kernel for the notebooks
```

Both projects are installed in editable mode, so edits in `src/` take effect without reinstalling. In VS Code or Jupyter, pick the kernel **quant**. Run each project's commands from its own folder, e.g. `cd mm_simulator && python -m mmsim.cli ml-train` or `cd de_power_battery && depower --help`.

Do not install these projects into an environment that already has another package named `mmsim` (a PyPI maze simulator exists under that name); `pip` would replace it.

The `make` targets use each project's local `.venv`. To use the shared environment instead, run `make PY=python <target>` with `quant` activated.
