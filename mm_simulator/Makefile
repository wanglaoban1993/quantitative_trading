PY := .venv/bin/python

.PHONY: setup run sweep adaptive regime calibrate binance micro-study backtest ml-features ml-train ml-backtest ml-priority test
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
run:
	$(PY) -m mmsim.cli run --paths 2000 --seed 0
sweep:
	$(PY) -m mmsim.cli sweep --paths 10000 --seed 0
adaptive:
	$(PY) -m mmsim.cli adaptive
regime:
	$(PY) -m mmsim.cli regime
calibrate:
	$(PY) -m mmsim.cli calibrate
binance:
	$(PY) -m mmsim.cli binance
micro-study:
	$(PY) -m mmsim.cli micro-study
backtest:
	$(PY) -m mmsim.cli backtest
ml-features:
	$(PY) -m mmsim.cli ml-features
ml-train:
	$(PY) -m mmsim.cli ml-train
ml-backtest:
	$(PY) -m mmsim.cli ml-backtest
ml-priority:
	$(PY) -m mmsim.cli ml-priority
test:
	$(PY) -m pytest -q
