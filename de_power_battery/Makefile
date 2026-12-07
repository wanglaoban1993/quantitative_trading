PY := .venv/bin/python

.PHONY: setup ingest analyze backtest test
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
ingest:
	$(PY) -m depower.cli ingest --source energy_charts --start 2023-01-01
analyze:
	$(PY) -m depower.cli analyze
backtest:
	$(PY) -m depower.cli backtest
test:
	$(PY) -m pytest -q
