PY := .venv/bin/python

.PHONY: setup ingest analyze backtest sensitivity forecast robustness crosscheck test
setup:
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
ingest:
	$(PY) -m depower.cli ingest --source energy_charts --start 2023-01-01
analyze:
	$(PY) -m depower.cli analyze
backsensitivity:
	$(PY) -m depower.cli sensitivity
forecast:
	$(PY) -m depower.cli forecast
robustness:
	$(PY) -m depower.cli robustness
crosscheck:
	$(PY) -m depower.cli crosscheck
test:
	$(PY) -m depower.cli backtest
crosscheck:
	$(PY) -m depower.cli crosscheck
test:
	$(PY) -m pytest -q
