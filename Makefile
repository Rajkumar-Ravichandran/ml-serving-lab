.PHONY: check train serve demo

PY ?= .venv/bin/python
PIP ?= .venv/bin/pip

install:
	python3 -m venv .venv
	$(PIP) install -e ".[dev]"

train:
	$(PY) scripts/train.py

check: train
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts
	$(PY) -m pytest -q

serve:
	$(PY) -m uvicorn servinglab.app:app --host 127.0.0.1 --port 8000