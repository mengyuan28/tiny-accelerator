.PHONY: build test lint

PYTHON ?= python3

build:
	$(PYTHON) -m build

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
