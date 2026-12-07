.PHONY: install test lint run

install:
	pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests

run:
	smart-mcq run -c configs/default.yaml
