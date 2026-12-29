.PHONY: verify test lint demo calibrate

verify: lint test

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

test:
	uv run pytest -q

demo:
	uv run cf-usage-forecast demo

calibrate:
	uv run python scripts/calibrate.py
