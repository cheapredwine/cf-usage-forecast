.PHONY: verify test lint demo

verify: lint test

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

test:
	uv run pytest -q

demo:
	uv run cf-usage-forecast demo
