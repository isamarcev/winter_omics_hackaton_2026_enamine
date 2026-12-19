# Single entry point for every routine operation. Use these targets, not raw tools.
UV ?= uv

.PHONY: help setup lint fmt typecheck test test-cov smoke report clean fixtures warmup compare bonus run-retrieval run-classification platemap reference

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-20s %s\n", $$1, $$2}'

setup:  ## create .venv and install dependencies from uv.lock
	$(UV) sync --locked

lint:  ## check style
	$(UV) run ruff check .

fmt:  ## auto-format
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck:  ## static typing (optional dev dependency)
	$(UV) run python -c "import mypy" 2>/dev/null && $(UV) run mypy src || echo "mypy is not installed; skipping"

test:  ## full test suite
	$(UV) run pytest -q

test-cov:  ## test suite with coverage
	$(UV) run pytest -q --cov=cellpainting --cov-report=term-missing

smoke:  ## fastest end-to-end check of the CLI
	$(UV) run pytest -q tests/test_cli.py

fixtures:  ## generate the Enamine-shaped fixtures (skips what already exists)
	-$(UV) run cellpainting generate --config configs/warmup.yaml
	-$(UV) run cellpainting generate --config configs/bonus.yaml

warmup: fixtures  ## official warm-up: six steps, 13 conditions
	$(UV) run cellpainting run --config configs/warmup.yaml

compare: fixtures  ## main task: compare the four compounds
	$(UV) run cellpainting run --config configs/compare.yaml

bonus: fixtures  ## bonus: rank the mechanisms of action of compound X
	$(UV) run cellpainting run --config configs/bonus.yaml

reference:  ## bonus: direction of change per mechanism class, from LINCS
	$(UV) run cellpainting run --config configs/lincs.yaml

platemap:  ## write the 4T1 plate map to the path in schema.plate_map
	$(UV) run cellpainting platemap --config configs/enamine.yaml --plate main

run-retrieval:  ## retrieval workflow on the synthetic fixture
	$(UV) run cellpainting run --config configs/retrieval.yaml

run-classification:  ## classification workflow on the synthetic fixture
	$(UV) run cellpainting run --config configs/classification.yaml

report:  ## rebuild runs/index.html — the page to open when you are not in a terminal
	$(UV) run cellpainting report --config configs/retrieval.yaml

clean:  ## remove caches and build leftovers
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find src tests -name __pycache__ -type d -exec rm -rf {} +
