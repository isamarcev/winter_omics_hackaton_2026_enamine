# Single entry point for every routine operation. Use these targets, not raw tools.
UV ?= uv

.PHONY: help setup lint fmt typecheck test test-cov smoke report clean fixtures warmup compare bonus run-retrieval run-classification platemap reference lincs reproduce research serve reload share checks comments tasks submission

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-20s %s\n", $$1, $$2}'

setup:  ## create .venv, install dependencies from uv.lock, fetch the public LINCS reference
	$(UV) sync --locked
	@$(MAKE) --no-print-directory lincs || echo "LINCS reference not downloaded: run 'make lincs' before the bonus"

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

LINCS_REPO := broadinstitute/lincs-cell-painting/061870127481dcd73c29df85ebcfddeac2ed0828
LINCS_DIR := data/external/lincs
LINCS_PROFILES := 2016_04_01_a549_48hr_batch1_consensus_modz_dmso.csv.gz

lincs:  ## download the public LINCS reference for the bonus (69 MB; skips files already there)
	@mkdir -p $(LINCS_DIR)
	@test -f $(LINCS_DIR)/$(LINCS_PROFILES) || curl -fL -o $(LINCS_DIR)/$(LINCS_PROFILES) \
	  https://media.githubusercontent.com/media/$(LINCS_REPO)/consensus/2016_04_01_a549_48hr_batch1/$(LINCS_PROFILES)
	@test -f $(LINCS_DIR)/repurposing_info_external_moa_map_resolved.tsv || curl -fL \
	  -o $(LINCS_DIR)/repurposing_info_external_moa_map_resolved.tsv \
	  https://raw.githubusercontent.com/$(LINCS_REPO)/metadata/moa/repurposing_info_external_moa_map_resolved.tsv

reproduce: lincs  ## organizers' data end to end: plate maps, warm-up, LINCS reference, main task, bonus
	$(UV) run cellpainting platemap --config configs/enamine.yaml --plate main
	$(UV) run cellpainting platemap --config configs/enamine_bonus.yaml --plate bonus
	$(UV) run cellpainting run --config configs/enamine.yaml
	$(UV) run cellpainting run --config configs/lincs.yaml
	$(UV) run cellpainting run --config configs/enamine_compare.yaml
	$(UV) run cellpainting run --config configs/enamine_bonus.yaml

RESEARCH := build effect_measure_choice piperine_vs_cmpd1 common_response structures \
  mentor_dose_by_dose visualization_choice bonus_validation report_checks mentor_bonus_nucleus \
  separability_checks bonus_single_dose cmpd3_nucleus

research:  ## one-off studies behind the slides, into runs/research/ (after reproduce; ~6 min)
	@mkdir -p runs/research
	@for study in $(RESEARCH); do \
	  echo "research.$$study"; $(UV) run python -m research.$$study || exit 1; done

platemap:  ## write the 4T1 plate map to the path in schema.plate_map
	$(UV) run cellpainting platemap --config configs/enamine.yaml --plate main

run-retrieval:  ## retrieval workflow on the synthetic fixture
	$(UV) run cellpainting run --config configs/retrieval.yaml

run-classification:  ## classification workflow on the synthetic fixture
	$(UV) run cellpainting run --config configs/classification.yaml

report:  ## rebuild runs/index.html — the page to open when you are not in a terminal
	$(UV) run cellpainting report --config configs/retrieval.yaml

serve:  ## read-only dashboard over runs/ on http://127.0.0.1:8787 (password in the log)
	@set -a; if [ -f .env.share ]; then . ./.env.share; fi; set +a; $(UV) run cellpainting serve

reload:  ## restart the dashboard in the background after a code change; the tunnel stays up
	@pkill -f "cellpainting serve" 2>/dev/null; sleep 1; mkdir -p runs/_share
	@set -a; if [ -f .env.share ]; then . ./.env.share; fi; set +a; \
	  nohup $(UV) run cellpainting serve > runs/_share/serve.log 2>&1 &
	@for i in 1 2 3 4 5 6 7 8 9 10; do \
	  curl -s -o /dev/null --max-time 2 http://127.0.0.1:$${SHARE_PORT:-8787}/login && \
	  { echo "dashboard restarted; log: runs/_share/serve.log"; exit 0; }; sleep 1; done; \
	  echo "dashboard did not answer; see runs/_share/serve.log" >&2; exit 1

share:  ## dashboard + ngrok tunnel; static address from NGROK_DOMAIN in .env.share
	@UV="$(UV)" bash scripts/share-tunnel.sh

checks:  ## run lint and tests once and store the status the dashboard shows
	$(UV) run cellpainting checks

comments:  ## print open dashboard comments grouped by page (ARGS=--all for resolved too)
	@$(UV) run cellpainting comments $(ARGS)

tasks:  ## print dashboard tasks with their current status, grouped by assignee
	@$(UV) run cellpainting tasks

submission:  ## freeze the latest real-data runs into submission/ (BY="name" to sign it)
	@$(UV) run cellpainting submission $(if $(BY),--by "$(BY)")

clean:  ## remove caches and build leftovers
	rm -rf .pytest_cache .ruff_cache .mypy_cache
	find src tests -name __pycache__ -type d -exec rm -rf {} +
