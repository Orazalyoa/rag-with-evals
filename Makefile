.PHONY: help install test lint fmt eval ablation tune ask docker-build docker-run clean

PY ?= python
export PYTHONPATH := src

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## Install the package and dev tools
	$(PY) -m pip install -e ".[dev]"

test:  ## Run the test suite
	$(PY) -m pytest

lint:  ## Check formatting and lint rules
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

fmt:  ## Apply formatting
	$(PY) -m ruff format src tests scripts
	$(PY) -m ruff check --fix src tests scripts

eval:  ## Score the default configuration on the test split
	$(PY) -m ragevals.cli eval --min-recall5 0.80

ablation:  ## Run every configuration and write results/
	$(PY) -m ragevals.cli ablation

tune:  ## Hyper-parameter sweeps (dev split only)
	$(PY) scripts/tune_reranker.py
	$(PY) scripts/tune_answerer.py

power:  ## How many questions the benchmark would need
	$(PY) scripts/power_analysis.py

ask:  ## make ask Q="how long is the warranty?"
	$(PY) -m ragevals.cli ask "$(Q)"

docker-build:  ## Build the container
	docker build -t rag-with-evals .

docker-run:  ## Run the ablation inside the container
	docker run --rm rag-with-evals ablation

clean:  ## Remove build and cache artefacts
	rm -rf .pytest_cache .ruff_cache build dist *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
