.DEFAULT_GOAL := help

.PHONY: help install lint test ci generate build-training-set skew-demo score docs docker-build docker-test

help: ## List available targets
	@grep -E '^[a-zA-Z][a-zA-Z0-9_-]*:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-22s %s\n", $$1, $$2}'

install: ## Install dependencies into .venv
	uv sync

lint: ## Ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

test: generate ## Generate data then run the test suite
	uv run pytest -v

ci: lint test ## Run the full CI suite locally (lint + generate + tests)

generate: ## Generate synthetic transactions and labels into data/landing/
	uv run generate-transactions --seed 42

build-training-set: generate ## Build the leakage-free training frame into data/training/
	uv run build-training-set --cutoff 2026-02-15T00:00:00+00:00

skew-demo: generate ## Run the skew demonstration and print divergence numbers
	uv run python3 -c "\
from pathlib import Path; from datetime import datetime, UTC; \
from fraud_feature_store.skew_demo import measure_label_leakage, measure_online_skew; \
tp = Path('data/landing/transactions.parquet'); lp = Path('data/landing/labels.parquet'); \
print(measure_label_leakage(tp, lp, datetime(2026, 2, 15, tzinfo=UTC))); \
s = measure_online_skew(tp, datetime(2026, 1, 1, 0, 10, 0, tzinfo=UTC)); \
print(s); [print(f'  {d[\"account_id\"]}: correct txn_count_24h={d[\"correct_txn_count_24h\"]}, naive txn_count_24h={d[\"naive_txn_count_24h\"]}') for d in s.per_account_divergences]"

score: generate ## Score acct-00418 via both paths (materialize store first)
	uv run python3 -c "\
from pathlib import Path; from datetime import datetime, UTC; \
from fraud_feature_store.online_store import materialize; \
materialize(Path('data/landing/transactions.parquet'), Path('data/online_store.duckdb'), as_of=datetime(2026, 1, 30, 20, tzinfo=UTC))"
	uv run fraud-score --account acct-00418 --transactions data/landing/transactions.parquet --store data/online_store.duckdb --as-of 2026-01-30T20:00:00+00:00

docs: ## Generate API docs into docs/api/ (published to GitHub Pages via workflow)
	uv run pdoc fraud_feature_store --output-dir docs/api

docker-build: ## Build the project image
	docker build -t fraud-feature-store .

docker-test: ## Run the test suite inside the image
	docker run --rm fraud-feature-store
