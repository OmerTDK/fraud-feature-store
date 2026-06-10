.DEFAULT_GOAL := help

.PHONY: help install lint test ci generate build-training-set docker-build docker-test

help: ## List available targets
	@grep -E '^[a-zA-Z][a-zA-Z0-9_-]*:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "%-16s %s\n", $$1, $$2}'

install: ## Install dependencies into .venv
	uv sync

lint: ## Ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

test: ## Run the test suite
	uv run pytest -v

ci: lint test ## Run the full CI suite locally

generate: ## Generate synthetic transactions and labels into data/landing/
	uv run generate-transactions --seed 42

build-training-set: ## Build the leakage-free training frame into data/training/
	uv run build-training-set --cutoff 2026-02-15T00:00:00+00:00

docker-build: ## Build the project image
	docker build -t fraud-feature-store .

docker-test: ## Run the test suite inside the image
	docker run --rm fraud-feature-store
