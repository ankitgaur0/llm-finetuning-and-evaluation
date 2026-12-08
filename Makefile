.PHONY: help install dev test lint format clean p03-data p03-eval-base p03-smoke

P03 := llm_finetuning.projects.p03_tax_reasoning_grpo
P03_CFG ?= llm_finetuning/projects/p03_tax_reasoning_grpo/configs/full.yaml

p03-data:
	uv run python -m $(P03).generator --config $(P03_CFG)

p03-eval-base:
	uv run python -m $(P03).evaluate --config $(P03_CFG) --name prompt_only --limit 100

p03-smoke:
	uv run python -m $(P03).generator --config llm_finetuning/projects/p03_tax_reasoning_grpo/configs/smoke.yaml
	uv run python -m $(P03).train --config llm_finetuning/projects/p03_tax_reasoning_grpo/configs/smoke.yaml --method grpo --name smoke

help:
	@echo "LLM Fine-tuning Project"
	@echo "Available commands:"
	@echo "  make install      Install dependencies"
	@echo "  make dev          Setup development environment"
	@echo "  make test         Run tests"
	@echo "  make lint         Run linting checks"
	@echo "  make format       Format code"
	@echo "  make clean        Clean build artifacts"

install:
	uv sync

dev: install
	uv run pip install -e .

test:
	uv run pytest tests/ -v

lint:
	uv run ruff check . --select=E,W,F,I

format:
	uv run ruff format . --preview

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .pytest_cache -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ruff_cache -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ *.egg-info
