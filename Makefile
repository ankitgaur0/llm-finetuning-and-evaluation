.PHONY: help install dev test lint format clean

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
