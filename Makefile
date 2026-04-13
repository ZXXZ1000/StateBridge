.PHONY: help install install-dev lint format test clean smoke train-updater train-eval

help:
	@echo "StateBridge - Makefile Commands"
	@echo ""
	@echo "Setup:"
	@echo "  install        Install production dependencies"
	@echo "  install-dev    Install with dev dependencies"
	@echo ""
	@echo "Development:"
	@echo "  lint           Run linting checks"
	@echo "  format         Format code with black"
	@echo "  test           Run tests"
	@echo ""
	@echo "Training:"
	@echo "  smoke          Run smoke test pipeline"
	@echo "  train-updater  Run updater training"
	@echo "  train-eval     Run evaluator training"
	@echo ""
	@echo "Cleanup:"
	@echo "  clean          Remove build artifacts and cache"

install:
	pip install -r requirements.txt
	pip install -e .

install-dev:
	pip install -r requirements.txt
	pip install -e ".[dev]"

lint:
	ruff check src/ scripts/
	black --check src/ scripts/

format:
	black src/ scripts/
	ruff check --fix src/ scripts/

test:
	python -m pytest tests/ -v

smoke:
	python scripts/pipeline/run_smoke.py --config configs/pipeline/smoke.yaml

train-updater:
	python scripts/train/train_updater.py --config configs/train/updater_smoke.yaml

train-eval:
	python scripts/eval/eval_updater.py

clean:
	rm -rf __pycache__/
	rm -rf src/**/__pycache__/
	rm -rf .pytest_cache/
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
