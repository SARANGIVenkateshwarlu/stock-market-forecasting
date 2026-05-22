# Enterprise Stock Market Forecasting System - Makefile

.PHONY: help install test lint clean docker-build docker-run train serve colab

PYTHON := python3
PIP := pip3
DOCKER_IMAGE := stock-forecast:v2

help:
	@echo "Enterprise Stock Market Forecasting System"
	@echo ""
	@echo "Available targets:"
	@echo "  install       Install Python dependencies"
	@echo "  test          Run all unit tests"
	@echo "  train         Run full training pipeline"
	@echo "  optimize      Run with hyperparameter optimization"
	@echo "  serve         Start API server"
	@echo "  docker-build  Build Docker image"
	@echo "  docker-run    Run Docker container"
	@echo "  docker-up     Start with docker-compose"
	@echo "  lint          Run code linting"
	@echo "  clean         Remove generated files"
	@echo "  colab         Validate Colab notebook JSON"

install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements.txt
	$(PIP) install pytest pytest-cov black flake8 mypy

test:
	pytest stock_forecast/tests/ -v --tb=short

test-cov:
	pytest --cov=stock_forecast.src --cov-report=term-missing --cov-report=html

train:
	$(PYTHON) -m stock_forecast.src.cli.main \\
		--data stock_forecast/data/raw/AAPL_dataset.csv \\
		--train --ensemble \\
		--output outputs/run_$$(date +%Y%m%d_%H%M%S)

optimize:
	$(PYTHON) -m stock_forecast.src.cli.main \\
		--data stock_forecast/data/raw/AAPL_dataset.csv \\
		--train --optimize --ensemble \\
		--output outputs/optimized_$$(date +%Y%m%d_%H%M%S)

serve:
	$(PYTHON) -m stock_forecast.src.cli.main \\
		--data stock_forecast/data/raw/AAPL_dataset.csv \\
		--train --ensemble --serve \\
		--port 8080

docker-build:
	docker build -t $(DOCKER_IMAGE) -f stock_forecast/docker/Dockerfile .

docker-run:
	docker run -p 8080:8080 -v $$(pwd)/stock_forecast/data:/app/data $(DOCKER_IMAGE) \\
		--data /app/data/raw/AAPL_dataset.csv --train --ensemble --serve --port 8080

docker-up:
	cd stock_forecast/docker && docker-compose up --build

docker-down:
	cd stock_forecast/docker && docker-compose down

lint:
	black stock_forecast/src/ --check
	flake8 stock_forecast/src/ --max-line-length=120

format:
	black stock_forecast/src/

clean:
	rm -rf outputs/
	rm -rf __pycache__/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name ".DS_Store" -delete

colab:
	$(PYTHON) -c "
import json, sys
with open('stock_forecast/notebooks/colabnotebook.ipynb') as f:
    nb = json.load(f)
assert nb['nbformat'] == 4
print(f'Notebook valid: {len(nb[\"cells\"])} cells')
"
