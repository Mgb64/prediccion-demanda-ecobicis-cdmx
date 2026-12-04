#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = prediccion_demanda_ecobicis_cdmx
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	uv sync
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	ruff format --check
	ruff check

## Format source code with ruff
.PHONY: format
format:
	ruff check --fix
	ruff format



## Run tests
.PHONY: test
test:
	python -m pytest tests


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION)
	@echo ">>> New uv virtual environment created. Activate with:"
	@echo ">>> Windows: .\\\\.venv\\\\Scripts\\\\activate"
	@echo ">>> Unix/macOS: source ./.venv/bin/activate"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Download raw ECOBICI CSVs (data/raw) and validate them
.PHONY: data
data: requirements
	$(PYTHON_INTERPRETER) -m core.dataset

## Download hourly CDMX weather (Open-Meteo)
.PHONY: weather
weather:
	$(PYTHON_INTERPRETER) -m core.weather

## Build the Parquet warehouse (silver + gold) from data/raw
.PHONY: warehouse
warehouse:
	$(PYTHON_INTERPRETER) -m core.warehouse

## Simulate production over time: daily eval, drift, retraining (INICIO/FIN optional)
.PHONY: simulate
simulate:
	$(PYTHON_INTERPRETER) -m core.simulation $(if $(INICIO),--inicio $(INICIO)) $(if $(FIN),--fin $(FIN))

## Figures and summary of the simulation (reports/)
.PHONY: report
report:
	$(PYTHON_INTERPRETER) -m core.plots

## Interactive map of the simulation: builds dashboard/data and serves http://localhost:8765
.PHONY: dashboard
dashboard:
	$(PYTHON_INTERPRETER) -m core.stations
	$(PYTHON_INTERPRETER) -m core.dashboard --servir

## Serve the champion model locally (http://localhost:8000/docs)
.PHONY: serve
serve:
	uvicorn core.serving:app --host 0.0.0.0 --port 8000

## Build the Docker image
.PHONY: docker-build
docker-build:
	docker compose build

## Start MLflow + API in Docker
.PHONY: up
up:
	docker compose up -d mlflow api

## Run the whole pipeline in Docker (download -> weather -> warehouse -> simulate -> report)
.PHONY: docker-pipeline
docker-pipeline:
	docker compose run --rm app sh -c "python -m core.dataset && python -m core.weather && python -m core.warehouse && python -m core.simulation && python -m core.plots"


#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
