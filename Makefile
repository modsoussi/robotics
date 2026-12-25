SCENARIOS := pose fk reach smooth pickup

PYTHON := $(if $(HEADLESS),python,mjpython)
FLAGS  := $(if $(SEED),--seed $(SEED)) $(if $(HEADLESS),--headless)

.PHONY: $(SCENARIOS) sliders setup test

$(SCENARIOS):
	@uv run $(PYTHON) run.py --scenario $@ $(FLAGS)

sliders:
	@uv run mjpython run.py --sliders

setup:
	@./setup.sh

test:
	@uv run pytest
