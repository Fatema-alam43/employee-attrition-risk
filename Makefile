.PHONY: install test run
install:
	python -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
test:
	pytest -q
run:
	attrition --config configs/default.yaml
