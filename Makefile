.PHONY: install lint format test run up down simulate

install:        ## Install backend dev dependencies
	pip install -r backend/requirements-dev.txt

lint:           ## Lint, format check and type check
	cd backend && ruff check . && ruff format --check . && mypy app

format:
	cd backend && ruff check --fix . && ruff format .

test:           ## Run the test suite with coverage
	cd backend && pytest --cov=app --cov-report=term-missing

run:            ## Run the API with auto-reload
	cd backend && uvicorn app.main:app --reload

up:             ## Full stack: Postgres + API + simulated motor
	docker compose up --build

down:
	docker compose down

simulate:       ## Feed a running API with simulated motor data
	python edge/simulator.py --fault OuterRace
