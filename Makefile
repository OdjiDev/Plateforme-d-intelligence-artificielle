.PHONY: help install run test lint format seed docker-build docker-up docker-down

help:
	@echo "Commandes disponibles :"
	@echo "  make install      Installer les dépendances de développement"
	@echo "  make run          Lancer l'API en mode rechargement"
	@echo "  make test         Exécuter la suite de tests"
	@echo "  make lint         Vérifier le code (ruff check + format)"
	@echo "  make format       Formater et corriger automatiquement"
	@echo "  make seed         Charger la base documentaire de démonstration"
	@echo "  make docker-build Construire l'image Docker"
	@echo "  make docker-up    Démarrer la stack Docker Compose"
	@echo "  make docker-down  Arrêter la stack Docker Compose"

install:
	python -m pip install -r requirements-dev.txt

run:
	uvicorn app.main:app --reload

test:
	pytest

lint:
	ruff check app tests
	ruff format --check app tests

format:
	ruff format app tests
	ruff check --fix app tests

seed:
	python -m app.cli seed

docker-build:
	docker build -t ai-platform:latest .

docker-up:
	docker compose up --build

docker-down:
	docker compose down
