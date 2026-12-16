# Plateforme d'Intelligence Artificielle

Plateforme backend de bout en bout pour **intégrer, servir, gérer et évaluer des modèles d'IA**, avec un moteur de **recherche documentaire augmentée (RAG)** et un **historique de conversations**.

> Projet construit pas à pas, une fonctionnalité par commit, pour apprendre l'ingénierie IA avec Python, FastAPI, scikit-learn et les bonnes pratiques MLOps.

## Stack

- **API** : FastAPI, Pydantic v2, Uvicorn
- **ML** : scikit-learn, joblib
- **RAG** : extraction PDF/TXT/Markdown, chunking, retrieval TF-IDF + similarité cosinus, réponses citées
- **Persistance** : SQLAlchemy 2, SQLite
- **Qualité** : pytest, ruff, GitHub Actions, Docker

## Démarrage rapide

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux
pip install -r requirements-dev.txt
cp .env.example .env
uvicorn app.main:app --reload
```

La documentation interactive sera disponible sur `http://localhost:8000/docs`.

## Suivi pédagogique

Chaque fonctionnalité est développée dans un commit conventionnel (`feat:`, `chore:`, `docs:`…) et poussée sur `main`. Le guide complet est disponible dans [`docs/TUTORIAL.md`](docs/TUTORIAL.md).
