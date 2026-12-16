# Plateforme d'Intelligence Artificielle

[![CI](https://github.com/OdjiDev/Plateforme-d-intelligence-artificielle/actions/workflows/ci.yml/badge.svg)](https://github.com/OdjiDev/Plateforme-d-intelligence-artificielle/actions/workflows/ci.yml)

Plateforme de bout en bout pour **intégrer, servir, gérer et évaluer des modèles d'IA**, avec un moteur de **recherche documentaire augmentée (RAG)** et un **historique de conversations**. Elle inclut une **console web** autonome servie directement par FastAPI, en plus de la documentation Swagger.

> Projet construit pas à pas, une fonctionnalité par commit, pour apprendre l'ingénierie IA avec Python, FastAPI, scikit-learn et les bonnes pratiques MLOps. Aucune clé d'API externe n'est nécessaire.

---

## Sommaire

- [Fonctionnalités](#fonctionnalités)
- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Démarrage rapide](#démarrage-rapide)
- [Interface web](#interface-web)
- [Démo en cinq minutes](#démo-en-cinq-minutes)
- [API](#api)
- [Configuration](#configuration)
- [Tests et qualité](#tests-et-qualité)
- [Structure du projet](#structure-du-projet)
- [Parcours pédagogique](#parcours-pédagogique)
- [Limites et pistes d'évolution](#limites-et-pistes-dévolution)

---

## Fonctionnalités

| # | Fonctionnalité | Ce que fait la plateforme |
|---|----------------|---------------------------|
| 1 | **Intégration de modèles IA** | Entraînement reproductible d'un classifieur de sentiment français (`sentiment-fr`), artefact versionné et chargement paresseux en mémoire. |
| 2 | **API d'inférence** | Prédiction unitaire ou par lot, résolution du modèle par nom, identifiant ou version, latence mesurée. |
| 3 | **Recherche documentaire RAG** | Ingestion TXT / Markdown / PDF, découpage avec chevauchement, index TF-IDF (mots + bigrammes), similarité cosinus. |
| 4 | **Gestion des modèles** | Registre avec cycles de vie `registered` → `active` → `archived`, activation d'une version, déchargement, métadonnées. |
| 5 | **Historique de conversations** | Conversations persistées, messages, citations et latences ; endpoint `/chat` qui orchestre recherche + réponse sourcée. |
| 6 | **Évaluation des performances** | Exactitude, précision/rappel/F1 macro, matrice de confusion, latence moyenne, débit, historique des évaluations. |

Le tout est complété par une **console web** (chat RAG, recherche, documents, modèles, inférence, évaluations), une **base documentaire de démonstration** (seed CLI), une **authentification optionnelle par clé d'API**, une **image Docker**, un **Makefile** et une **CI GitHub Actions**.

## Architecture

```text
                        ┌──────────────────────────────────────────┐
                        │              FastAPI (app/)              │
                        │  /models  /inference  /evaluations       │
                        │  /documents  /rag  /conversations  /chat │
                        └───────────────┬──────────────────────────┘
                                        │
          ┌─────────────────────────────┼──────────────────────────────┐
          │                             │                              │
┌─────────▼─────────┐        ┌──────────▼──────────┐        ┌──────────▼──────────┐
│  ModelRuntime     │        │  RagIndex (TF-IDF)  │        │  Services métier    │
│  cache joblib     ├────────┤  chunks + cosinus   ├────────┤  models, docs, RAG, │
│  artefacts disque │        │  cache + empreinte  │        │  chat, évaluations  │
└─────────┬─────────┘        └──────────┬──────────┘        └──────────┬──────────┘
          │                             │                              │
          └─────────────────────────────┼──────────────────────────────┘
                                        │
                          ┌─────────────▼─────────────┐
                          │  SQLAlchemy 2 + SQLite    │
                          │  modèles, documents,      │
                          │  conversations, évals     │
                          └───────────────────────────┘
```

Points clés :

- **Un seul processus, zéro dépendance externe** : idéal pour apprendre et pour un déploiement de démonstration.
- **Index en mémoire** avec détection automatique des changements en base (empreinte), donc pas de réindexation manuelle après un ajout de document.
- **Génération extractive locale** : la réponse est construite à partir des meilleures phrases des passages retrouvés, avec des citations `[1]`, `[2]`, `[3]`. Aucun grand modèle de langage n'est requis ; l'interface est prête à recevoir un générateur plus puissant.

## Stack technique

- **API** : FastAPI, Pydantic v2, Uvicorn
- **ML** : scikit-learn (TF-IDF, régression logistique, validation croisée), joblib
- **RAG** : extraction PDF/TXT/Markdown (`pypdf`), chunking overlap-aware, retrieval TF-IDF + cosinus, réponses citées
- **Persistance** : SQLAlchemy 2, SQLite
- **Frontend** : HTML, CSS et JavaScript natifs (aucun build Node), servis par FastAPI
- **Qualité** : pytest (121 tests, ~96 % de couverture), ruff, GitHub Actions
- **Industrialisation** : Docker, Docker Compose, Makefile

## Démarrage rapide

Prérequis : Python 3.12 (scikit-learn 1.10 exige Python 3.12 ou supérieur).

```bash
git clone https://github.com/OdjiDev/Plateforme-d-intelligence-artificielle.git
cd Plateforme-d-intelligence-artificielle

python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

pip install -r requirements-dev.txt
cp .env.example .env             # Windows : copy .env.example .env

python -m app.cli seed           # base documentaire de démonstration (idempotent)
uvicorn app.main:app --reload
```

- Console web : <http://localhost:8000/ui/>
- Documentation interactive Swagger : <http://localhost:8000/docs>
- Schéma OpenAPI : <http://localhost:8000/openapi.json>
- Sonde de santé : <http://localhost:8000/api/v1/health>

Au premier démarrage, le modèle `sentiment-fr` est entraîné automatiquement (quelques secondes) puis mis en cache. Les fois suivantes, l'artefact existant est simplement rechargé.

### Avec Docker

```bash
cp .env.example .env
docker compose up --build
```

L'API est exposée sur <http://localhost:8000>. Les données (SQLite, uploads) et les artefacts de modèles sont conservés dans deux volumes nommés, donc un `docker compose down` ne perd rien.

Pour arrêter et supprimer les volumes :

```bash
docker compose down -v
```

## Interface web

La console est disponible sur <http://localhost:8000/ui/> dès que l'API tourne. C'est une application statique (HTML/CSS/JS, aucun build Node) servie par FastAPI : elle fonctionne donc aussi dans le conteneur Docker.

| Onglet | Ce que vous pouvez faire |
|--------|--------------------------|
| **Chat RAG** | Créer, reprendre et supprimer des conversations, poser une question et lire les citations `[n]` avec leur score. |
| **Recherche** | Interroger l'index TF-IDF et comparer les passages retrouvés. |
| **Documents** | Lister la base documentaire, ajouter un texte, téléverser un fichier TXT/MD/PDF, supprimer un document. |
| **Modèles** | Voir le registre, activer une version, décharger un modèle de la mémoire. |
| **Inférence** | Analyser un lot de textes (un par ligne) avec le modèle choisi. |
| **Évaluations** | Lancer une évaluation sur le jeu de référence et comparer l'historique. |

Si `API_KEY` est configurée, renseignez la clé dans le champ **Clé API** en haut à droite : elle est mémorisée dans le navigateur (`localStorage`) et envoyée dans l'en-tête `X-API-Key`. La page `/ui/` reste publique, seules les routes métier exigent la clé.

## Démo en cinq minutes

```bash
# 1. Charger la base documentaire (5 documents : RAG, TF-IDF, sentiment, évaluation, MLOps)
python -m app.cli seed

# 2. Poser une question au chat RAG
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Quels sont les avantages du RAG ?"}'

# 3. Rechercher directement les passages pertinents
curl -X POST http://localhost:8000/api/v1/rag/search \
  -H "Content-Type: application/json" \
  -d '{"query": "métriques d évaluation", "top_k": 3}'

# 4. Analyser le sentiment d'un lot de textes
curl -X POST http://localhost:8000/api/v1/inference/predict \
  -H "Content-Type: application/json" \
  -d '{"model": "sentiment-fr", "inputs": ["J adore cette plateforme.", "Le service est vraiment décevant."]}'

# 5. Évaluer le modèle sur le jeu de référence
curl -X POST http://localhost:8000/api/v1/evaluations \
  -H "Content-Type: application/json" \
  -d '{"model": "sentiment-fr", "dataset": "sentiment-benchmark"}'
```

Le seed est **idempotent** : les documents déjà présents (même titre) sont ignorés. Utilisez `python -m app.cli seed --reset` pour repartir d'une base documentaire propre — attention, cette option supprime tous les documents existants.

> **PowerShell** : utilisez `curl.exe` et échappez les guillemets internes, ou passez par Swagger. Exemple : `curl.exe -X POST http://localhost:8000/api/v1/rag/search -H "Content-Type: application/json" -d '{\"query\": \"RAG\"}'`.

## API

Toutes les routes sont préfixées par `/api/v1`. Les routes métier exigent l'en-tête `X-API-Key` **uniquement si** `API_KEY` est définie dans la configuration. Les sondes `/health` restent toujours publiques.

### Santé

| Méthode | Route | Description |
|---------|-------|-------------|
| `GET` | `/health` | Nom, version et environnement de l'application |
| `GET` | `/health/ready` | Vérifie la connexion à la base de données |

### Modèles

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/models` | Enregistrer un modèle (`name`, `version`, `task`, `provider`, `artifact_path`, `config`) |
| `GET` | `/models` | Lister avec pagination (`limit`, `offset`, `status`) |
| `GET` | `/models/{id}` | Détail d'un modèle |
| `PATCH` | `/models/{id}` | Mettre à jour description et configuration |
| `POST` | `/models/{id}/activate` | Activer cette version (archive automatiquement l'ancienne) |
| `POST` | `/models/{id}/unload` | Décharger le modèle de la mémoire |
| `DELETE` | `/models/{id}` | Supprimer un modèle non actif |

### Inférence

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/inference/predict` | Prédire sur un lot de textes (1 à 256 entrées) |

```json
{
  "model": "sentiment-fr",
  "version": "1.0.0",
  "inputs": ["Ce produit est excellent.", "Je suis très déçu."]
}
```

La réponse contient le modèle résolu, les prédictions (`label`, `score`, distribution `scores`), la taille du lot et la latence.

### Évaluations

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/evaluations` | Évaluer sur un jeu intégré (`sentiment-benchmark`) ou des `samples` étiquetés |
| `GET` | `/evaluations` | Historiser les évaluations (filtre `model_id`) |
| `GET` | `/evaluations/{id}` | Détail d'une évaluation |
| `DELETE` | `/evaluations/{id}` | Supprimer une évaluation |

Métriques renvoyées : `accuracy`, `precision_macro`, `recall_macro`, `f1_macro`, détail par classe, matrice de confusion, `latency_avg_ms`, `throughput_per_second`.

### Documents

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/documents/text` | Indexer un document texte (`title`, `content`) |
| `POST` | `/documents` | Téléverser un fichier TXT, MD ou PDF (`multipart/form-data`) |
| `GET` | `/documents` | Lister les documents |
| `GET` | `/documents/{id}` | Détail du document et de ses chunks |
| `DELETE` | `/documents/{id}` | Supprimer le document et ses chunks |

### Recherche et RAG

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/rag/search` | Rechercher les passages les plus proches (`query`, `top_k`, `min_score`) |
| `POST` | `/rag/query` | Générer une réponse citée (`question`, `max_citations`) |
| `GET` | `/rag/stats` | Nombre de documents et de passages indexés |

### Conversations et chat

| Méthode | Route | Description |
|---------|-------|-------------|
| `POST` | `/conversations` | Créer une conversation (`title` optionnel) |
| `GET` | `/conversations` | Lister les conversations avec leur nombre de messages |
| `GET` | `/conversations/{id}` | Historique complet des messages |
| `PATCH` | `/conversations/{id}` | Renommer une conversation |
| `DELETE` | `/conversations/{id}` | Supprimer la conversation et ses messages |
| `POST` | `/chat` | Envoyer un message ; crée la conversation si `conversation_id` est absent |

```json
{
  "message": "Comment fonctionne la recherche TF-IDF ?",
  "conversation_id": null,
  "top_k": 4,
  "max_citations": 3
}
```

La réponse contient l'identifiant et le titre de la conversation, le message utilisateur, le message assistant avec ses citations, et la latence.

## Configuration

Toutes les valeurs se définissent par variable d'environnement ou via `.env` (voir [`.env.example`](.env.example)).

| Variable | Défaut | Description |
|----------|--------|-------------|
| `APP_NAME` | `Plateforme d'Intelligence Artificielle` | Nom affiché |
| `APP_ENV` | `development` | `development`, `test` ou `production` |
| `DEBUG` | `false` | Mode debug FastAPI |
| `API_V1_PREFIX` | `/api/v1` | Préfixe des routes |
| `DATABASE_URL` | `sqlite:///./data/platform.db` | Chaîne SQLAlchemy |
| `ARTIFACTS_DIR` | `./artifacts` | Stockage des artefacts de modèles |
| `UPLOAD_DIR` | `./data/uploads` | Fichiers téléversés |
| `MAX_BATCH_SIZE` | `32` | Taille max d'un lot d'inférence |
| `MAX_UPLOAD_SIZE_MB` | `10` | Taille max d'un fichier |
| `MAX_DOCUMENT_CHARS` | `2000000` | Taille max d'un document indexé |
| `DEFAULT_TOP_K` | `4` | Nombre de passages retournés par défaut |
| `MIN_RETRIEVAL_SCORE` | `0.05` | Score cosinus minimal |
| `CHUNK_SIZE` | `800` | Taille cible d'un chunk (caractères) |
| `CHUNK_OVERLAP` | `120` | Chevauchement entre chunks |
| `AUTO_BOOTSTRAP` | `true` | Entraîner/charger le modèle intégré au démarrage |
| `API_KEY` | *(vide)* | Active l'authentification `X-API-Key` si renseignée |
| `CORS_ORIGINS` | `["http://localhost:3000","http://localhost:5173"]` | Origines autorisées |

## Tests et qualité

```bash
pytest                                  # 121 tests
pytest --cov=app --cov-report=term     # couverture (≈ 96 %)
ruff check app tests                    # lint
ruff format --check app tests          # format
```

Avec `make` :

```bash
make test
make lint
make format
```

La CI GitHub Actions exécute le lint, la vérification de format et les tests sur Python 3.12, puis construit l'image Docker sans la publier.

## Structure du projet

```text
app/
├── api/                  # Routers FastAPI, dépendances, gestion d'erreurs
├── core/                 # Configuration, base de données, exceptions
├── ml/                   # Pipeline scikit-learn, registre runtime, données d'entraînement
├── models/               # Entités SQLAlchemy
├── schemas/              # Contrats Pydantic
├── services/             # Logique métier : modèles, inférence, évaluation, documents, RAG, chat
├── static/               # Console web : index.html, styles.css, app.js
├── cli.py                # CLI d'exploitation (seed)
└── main.py               # Fabrique FastAPI, lifespan et montage de /ui
tests/                    # Tests API et services
docs/TUTORIAL.md          # Parcours pédagogique commit par commit
Dockerfile                # Image de production
docker-compose.yml        # Stack locale avec volumes persistants
Makefile                  # Raccourcis développeur
```

## Parcours pédagogique

Chaque fonctionnalité correspond à un commit conventionnel (`feat:`, `fix:`, `chore:`, `ci:`, `docs:`…) poussé sur `main`. Le guide complet, qui explique le raisonnement, les fichiers concernés et les commandes de vérification pour chaque étape, est disponible dans [`docs/TUTORIAL.md`](docs/TUTORIAL.md).

Les grandes étapes :

1. Fondations : configuration typée, application FastAPI, persistance SQLAlchemy.
2. Modèles : entraînement reproductible, registre, runtime et artefacts.
3. Inférence : résolution de modèle, lots, mesure de latence.
4. Évaluation : métriques, matrice de confusion, historique.
5. Documents : extraction, chunking, API d'ingestion.
6. RAG : index TF-IDF, recherche, réponses citées.
7. Conversations : historique, chat orchestré.
8. Industrialisation : seed CLI, authentification, Docker, CI.
9. Interface web : console statique servie par FastAPI.
10. Documentation : ce README et le tutoriel.

## Limites et pistes d'évolution

- **Génération extractive** : les réponses sont des extraits de documents, pas des reformulations. Brancher un LLM (local ou API) derrière l'interface `RagService` est l'évolution naturelle.
- **Recherche lexicale** : TF-IDF ne capture pas la synonymie. Un index hybride (BM25 + embeddings) améliorerait le rappel.
- **SQLite** : parfait pour l'apprentissage et la démonstration ; migrer vers PostgreSQL avec Alembic pour un usage multi-utilisateurs.
- **Sécurité** : la clé d'API est un premier rempart. Pour la production, ajouter des rôles, une rotation de clés et un rate limiting.
- **Observabilité** : les latences et métriques sont stockées ; les exporter vers Prometheus/OpenTelemetry serait l'étape suivante.

---

Projet pédagogique — contributions et suggestions bienvenues.
