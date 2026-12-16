# Tutoriel : construire une plateforme d'IA, fonctionnalité par fonctionnalité

Ce guide retrace la construction du dépôt. Chaque section correspond à un ou plusieurs commits réels sur `main`, avec l'objectif, les fichiers concernés, les concepts clés et les commandes pour vérifier le résultat.

L'idée directrice : **livrer à chaque étape quelque chose qui fonctionne et qui est testé**. On commence par les fondations, on ajoute le machine learning, puis le RAG, l'historique de conversations, l'industrialisation et une interface web autonome.

---

## Sommaire

0. [Prérequis et méthode](#0-prérequis-et-méthode)
1. [Initialisation du projet](#1-initialisation-du-projet--61073e0)
2. [Configuration typée](#2-configuration-typée--d819ba2)
3. [Application FastAPI et santé](#3-application-fastapi-et-santé--44b9461)
4. [Persistance SQLAlchemy](#4-persistance-sqlalchemy--ff9c116)
5. [Correction du cycle de vie des tests](#5-correction-du-cycle-de-vie-des-tests--ce8a55c)
6. [Registre de modèles](#6-registre-de-modèles--8e9cc08)
7. [Entraînement reproductible](#7-entraînement-reproductible--69a4dfa)
8. [Runtime et artefacts](#8-runtime-et-artefacts--267683d)
9. [API d'inférence par lot](#9-api-dinférence-par-lot--2cc738b)
10. [Évaluation des performances](#10-évaluation-des-performances--b399e69)
11. [Extraction et chunking](#11-extraction-et-chunking--af49f8d)
12. [API de documents](#12-api-de-documents--4ece216)
13. [Index TF-IDF et recherche](#13-index-tf-idf-et-recherche--ee21532)
14. [Réponses RAG citées](#14-réponses-rag-citées--5eb49ba)
15. [Conversations et chat](#15-conversations-et-chat--530d034)
16. [Seed de démonstration](#16-seed-de-démonstration--444e1b7)
17. [Authentification optionnelle](#17-authentification-optionnelle--c7aca81)
18. [Docker et Compose](#18-docker-et-compose--da6f55e)
19. [Makefile](#19-makefile--bb4cf08)
20. [Intégration continue](#20-intégration-continue--eec215f)
21. [Interface web](#21-interface-web--d4bb5f8)
22. [Documentation](#22-documentation--commit-courant)
23. [Et après ?](#23-et-après-)

---

## 0. Prérequis et méthode

- Python 3.12+ (scikit-learn 1.10 exige Python 3.12)
- Git
- Docker (facultatif, pour l'étape 18)

Convention de commits utilisée :

| Préfixe | Usage |
|---------|-------|
| `feat:` | nouvelle capacité visible par l'utilisateur |
| `fix:` | correction de comportement |
| `chore:` | outillage, structure, dépendances |
| `ci:` | pipeline d'intégration continue |
| `docs:` | documentation |
| `style:` | formatage sans changement de comportement |

Chaque étape se termine par :

```bash
pytest
ruff check app tests
ruff format --check app tests
git add <fichiers>
git commit -m "feat: ..."
git push origin main
```

---

## 1. Initialisation du projet — `61073e0`

**Objectif** : poser un squelette propre avant d'écrire du code métier.

Contenu du commit :

- arborescence `app/`, `tests/`, `docs/`
- `requirements.txt` et `requirements-dev.txt`
- `.gitignore` (exclut `.venv/`, `data/`, `artifacts/`, `*.db`)
- `.gitattributes` pour des fins de ligne cohérentes
- `.env.example`
- `pyproject.toml` : configuration pytest et ruff

Choix structurants :

- séparer **dépendances d'exécution** et **dépendances de développement** ;
- pinned ranges explicites (`fastapi>=0.115,<1.0`) pour des builds reproductibles ;
- ne jamais versionner les artefacts binaires ni la base SQLite.

Vérification :

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
ruff --version
```

---

## 2. Configuration typée — `d819ba2`

**Objectif** : centraliser tous les réglages dans un objet validé au démarrage.

Fichier : `app/core/config.py`

Points clés :

- `pydantic-settings` lit les variables d'environnement et le fichier `.env` ;
- les types sont validés (`Literal` pour l'environnement, `Field(ge=..., le=...)` pour les bornes) ;
- des validateurs normalisent les valeurs : préfixe d'API commençant par `/`, clé d'API vide convertie en `None` ;
- un validateur de modèle vérifie la cohérence `chunk_overlap < chunk_size` ;
- `get_settings()` est mis en cache avec `lru_cache` pour n'instancier la configuration qu'une fois ;
- `ensure_directories()` crée les dossiers d'artefacts, d'uploads et le dossier de la base.

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./data/platform.db"
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)

    @model_validator(mode="after")
    def validate_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap doit être strictement inférieur à chunk_size")
        return self
```

**Leçon** : une configuration invalide doit faire échouer le démarrage, pas une requête utilisateur trois jours plus tard.

Vérification :

```bash
python -c "from app.core.config import Settings; print(Settings(_env_file=None).chunk_size)"
```

---

## 3. Application FastAPI et santé — `44b9461`

**Objectif** : exposer une API minimale, avec des sondes exploitables par un orchestrateur.

Fichiers : `app/main.py`, `app/api/router.py`, `app/api/v1/health.py`, `app/schemas/health.py`

Points clés :

- `create_app(settings)` est une **fabrique** : les tests injectent leurs propres réglages ;
- le `lifespan` ouvre le moteur SQLAlchemy, crée les tables, initialise le runtime de modèles et l'index RAG, puis libère les ressources à l'arrêt ;
- `GET /api/v1/health` renvoie nom, version et environnement ;
- `GET /api/v1/health/ready` exécute `SELECT 1` et renvoie `503` si la base est indisponible ;
- les erreurs métier sont traduites uniformément en JSON par `register_exception_handlers`.

```python
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = app.state.settings
    settings.ensure_directories()
    engine, session_factory = create_engine_and_session_factory(settings.database_url)
    app.state.engine = engine
    app.state.session_factory = session_factory
    init_db(engine)
    ...
    yield
    engine.dispose()
```

**Leçon** : distinguer *liveness* (`/health`) et *readiness* (`/health/ready`) évite de redémarrer une API saine simplement parce que sa base est momentanément indisponible.

Vérification :

```bash
uvicorn app.main:app --reload
curl http://localhost:8000/api/v1/health
curl http://localhost:8000/api/v1/health/ready
```

---

## 4. Persistance SQLAlchemy — `ff9c116`

**Objectif** : modéliser les entités du domaine avant d'écrire les services.

Fichiers : `app/core/database.py`, `app/models/*.py`

Entités :

| Entité | Rôle |
|--------|------|
| `AIModel` | métadonnées d'un modèle versionné (nom, version, tâche, statut, artefact, config) |
| `Document` | document ingéré (titre, source, statut, nombre de chunks) |
| `DocumentChunk` | passage indexable rattaché à un document |
| `EvaluationRun` | résultat d'évaluation avec métriques JSON |
| `Conversation` | fil de discussion |
| `Message` | message utilisateur ou assistant, avec citations |

Points clés :

- SQLAlchemy 2 avec `Mapped[...]` et `mapped_column(...)` ;
- `TimestampMixin` fournit `created_at` / `updated_at` en UTC ;
- les identifiants publics sont des UUID textuels, les chunks utilisent un entier auto-incrémenté ;
- les relations utilisent `cascade="all, delete-orphan"` et `ondelete="CASCADE"` ;
- SQLite est configuré avec `PRAGMA foreign_keys=ON` à chaque connexion ;
- `init_db()` crée les tables manquantes — suffisant pour un projet pédagogique, à remplacer par Alembic en production.

**Leçon** : les clés étrangères SQLite sont désactivées par défaut. Sans le `PRAGMA`, les suppressions en cascade ne fonctionnent pas.

Vérification :

```bash
python -c "from app.core.database import init_db, create_engine_and_session_factory as c; e,_=c('sqlite:///./data/test.db'); init_db(e); print('ok')"
```

---

## 5. Correction du cycle de vie des tests — `ce8a55c`

**Objectif** : corriger un piège classique de FastAPI.

Les premiers tests de base de données échouaient parce que les tables étaient créées après l'ouverture du client de test. La correction consiste à exécuter l'initialisation **dans le `lifespan`**, c'est-à-dire exactement comme en production, et à utiliser `TestClient` comme gestionnaire de contexte :

```python
with TestClient(app) as client:  # déclenche le lifespan
    ...
```

**Leçon** : tester un chemin différent de la production teste une fiction. Ici, le correctif supprime une divergence au lieu de contourner le symptôme.

---

## 6. Registre de modèles — `8e9cc08`

**Objectif** : gérer le cycle de vie des modèles sans redéploiement.

Fichiers : `app/models/ai_model.py`, `app/schemas/model.py`, `app/services/model_service.py`, `app/api/v1/models.py`

Cycle de vie :

```text
registered ──activate──▶ active ──activate(new)──▶ archived
     ▲                     │
     └──────register───────┘
```

Règles implémentées :

- un nom + une version sont uniques ;
- une seule version peut être `active` pour un nom donné ;
- activer une version archive automatiquement l'ancienne ;
- un modèle archivé ne peut plus servir d'inférence (`ConflictError`) ;
- un modèle actif ne peut pas être supprimé ;
- la liste expose `is_loaded` pour refléter l'état du cache mémoire.

```python
def ensure_usable(self, model: AIModel) -> None:
    if model.status == ModelStatus.ARCHIVED.value:
        raise ConflictError(f"Le modèle '{model.name}' version '{model.version}' est archivé.")
```

**Leçon** : un registre n'est pas un simple CRUD. Les invariants (unicité, un seul actif, archivage) sont la valeur ajoutée.

Vérification :

```bash
curl http://localhost:8000/api/v1/models
curl -X POST http://localhost:8000/api/v1/models/<uuid>/activate
```

---

## 7. Entraînement reproductible — `69a4dfa`

**Objectif** : produire un vrai modèle, avec des métriques crédibles et reproductibles.

Fichiers : `app/ml/sentiment.py`, `app/ml/data/sentiment_train.csv`, `app/ml/data/sentiment_eval.csv`

Pipeline :

1. nettoyage léger du texte français ;
2. vectorisation TF-IDF **mots + n-grammes de caractères** ;
3. régression logistique ;
4. validation croisée stratifiée ;
5. sérialisation joblib de l'artefact.

Pourquoi les n-grammes de caractères ? Ils rendent le modèle plus robuste aux fautes de frappe et aux variations morphologiques (« évaluation », « evaluer », « évaluations »).

Pourquoi une graine fixe ? Pour que deux exécutions produisent les mêmes métriques, condition indispensable pour comparer des versions.

Le corpus de démonstration contient 260 phrases ; un jeu de 40 phrases sert de référence d'évaluation. C'est petit, mais suffisant pour illustrer honnêtement la démarche — les métriques sont d'ailleurs exposées sans les surestimer.

**Leçon** : un modèle sans artefact versionné ni protocole d'évaluation n'est pas industrialisable.

Vérification :

```bash
python -c "from app.ml.sentiment import train_sentiment_classifier, DEFAULT_ARTIFACT_PATH; print(train_sentiment_classifier(DEFAULT_ARTIFACT_PATH).metrics)"
```

---

## 8. Runtime et artefacts — `267683d`

**Objectif** : charger un modèle une seule fois, le garder en mémoire et savoir l'invalider.

Fichiers : `app/ml/registry.py`, `app/services/bootstrap.py`

Points clés :

- `ModelRuntime` résout un chemin d'artefact **sous** `artifacts_dir` et refuse les traversées de répertoire ;
- le cache est protégé par un verrou : plusieurs requêtes concurrentes ne chargent pas le modèle deux fois ;
- `unload()` permet de libérer la mémoire ;
- `ensure_builtin_models()` crée les métadonnées manquantes, entraîne l'artefact s'il est absent et précharge le modèle actif ;
- l'amorçage est idempotent : redémarrer l'API ne duplique rien.

**Leçon** : le chargement paresseux (lazy loading) accélère le démarrage, mais le préchargement du modèle actif évite une première requête lente et imprévisible.

---

## 9. API d'inférence par lot — `2cc738b`

**Objectif** : servir le modèle avec un contrat stable.

Fichiers : `app/schemas/inference.py`, `app/services/inference_service.py`, `app/api/v1/inference.py`

Fonctionnement :

- le champ `model` accepte un nom, un UUID ou un nom avec version ;
- `version` permet de cibler une version précise ;
- `inputs` est validé : 1 à 256 textes, non vides, 5 000 caractères maximum chacun ;
- la réponse inclut les prédictions, la taille du lot et la latence ;
- les erreurs sont explicites : modèle introuvable (404), archivé (409), artefact manquant (503).

```json
{
  "model": "sentiment-fr",
  "inputs": ["Excellent travail.", "Résultat décevant."]
}
```

**Leçon** : une API d'inférence doit être **prévisible** : résolution déterministe du modèle, validation stricte des entrées, mesure de la latence.

---

## 10. Évaluation des performances — `b399e69`

**Objectif** : mesurer, historiser et comparer.

Fichiers : `app/services/evaluation_service.py`, `app/schemas/evaluation.py`, `app/api/v1/evaluations.py`

Calculs :

- exactitude, précision, rappel et F1 **macro** ;
- métriques par classe avec support ;
- matrice de confusion complète ;
- latence moyenne et débit (prédictions/seconde) ;
- persistance du résultat en JSON dans `EvaluationRun`.

Deux sources de données :

- `dataset: "sentiment-benchmark"` pour le jeu de référence intégré ;
- `samples: [{text, label}, ...]` pour un jeu personnalisé.

**Leçon** : l'exactitude seule est trompeuse sur des classes déséquilibrées. Le F1 macro et la matrice de confusion racontent une histoire plus utile.

Vérification :

```bash
curl -X POST http://localhost:8000/api/v1/evaluations \
  -H "Content-Type: application/json" \
  -d '{"model": "sentiment-fr", "dataset": "sentiment-benchmark"}'
```

---

## 11. Extraction et chunking — `af49f8d`

**Objectif** : transformer des fichiers hétérogènes en passages exploitables.

Fichiers : `app/services/document_processor.py`, `app/services/chunking.py`

Points clés :

- support TXT, Markdown et PDF (`pypdf`) ;
- limite de taille avant extraction ;
- normalisation des espaces et des sauts de ligne ;
- découpage **overlap-aware** : on découpe aux frontières de paragraphes, puis de phrases, et on répète une partie du contexte entre deux chunks ;
- taille et chevauchement configurables, avec validation `overlap < size`.

Pourquoi le chevauchement ? Une information coupée en deux chunks reste retrouvable si elle apparaît en entier dans au moins l'un des deux.

**Leçon** : la qualité du RAG commence avant le retrieval. Un mauvais découpage ne se rattrape pas avec un bon modèle.

---

## 12. API de documents — `4ece216`

**Objectif** : exposer l'ingestion et la consultation des chunks.

Endpoints :

- `POST /documents/text` : ingestion directe depuis du texte ;
- `POST /documents` : fichier TXT/MD/PDF en `multipart/form-data` ;
- `GET /documents` : liste paginée ;
- `GET /documents/{id}` : détail avec chunks ordonnés ;
- `DELETE /documents/{id}` : suppression en cascade.

Chaque document stocke son nombre de caractères, son nombre de chunks et son statut (`indexed`). Les erreurs 413 (fichier trop gros) et 422 (aucun texte exploitable) sont distinguées.

**Leçon** : un document ingéré doit être **inspectable**. Sans accès aux chunks, impossible de diagnostiquer une mauvaise réponse du RAG.

---

## 13. Index TF-IDF et recherche — `ee21532`

**Objectif** : retrouver les passages pertinents sans service externe.

Fichiers : `app/services/retrieval.py`, `app/schemas/rag.py`, `app/api/v1/rag.py`

Points clés :

- `TfidfVectorizer` avec mots et bigrammes, normalisation L2, `sublinear_tf` ;
- matrice creuse passages × termes, requête projetée dans le même espace ;
- score = similarité cosinus ;
- `min_score` élimine le bruit, `top_k` borne le nombre de résultats ;
- `RagIndex` calcule une **empreinte** de la base (nombre de chunks, IDs max, sommes de caractères) : si elle change, l'index est reconstruit automatiquement ;
- un verrou protège la reconstruction et la recherche concurrentes.

```python
scores = (self._matrix @ query_vector.T).toarray().ravel()
candidate_indexes = np.argsort(-scores)[: max(top_k, 0)]
```

**Leçon** : un cache sans invalidation est un bug en attente. L'empreinte rend l'index auto-cohérent après chaque ingestion.

---

## 14. Réponses RAG citées — `5eb49ba`

**Objectif** : transformer des passages retrouvés en réponse lisible et vérifiable.

Fichier : `app/services/rag.py`

Fonctionnement :

1. recherche des meilleurs passages ;
2. sélection de la phrase la plus proche de la question dans chaque passage (recouvrement de tokens hors mots vides) ;
3. troncature propre avec ellipsis ;
4. réponse construite avec des marqueurs `[1]`, `[2]`, `[3]` ;
5. si aucun passage ne dépasse le seuil : réponse honnête « Je ne trouve pas cette information dans les documents indexés. »

```text
D'après les documents indexés :
[1] Le RAG combine la recherche documentaire et la génération de texte.
[2] Il permet de citer les sources utilisées dans la réponse.
```

**Leçon** : un assistant documentaire doit savoir dire « je ne sais pas ». C'est une exigence de qualité, pas une faiblesse.

Vérification :

```bash
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Qu est-ce que le RAG ?", "max_citations": 2}'
```

---

## 15. Conversations et chat — `530d034`

**Objectif** : conserver le contexte et orchestrer le RAG dans un fil de discussion.

Fichiers : `app/models/conversation.py`, `app/schemas/conversation.py`, `app/services/conversation_service.py`, `app/api/v1/conversations.py`, `app/api/v1/chat.py`

Points clés :

- `Conversation` possède un titre, des dates de création/mise à jour et des messages ordonnés ;
- `Message` stocke le rôle, le contenu, les citations (JSON) et la latence ;
- créer un message via `/chat` sans `conversation_id` crée la conversation et génère un titre à partir du premier message ;
- un titre personnalisé n'est jamais écrasé ;
- l'historique complet renvoie les messages dans l'ordre, avec leurs citations ;
- supprimer une conversation supprime ses messages en cascade.

Détail pédagogique intéressant : le schéma `MessageRead` exige `created_at`, mais l'entité `Message` ne l'héritait pas de `TimestampMixin`. Le test a révélé l'oubli ; la correction a consisté à ajouter explicitement la colonne, pas à relâcher le schéma.

**Leçon** : les tests de contrat entre ORM et schémas Pydantic attrapent les oublis de colonnes que le typage statique ne voit pas.

---

## 16. Seed de démonstration — `444e1b7`

**Objectif** : rendre la plateforme immédiatement explorable.

Fichiers : `app/services/demo.py`, `app/cli.py`, `tests/test_demo_seed.py`

Contenu :

- cinq documents français couvrant RAG, TF-IDF, sentiment, évaluation et MLOps ;
- un service de seed **idempotent** (même titre = ignoré) ;
- option `--reset` pour repartir de zéro ;
- CLI affichant le nombre de documents ajoutés/ignorés, la taille de l'index et des questions d'exemple.

```bash
python -m app.cli seed
python -m app.cli seed --reset
```

**Leçon** : une démo reproductible vaut mieux qu'un long mode d'emploi. Le seed est aussi un excellent test d'intégration : ingestion, chunking, index et chat en une commande.

---

## 17. Authentification optionnelle — `c7aca81`

**Objectif** : protéger l'API sans compliquer le développement local.

Fichiers : `app/api/deps.py`, `app/api/router.py`, `tests/test_auth.py`

Fonctionnement :

- si `API_KEY` est vide, aucune authentification n'est exigée ;
- sinon, toutes les routes métier exigent l'en-tête `X-API-Key` ;
- les sondes `/health` et `/health/ready` restent publiques ;
- la comparaison utilise `hmac.compare_digest` pour éviter les attaques temporelles ;
- une clé absente ou invalide renvoie `401` avec `WWW-Authenticate: ApiKey` ;
- le schéma OpenAPI déclare le mécanisme de sécurité, donc Swagger propose le bouton « Authorize ».

```python
def require_api_key(
    request: Request,
    provided_key: str | None = Security(API_KEY_HEADER),
) -> None:
    expected_key = request.app.state.settings.api_key
    if not expected_key:
        return
    if provided_key is None or not hmac.compare_digest(provided_key, expected_key):
        raise UnauthorizedError("Clé d'API manquante ou invalide.")
```

**Leçon** : la sécurité doit être **optionnelle en développement et explicite en production**. Une variable d'environnement vide ne doit pas laisser croire que l'API est protégée.

---

## 18. Docker et Compose — `da6f55e`

**Objectif** : garantir un environnement identique partout.

Fichiers : `Dockerfile`, `docker-compose.yml`, `.dockerignore`

Choix :

- image `python:3.12-slim` ;
- installation de `libgomp1`, requis par SciPy/scikit-learn ;
- utilisateur système non root ;
- `HEALTHCHECK` sur `/api/v1/health` ;
- volumes nommés pour `data/` et `artifacts/` ;
- `.dockerignore` exclut `.venv`, `.git`, tests, docs, données et secrets.

```bash
docker compose up --build
curl http://localhost:8000/api/v1/health
```

**Leçon** : un conteneur sans volume perd sa base et ses modèles à chaque recréation. Les volumes nommés règlent le problème sans monter tout le dépôt.

---

## 19. Makefile — `bb4cf08`

**Objectif** : rendre les commandes courantes découvrables.

```bash
make help
make install
make run
make test
make lint
make format
make seed
make docker-up
make docker-down
```

**Leçon** : cinq commandes documentées valent mieux qu'un README de 300 lignes de commandes ad hoc.

---

## 20. Intégration continue — `eec215f`

**Objectif** : empêcher une régression d'atteindre `main`.

Fichier : `.github/workflows/ci.yml`

Deux jobs :

1. **qualité** : Python 3.12, installation des dépendances, `ruff check`, `ruff format --check`, `pytest --cov`.
2. **docker** : construction de l'image sans publication, avec cache Buildx.

Déclencheurs : chaque `push` sur `main` et chaque pull request. Une concurrence annule les exécutions obsolètes.

**Leçon** : la CI doit reproduire exactement ce que le développeur exécute localement. Ici, `make lint` et `make test` sont les mêmes commandes que dans le workflow.

Deux régressions réelles ont d'ailleurs été révélées par la CI :

1. **Données d'entraînement absentes du dépôt** : la règle `.gitignore` `data/` ignorait aussi `app/ml/data/`. Les tests passaient en local parce que les CSV existaient sur le disque, mais le dépôt ne les contenait pas. Correction : ancrer la règle sur `/data/` et versionner explicitement les jeux de données.
2. **Nom de fichier non portable** : `Path("..\secret\notes.txt").name` renvoie le nom complet sous Linux, où l'antislash n'est pas un séparateur. Correction : normaliser `\` en `/` avant d'extraire le nom. Un test couvrait déjà le cas, il ne passait simplement pas sur un autre système.

Sans CI multi-environnement, ces deux défauts seraient restés invisibles jusqu'au premier déploiement.

---

## 21. Interface web — `d4bb5f8`

**Objectif** : rendre la plateforme directement utilisable dans un navigateur, sans dépendre de Swagger.

Fichiers : `app/static/index.html`, `app/static/styles.css`, `app/static/app.js`, `app/main.py`, `tests/test_web_ui.py`, `tests/test_auth.py`

Parti pris : **pas de build Node, pas de framework**. Trois fichiers statiques suffisent :

- `index.html` décrit six onglets : Chat RAG, Recherche, Documents, Modèles, Inférence, Évaluations ;
- `styles.css` fournit un thème sombre responsive (la règle `[hidden] { display: none !important; }` évite que la classe `.btn` n'affiche un bouton pourtant masqué) ;
- `app.js` est un client `fetch` qui appelle `/api/v1`, stocke la clé API dans `localStorage` et l'envoie dans `X-API-Key`.

FastAPI expose le dossier via `StaticFiles` :

```python
from pathlib import Path
from fastapi.staticfiles import StaticFiles

STATIC_DIR = Path(__file__).resolve().parent / "static"

app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
```

Pourquoi ce choix :

- **zéro outil supplémentaire** : aucun `npm install`, aucun bundler ; le dossier `app/static/` part dans l'image Docker avec `COPY app ./app` ;
- **pas de duplication d'API** : l'interface consomme exactement les endpoints publics documentés dans Swagger ;
- **cohérent avec l'authentification** : `/ui/` est un fichier statique public, seules les routes métier exigent la clé. Si `API_KEY` est définie, l'utilisateur la saisit dans l'en-tête de la console ;
- **sécurité XSS** : le JS construit le DOM avec `document.createElement` et `textContent`, jamais avec `innerHTML` sur des données serveur.

Vérification :

```bash
pytest tests/test_web_ui.py tests/test_auth.py -q
```

Puis ouvrir <http://localhost:8000/ui/>. Les tests couvrent le rendu du HTML, le service du CSS et du JS, la redirection de `/ui` vers `/ui/`, le lien exposé par `/` et le fait que `/ui/` reste public quand une clé API est active.

**Leçon** : une interface n'a pas besoin d'un écosystème JavaScript pour être utile. Servir des fichiers statiques depuis l'API réduit les dépendances, accélère le démarrage et laisse le navigateur faire le rendu — un excellent point de départ avant, éventuellement, un framework si l'application grandit.

---

## 22. Documentation — commit courant

**Objectif** : rendre le projet utilisable et transmissible.

Fichiers : `README.md`, `docs/TUTORIAL.md`

Le README répond à « comment démarrer et utiliser l'API ? ». Ce tutoriel répond à « pourquoi le code est-il construit ainsi, et dans quel ordre ? ».

**Leçon** : la documentation fait partie de la fonctionnalité. Un projet pédagogique sans explication du raisonnement perd l'essentiel de sa valeur.

---

## 23. Et après ?

Pistes naturelles, dans l'ordre de valeur :

1. **Génération abstractive** : remplacer la réponse extractive par un LLM local (via `transformers`) ou une API, en conservant les citations comme garde-fou.
2. **Recherche hybride** : ajouter des embeddings denses et fusionner les scores avec TF-IDF (par exemple BM25 + cosinus).
3. **PostgreSQL + Alembic** : migrations versionnées et concurrence multi-utilisateurs.
4. **Observabilité** : exporter latences, taux d'absence de réponse et scores de retrieval vers Prometheus/OpenTelemetry.
5. **Interface enrichie** : édition des titres de conversation, export des réponses, gestion multi-utilisateurs, ou passage progressif à un framework front si l'application grandit.
6. **Tests de charge** : Locust ou k6 pour valider le débit d'inférence.

Chaque évolution mérite son propre commit conventionnel, ses tests et sa mise à jour de ce tutoriel.
