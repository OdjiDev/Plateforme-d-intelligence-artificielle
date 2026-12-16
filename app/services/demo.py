"""Base documentaire de démonstration pour explorer le RAG.

Le contenu ci-dessous est volontairement autonome : aucune donnée externe,
aucune clé d'API. Il permet de tester la recherche et le chat dès l'installation.
"""

from __future__ import annotations

from dataclasses import dataclass
from textwrap import dedent

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.document import Document
from app.services.document_service import DocumentService


@dataclass(frozen=True, slots=True)
class DemoDocument:
    title: str
    content: str


@dataclass(frozen=True, slots=True)
class SeedReport:
    created: tuple[str, ...]
    skipped: tuple[str, ...]
    deleted: int

    @property
    def total(self) -> int:
        return len(self.created) + len(self.skipped)


DEMO_DOCUMENTS: tuple[DemoDocument, ...] = (
    DemoDocument(
        title="Guide du RAG (Retrieval-Augmented Generation)",
        content=dedent(
            """
            Le RAG, ou génération augmentée par la recherche, combine deux étapes :
            la recherche de passages pertinents dans une base documentaire, puis la
            rédaction d'une réponse à partir de ces passages.

            Le principe est simple. La question de l'utilisateur est transformée en
            requête, le système sélectionne les extraits les plus proches, puis le
            modèle de génération rédige une synthèse en citant ses sources. Chaque
            affirmation importante renvoie ainsi à un document identifiable.

            L'approche présente trois avantages majeurs. D'abord, la fraîcheur : il
            suffit de réindexer un document pour que la réponse en tienne compte,
            sans réentraîner le modèle. Ensuite, la traçabilité : les citations
            permettent de vérifier l'origine de chaque information. Enfin, la
            maîtrise du coût : la recherche lexicale ou vectorielle reste peu
            coûteuse comparée à un appel massif à un grand modèle de langage.

            Les limites sont tout aussi importantes. Un RAG ne répond correctement
            que si l'information existe dans le corpus. Si aucun passage ne dépasse
            le seuil de similarité, l'assistant doit l'annoncer clairement plutôt
            que d'inventer une réponse. La qualité du découpage en passages, la
            propreté du texte extrait et la pertinence de l'index sont donc
            déterminantes.
            """
        ).strip(),
    ),
    DemoDocument(
        title="Recherche documentaire TF-IDF",
        content=dedent(
            """
            La recherche TF-IDF classe les passages selon l'importance des mots
            qu'ils partagent avec la question. TF signifie fréquence du terme : un
            mot fréquent dans un passage compte davantage. IDF signifie fréquence
            inverse dans les documents : un mot présent partout, comme « le » ou
            « de », pèse moins qu'un terme rare et discriminant.

            La plateforme combine des mots isolés et des bigrammes, c'est-à-dire des
            suites de deux mots. Les bigrammes captent des expressions comme
            « recherche documentaire » ou « modèle de sentiment » que des mots
            séparés ne distingueraient pas. Les accents sont normalisés avant
            l'indexation afin que « évaluation » et « evaluation » se rejoignent.

            Chaque passage et chaque question deviennent des vecteurs normalisés.
            La similarité cosinus mesure ensuite l'angle entre ces vecteurs : plus
            la valeur est proche de un, plus le passage est proche de la question.
            Un score minimal, configurable par variable d'environnement, élimine les
            résultats trop faibles.

            Cette approche est rapide, explicable et ne nécessite aucun service
            externe. Elle reste toutefois lexicale : deux formulations qui
            n'utilisent aucun mot commun, comme « voiture » et « automobile », ne se
            rapprochent pas automatiquement. Des embeddings dense pourraient
            compléter l'index pour couvrir ce type de synonymie.
            """
        ).strip(),
    ),
    DemoDocument(
        title="Modèle de sentiment français",
        content=dedent(
            """
            Le modèle intégré sentiment-fr est un classifieur binaire entraîné sur
            un corpus de démonstration de phrases françaises. Il prédit une classe,
            positive ou négative, accompagnée d'un score de confiance.

            La chaîne de traitement enchaîne plusieurs étapes. Le texte est nettoyé,
            puis vectorisé avec TF-IDF au niveau des mots et des caractères. Les
            n-grammes de caractères rendent le modèle plus robuste aux fautes de
            frappe et aux variations de conjugaison. Une régression logistique
            produit enfin les probabilités des deux classes.

            L'entraînement est reproductible : une graine aléatoire fixe garantit
            que deux exécutions produisent les mêmes métriques. Une validation
            croisée stratifiée mesure la stabilité du modèle avant son enregistrement
            dans le registre. L'artefact sérialisé est ensuite versionné sous
            artifacts/sentiment-fr/1.0.0/model.joblib.

            Pour l'utiliser, appelez POST /api/v1/inference avec le nom du modèle.
            L'API accepte un texte ou un lot de textes et renvoie la classe prédite,
            le score associé et la latence observée. Le modèle actif est chargé une
            seule fois en mémoire puis réutilisé pour toutes les requêtes.
            """
        ).strip(),
    ),
    DemoDocument(
        title="Évaluation des modèles de machine learning",
        content=dedent(
            """
            Évaluer un modèle consiste à mesurer ses performances sur des données
            qu'il n'a pas vues pendant l'entraînement. La plateforme conserve chaque
            évaluation en base afin de comparer les versions dans le temps.

            Pour la classification, plusieurs métriques sont calculées. L'exactitude
            donne la proportion de prédictions correctes. La précision mesure la
            fiabilité des prédictions positives. Le rappel mesure la capacité à
            retrouver toutes les classes positives. Le F1 macro fait la moyenne
            harmonique de la précision et du rappel par classe, ce qui évite qu'une
            classe majoritaire écrase les autres.

            La matrice de confusion détaille les erreurs : elle indique combien de
            phrases positives ont été prédites négatives, et inversement. Une
            exactitude élevée peut cacher un déséquilibre important, d'où l'intérêt
            de lire plusieurs métriques ensemble.

            Côté exploitation, deux indicateurs complètent l'analyse. La latence
            moyenne mesure le temps de réponse par requête, tandis que le débit
            indique le nombre de prédictions traitées par seconde. Un bon modèle
            doit rester utile en production, pas seulement précis sur un jeu de
            test. Les résultats sont exposés via POST /api/v1/evaluations et
            consultables dans l'historique par modèle.
            """
        ).strip(),
    ),
    DemoDocument(
        title="Cycle de vie MLOps et industrialisation",
        content=dedent(
            """
            Le MLOps applique les bonnes pratiques du génie logiciel au cycle de
            vie des modèles : versionnement, tests automatisés, déploiement
            reproductible et surveillance en production.

            Dans la plateforme, le registre de modèles constitue la source de
            vérité. Chaque modèle possède un nom, une version, une tâche, un
            fournisseur, un chemin d'artefact et un statut. Un modèle enregistré
            peut être activé, puis archivé lorsque une nouvelle version prend le
            relais. Une seule version est active par nom de modèle.

            Les artefacts sont stockés hors du dépôt Git, dans un volume dédié.
            Cette séparation évite de versionner des fichiers binaires volumineux
            et permet de reconstruire un modèle à partir de son code
            d'entraînement. Le démarrage de l'application vérifie la présence des
            artefacts et entraîne le modèle intégré s'il manque.

            L'intégration continue exécute le lint, les tests et la vérification de
            format à chaque poussée. La conteneurisation avec Docker garantit un
            environnement identique du poste de développement à la production. Enfin,
            les métriques d'évaluation et l'historique des conversations fournissent
            les premières briques d'observabilité nécessaires pour détecter une
            dérive de qualité.
            """
        ).strip(),
    ),
)

DEMO_QUESTIONS: tuple[str, ...] = (
    "Qu'est-ce que le RAG et quels sont ses avantages ?",
    "Comment fonctionne la recherche TF-IDF ?",
    "Quelles métriques servent à évaluer un modèle ?",
)


def seed_demo_knowledge_base(
    db: Session,
    settings: Settings,
    *,
    reset: bool = False,
) -> SeedReport:
    """Insère les documents de démonstration de façon idempotente.

    Les documents déjà présents (même titre) sont ignorés. Avec ``reset=True``,
    toute la base documentaire est vidée avant l'insertion.
    """
    service = DocumentService(db, settings)
    deleted = 0

    if reset:
        documents = db.scalars(select(Document)).all()
        for document in documents:
            db.delete(document)
        db.commit()
        deleted = len(documents)

    existing_titles = set(db.scalars(select(Document.title)))
    created: list[str] = []
    skipped: list[str] = []

    for demo_document in DEMO_DOCUMENTS:
        if demo_document.title in existing_titles:
            skipped.append(demo_document.title)
            continue
        service.ingest_text(demo_document.title, demo_document.content)
        created.append(demo_document.title)

    return SeedReport(created=tuple(created), skipped=tuple(skipped), deleted=deleted)
