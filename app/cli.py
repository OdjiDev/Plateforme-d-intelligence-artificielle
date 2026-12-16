"""Interface en ligne de commande de la plateforme.

Exemples :

    python -m app.cli seed
    python -m app.cli seed --reset
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from app.core.config import get_settings
from app.core.database import create_engine_and_session_factory, init_db
from app.services.demo import DEMO_QUESTIONS, seed_demo_knowledge_base
from app.services.retrieval import RagIndex


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description="Outils d'exploitation de la plateforme d'intelligence artificielle.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed = subparsers.add_parser(
        "seed",
        help="Insérer la base documentaire de démonstration dans la base courante.",
    )
    seed.add_argument(
        "--reset",
        action="store_true",
        help="Vider la base documentaire avant l'insertion (destructif).",
    )
    return parser


def _run_seed(reset: bool) -> int:
    settings = get_settings()
    settings.ensure_directories()
    engine, session_factory = create_engine_and_session_factory(settings.database_url)
    try:
        init_db(engine)
        with session_factory() as db:
            report = seed_demo_knowledge_base(db, settings, reset=reset)
        with session_factory() as db:
            documents, chunks = RagIndex(session_factory).stats(db)
    finally:
        engine.dispose()

    if report.deleted:
        print(f"{report.deleted} document(s) supprimé(s) avant réinitialisation.")
    print(
        f"Base documentaire : {len(report.created)} document(s) ajouté(s), "
        f"{len(report.skipped)} déjà présent(s)."
    )
    print(f"Index : {documents} document(s) indexé(s), {chunks} passage(s).")
    print("Questions d'exemple :")
    for question in DEMO_QUESTIONS:
        print(f"  - {question}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "seed":
        return _run_seed(reset=args.reset)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
