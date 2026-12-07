"""Run the official benchmark locally and write the measured report to disk."""

import argparse
import json
from pathlib import Path

from backend.config import PROJECT_ROOT, get_settings
from backend.database import Registry
from backend.evaluation.benchmark import load_cases, run_benchmark
from backend.rag.generation import Generator
from backend.rag.workflow import Workflow
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.models import Models
from backend.retrieval.vector_store import VectorStore
from backend.schemas import User


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--multipart-only", action="store_true", help="Evaluate only complex content questions in the sampled set."
    )
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    if not 1 <= arguments.limit <= 50:
        parser.error("--limit must be between 1 and 50")
    settings = get_settings()
    if not settings.groq_api_key or not settings.groq_api_key.get_secret_value() or not settings.groq_model:
        parser.error("Configure GROQ_API_KEY and GROQ_MODEL before evaluating answers")
    registry = Registry(settings.database_path)
    registry.initialize()
    with registry.connection() as connection:
        row = connection.execute("SELECT user_id, username, role FROM users WHERE username = 'admin'").fetchone()
    if row is None:
        parser.error("Seed the demo accounts before running the benchmark")
    user = User.model_validate(dict(row))
    retriever = HybridRetriever(registry, VectorStore(settings), Models(settings), settings)
    workflow = Workflow(registry, retriever, Generator(settings))
    cases = load_cases(settings.dataset_path / "evaluation" / "evaluation_set.csv")
    try:
        report = run_benchmark(
            workflow, user, cases, arguments.limit, arguments.seed, multipart_only=arguments.multipart_only,
        )
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    filename = "benchmark-multipart.json" if arguments.multipart_only else "benchmark.json"
    output = arguments.output or PROJECT_ROOT / "results" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(report['case_ids'])} measured cases to {output}.")


if __name__ == "__main__":
    main()
