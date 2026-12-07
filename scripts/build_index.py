"""Build the local application index from the original legislative Markdown."""

import argparse

from backend.config import get_settings
from backend.database import Registry
from backend.ingestion.dataset import load_corpus
from backend.ingestion.index_builder import IndexBuilder
from backend.retrieval.models import Models
from backend.retrieval.vector_store import VectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Use all document versions.")
    args = parser.parse_args()
    settings = get_settings()
    registry = Registry(settings.database_path)
    registry.initialize()
    documents = load_corpus(settings.dataset_path, full=args.full)
    builder = IndexBuilder(registry, VectorStore(settings), Models(settings), settings)
    total = 0
    for index, document in enumerate(documents, start=1):
        count = builder.ingest(document)
        total += count
        print(f"[{index}/{len(documents)}] {document.metadata.source_name}: {count} new chunks", flush=True)
    print(f"Indexed {total} new chunks across the selected {len(documents)} snapshots.")


if __name__ == "__main__":
    main()
