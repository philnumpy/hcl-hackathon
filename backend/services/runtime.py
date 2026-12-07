"""Initialize the shared services used by a single backend process."""

from dataclasses import dataclass
from threading import Lock

from backend.auth import AuthService
from backend.config import Settings
from backend.database import Registry
from backend.ingestion.index_builder import IndexBuilder
from backend.rag.generation import Generator
from backend.rag.workflow import Workflow
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.models import Models
from backend.retrieval.vector_store import VectorStore


@dataclass
class Services:
    settings: Settings
    registry: Registry
    auth: AuthService
    index: IndexBuilder
    workflow: Workflow
    evaluations: dict[str, tuple[frozenset[str], dict]]
    evaluation_lock: Lock


def create_services(settings: Settings) -> Services:
    registry = Registry(settings.database_path)
    registry.initialize()
    vectors = VectorStore(settings)
    models = Models(settings)
    retriever = HybridRetriever(registry, vectors, models, settings)
    return Services(
        settings,
        registry,
        AuthService(registry, settings),
        IndexBuilder(registry, vectors, models, settings),
        Workflow(registry, retriever, Generator(settings)),
        {},
        Lock(),
    )
