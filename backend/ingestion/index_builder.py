"""Register complete documents and their persistent Nomic embeddings."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import Settings
from backend.database import Registry
from backend.ingestion.chunking import split_document
from backend.retrieval.models import Models
from backend.retrieval.vector_store import VectorStore
from backend.schemas import SourceDocument


class IndexBuilder:
    def __init__(self, registry: Registry, vectors: VectorStore, models: Models, settings: Settings) -> None:
        self.registry = registry
        self.vectors = vectors
        self.models = models
        self.settings = settings

    def ingest(self, document: SourceDocument) -> int:
        metadata = document.metadata
        with self.registry.connection() as connection:
            # Serialize writes so competing ingestions cannot publish partial records.
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT profile FROM index_settings WHERE id = 1").fetchone()
            if row and row["profile"] != self.vectors.profile:
                raise ValueError("This registry was initialized with different chunking or embedding settings")
            present = connection.execute(
                "SELECT 1 FROM documents WHERE document_id = ?", (metadata.document_id,)
            ).fetchone()
            if present:
                return 0

            tokenizer = self.models.embedder().tokenizer
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                length_function=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
                separators=["\n\n", "\n", ". ", " ", ""],
            )
            chunks = split_document(document, splitter)
            if not chunks:
                raise ValueError("Document chunking produced no text")

            # Chroma orphans from an interrupted write stay invisible until SQLite commits.
            # Retrying upserts the same deterministic vector IDs.
            for offset in range(0, len(chunks), 32):
                batch = chunks[offset:offset + 32]
                self.vectors.store(batch, self.models.embed([chunk.text for chunk in batch]))

            connection.execute(
                "INSERT OR IGNORE INTO index_settings (id, profile) VALUES (1, ?)", (self.vectors.profile,)
            )
            connection.execute(
                "INSERT INTO documents (document_id, policy_id, category, metadata_json, source_json)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    metadata.document_id, metadata.policy_id, metadata.category,
                    metadata.model_dump_json(), document.model_dump_json(),
                ),
            )
            connection.executemany(
                "INSERT INTO chunks (chunk_id, document_id, passage, payload) VALUES (?, ?, ?, ?)",
                [
                    (chunk.citation.chunk_id, metadata.document_id, chunk.citation.passage, chunk.model_dump_json())
                    for chunk in chunks
                ],
            )
        return len(chunks)
