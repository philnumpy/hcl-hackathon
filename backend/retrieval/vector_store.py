"""Persistent Chroma index for document chunks."""

from hashlib import sha256
from threading import Lock

from backend.config import Settings
from backend.schemas import RetrievedChunk


class VectorStore:
    def __init__(self, settings: Settings) -> None:
        settings_key = f"recursive-v1:{settings.embedding_model}:{settings.chunk_size}:{settings.chunk_overlap}"
        self.profile = sha256(settings_key.encode()).hexdigest()
        self.path = settings.chroma_path
        self._collection = None
        self._lock = Lock()

    def collection(self):
        with self._lock:
            if self._collection is None:
                import chromadb
                from chromadb.config import Settings as ChromaSettings

                client = chromadb.PersistentClient(
                    path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False)
                )
                self._collection = client.get_or_create_collection(
                    name=f"policies_{self.profile[:16]}",
                    configuration={"hnsw": {"space": "cosine"}},
                    embedding_function=None,
                )
            return self._collection

    def store(self, chunks: list[RetrievedChunk], vectors: list[list[float]]) -> None:
        self.collection().upsert(
            ids=[chunk.citation.chunk_id for chunk in chunks],
            embeddings=vectors,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {"document_id": chunk.citation.document_id, "passage": chunk.citation.passage}
                for chunk in chunks
            ],
        )

    def search(self, vector: list[float], document_ids: tuple[str, ...], limit: int) -> list[str]:
        if not document_ids:
            return []
        matches = self.collection().query(
            query_embeddings=[vector],
            where={"document_id": {"$in": list(document_ids)}},
            n_results=limit,
            include=[],
        )
        return matches["ids"][0]
