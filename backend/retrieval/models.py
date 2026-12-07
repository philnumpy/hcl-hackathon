"""Lazy CPU embedding and reranking with the project's Hugging Face model cache."""

import os
from threading import RLock

import numpy as np
from huggingface_hub import snapshot_download

from backend.config import PROJECT_ROOT, Settings


class Models:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = RLock()
        self._embedder = None
        self._reranker = None

    def _snapshot(self, model_id: str) -> str:
        workspace_cache = PROJECT_ROOT.parent / ".cache" / "huggingface" / "hub"
        cache = os.environ.get("HF_HUB_CACHE")
        if cache is None and workspace_cache.is_dir():
            cache = str(workspace_cache)
        options = {
            "cache_dir": cache,
            "allow_patterns": ["*.json", "*.txt", "model.safetensors"],
            "token": False,
        }
        try:
            return snapshot_download(model_id, local_files_only=True, **options)
        except FileNotFoundError:
            if self.settings.model_offline:
                raise
        return snapshot_download(model_id, **options)

    def embedder(self):
        with self._lock:
            if self._embedder is None:
                from sentence_transformers import SentenceTransformer

                self._embedder = SentenceTransformer(
                    self._snapshot(self.settings.embedding_model),
                    device=self.settings.device,
                    trust_remote_code=False,
                    local_files_only=True,
                )
            return self._embedder

    def embed(self, texts: list[str], *, query: bool = False) -> list[list[float]]:
        prefix = "search_query: " if query else "search_document: "
        with self._lock:
            model = self.embedder()
            vectors = model.encode(
                [prefix + text for text in texts],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        if vectors.shape != (len(texts), 768) or not np.isfinite(vectors).all():
            raise ValueError("Unexpected Nomic embedding shape or values")
        return vectors.tolist()

    def rerank(self, question: str, texts: list[str]) -> list[float]:
        with self._lock:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(
                    self._snapshot(self.settings.reranker_model),
                    device=self.settings.device,
                    trust_remote_code=False,
                    local_files_only=True,
                )
            scores = self._reranker.predict([(question, text) for text in texts], show_progress_bar=False)
        if not np.isfinite(scores).all():
            raise ValueError("Reranker returned a non-finite score")
        return [float(score) for score in scores]
