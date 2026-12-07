"""Authorization-scoped BM25, reciprocal rank fusion, and cross-encoder reranking."""

import re
from functools import lru_cache
from time import perf_counter

from rank_bm25 import BM25Okapi

from backend.config import Settings
from backend.database import Registry
from backend.retrieval.models import Models
from backend.retrieval.vector_store import VectorStore
from backend.schemas import RetrievedChunk, User

_WORD = re.compile(r"\w+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


def fuse(ranked_lists: list[list[str]], rank_constant: int) -> dict[str, float]:
    combined: dict[str, float] = {}
    for ranking in ranked_lists:
        for position, chunk_id in enumerate(dict.fromkeys(ranking), start=1):
            combined[chunk_id] = combined.get(chunk_id, 0.0) + 1 / (rank_constant + position)
    return dict(sorted(combined.items(), key=lambda pair: (-pair[1], pair[0])))


class HybridRetriever:
    def __init__(self, registry: Registry, vectors: VectorStore, models: Models, settings: Settings) -> None:
        self.registry = registry
        self.vectors = vectors
        self.models = models
        self.settings = settings

    @lru_cache(maxsize=12)
    def _authorized_index(self, document_ids: tuple[str, ...]):
        chunks = self.registry.chunks(document_ids)
        corpus_tokens = [tokens(chunk.text) for chunk in chunks]
        index = BM25Okapi(corpus_tokens) if any(corpus_tokens) else None
        return ({chunk.citation.chunk_id: chunk for chunk in chunks}, corpus_tokens, index)

    def search(
        self,
        user: User,
        question: str,
        document_ids: list[str],
        timings: dict[str, float],
        mode: str = "reranked",
    ) -> list[RetrievedChunk]:
        settings = self.settings
        allowed_ids = {document.document_id for document in self.registry.documents(user)}
        scope = tuple(sorted(allowed_ids.intersection(document_ids)))
        if not scope:
            return []
        self.registry.check_index_profile(self.vectors.profile)
        chunks, corpus_tokens, keyword_index = self._authorized_index(scope)
        if not chunks:
            return []

        start = perf_counter()
        vector = self.models.embed([question], query=True)[0]
        timings["query_embedding"] = (perf_counter() - start) * 1000
        start = perf_counter()
        vector_hits = self.vectors.search(vector, scope, settings.vector_top_k)
        timings["vector_search"] = (perf_counter() - start) * 1000

        if mode == "vector":
            return [chunks[key] for key in vector_hits[:settings.final_top_k] if key in chunks]

        start = perf_counter()
        terms = tokens(question)
        keyword_hits = []
        if keyword_index is not None and terms:
            scores = keyword_index.get_scores(terms)
            term_set = set(terms)
            matches = [index for index, words in enumerate(corpus_tokens) if not term_set.isdisjoint(words)]
            matches.sort(key=lambda index: (-scores[index], index))
            chunk_ids = list(chunks)
            keyword_hits = [chunk_ids[index] for index in matches[:settings.bm25_top_k]]
        timings["bm25"] = (perf_counter() - start) * 1000

        start = perf_counter()
        ranking = fuse([vector_hits, keyword_hits], settings.rrf_k)
        candidates = [
            chunks[key].model_copy(update={"score": score})
            for key, score in ranking.items()
            if key in chunks
        ][:settings.rerank_top_n]
        timings["fusion"] = (perf_counter() - start) * 1000

        if mode != "hybrid" and candidates:
            start = perf_counter()
            still_allowed = {document.document_id for document in self.registry.documents(user)}
            candidates = [chunk for chunk in candidates if chunk.citation.document_id in still_allowed]
            if candidates:
                scores = self.models.rerank(question, [chunk.text for chunk in candidates])
                candidates = [
                    chunk.model_copy(update={"score": score}) for chunk, score in zip(candidates, scores, strict=True)
                ]
                candidates.sort(key=lambda chunk: -chunk.score)
            timings["reranking"] = (perf_counter() - start) * 1000
        return candidates[:settings.final_top_k]
