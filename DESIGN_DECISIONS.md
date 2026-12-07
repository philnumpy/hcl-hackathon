# Design decisions

- **VersionQA-Legal** provides historical snapshots, source attribution and held-out questions. Indexing raw Markdown gives the team control over chunk boundaries. The default subset takes the latest three snapshots from up to two versioned families in each category.
- **Recursive token-aware chunking** uses the Nomic tokenizer, starts at a 400-token budget, and splits within source headings or pages. Each passage carries the corresponding document, version, section or page, passage number and source URL.
- **Nomic embeddings** use the model's document and query prefixes and consistent normalization. **ChromaDB** persists vectors with cosine distance and accepts the document authorization scope in the query.
- **BM25** complements semantic retrieval with exact terms and clause identifiers. **Reciprocal rank fusion** combines ordinal rankings across the two scoring systems. **MiniLM** reranks the leading candidates against the question.
- **LangGraph** routes version lists and comparisons without a generation call. Ordinary and historical questions go through authorized retrieval and citation validation.
- **Version selection** uses explicit labels first. A verified approval and effective date can establish a preferred document. UK legislation snapshots carry snapshot dates, and ambiguous version choices are surfaced to the user.
- **Clause comparison** loads both complete authorized sources independently and compares matching section text, with deterministic changed lines where available. Unmatched headings require review before drawing conclusions about removal.
- **Pydantic** validates the shared schemas and model output. The backend verifies the model's selected excerpts byte-for-byte against the retrieved passage text before displaying them.
- **Latency** benefits from persisted vectors, cached local models, scoped BM25 reuse, bounded context and one generation call in the ordinary case. Stage timing is recorded for retrieval and generation.
- **Evaluation** compares vector-only, hybrid and reranked retrieval on the same sampled questions. Exact citation validity and lexical answer overlap are currently automated. Semantic grading and passage-level relevance require reviewed labels.
