# Architecture

```mermaid
flowchart LR
    Raw["VersionQA-Legal Markdown"] --> Parse["Document extraction"]
    Upload["Authorized uploads"] --> Parse
    Parse --> Split["Recursive token-aware chunking"]
    Split --> Registry["SQLite registry and passages"]
    Split --> Chroma["Nomic embeddings in ChromaDB"]
    User["Streamlit"] --> API["FastAPI and signed sessions"]
    API --> Access["Authorized documents and versions"]
    Registry --> Access
    Access --> Vector["Filtered vector search"]
    Access --> Keyword["Scoped BM25"]
    Chroma --> Vector
    Vector --> Rank["Rank fusion and cross-encoder"]
    Keyword --> Rank
    Rank --> Generate["ChatGroq excerpt selection"]
    Generate --> Validate["Exact citation validation"]
    Access --> Compare["Deterministic section comparison"]
    Validate --> Audit["SQLite audit and feedback"]
    Compare --> Audit
    Benchmark["Held-out benchmark"] --> API
```

## Data boundaries

- SQLite stores user identities, password hashes, sessions, document categories, per-role overrides, source passages, and audit records.
- The backend derives document scope from the authenticated identity. Chroma receives a document ID filter. BM25 ranks only passages from that scope. Cached lexical indexes are keyed by the exact authorized document IDs.
- Chroma and SQLite use deterministic chunk identities. Document visibility starts when the SQLite transaction commits, and an interrupted ingestion can upsert the same vector IDs on retry.
- Source previews and downloads resolve document IDs in the registry before serving extracted text. The browser supplies a signed bearer credential for protected API calls. A download returns extracted text with a fixed filename.
- Hosted generation receives only the selected evidence. The answer displays verbatim excerpts checked against retrieved text, with source metadata attached by the backend.
- The five demonstration roles assign application permissions over public legislation. Keep the local store and demo account passwords private. The intended deployment is a single local backend process.
