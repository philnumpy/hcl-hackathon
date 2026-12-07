# HCL Hackathon: notes for Claude Code

Team repo for the Policy Document Q&A and Compliance Evidence Assistant. Read `README.md` for the current layout
and launch commands, `SETUP_STEPS.md` for environment setup, and `GITHUB_STEPS.md` for the team workflow.

## Layout
- `backend/main.py` starts FastAPI, `backend/api/` defines routes, and `backend/services/` initializes the app's services.
- `backend/database.py` manages SQLite. `backend/evaluation/` holds the benchmark used by the API and CLI.
- `frontend/app.py` starts Streamlit and `frontend/views/` contains page views.
- `tests/` contains pytest tests. `scripts/` contains setup, indexing, and benchmark commands.
- Git ignores generated content in `data/`, `storage/`, and `results/`. `download_models.py` caches and checks the required models.

## Rules
- **LLM: Groq** through LangChain's `ChatGroq`, with Pydantic validation for structured output.
  Configure the model via `GROQ_MODEL` in `.env`.
- **Config from `.env`** via `pydantic-settings` / `python-dotenv`. See `.env.example` for the supported settings.
  `.env` is gitignored and must never be committed, printed or logged. New settings go in `.env.example` too (without values).
- **Pinned versions**: `requirements.txt` pins everything; don't upgrade or add packages without telling the team.
  The RTX 4060 laptop installs the CUDA build of torch separately: never make pip replace it.
- **Windows**: Python 3.12 with the setup commands in `SETUP_STEPS.md`. Use `pathlib` for file paths.

## Retrieval stack (fixed by `download_models.py`)
- Embeddings: `nomic-ai/nomic-embed-text-v1.5` (sentence-transformers). **Nomic needs prefixes**: `"search_document: "` on
  every indexed chunk, `"search_query: "` on every query. Without them retrieval quality silently drops.
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (`CrossEncoder`) takes plain text.
- ChromaDB stores vectors, BM25 ranks authorized passages by keywords, and recursive chunking uses the embedding model's tokenizer.
- At the venue set `HF_HUB_OFFLINE=1` so nothing waits on Wi-Fi.

## Git workflow
- One branch per task: `<name>/<task>`, small commits, push, open a PR to `main`; the lead merges. Don't commit to `main` directly.
- Run `git status` before `git add .` and make sure `.env` is not listed.
- A Groq key starts with `gsk_`; `git grep -n "gsk_"` must print nothing before any push or submission.

## Commands
- Lint: `ruff check .` · Format: `ruff format .` · Tests: `pytest`
