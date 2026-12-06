# HCL Hackathon: notes for Claude Code

Team repo for a one-day hackathon. **The problem statement is not known yet**; the skeleton below is ready for an
LLM + retrieval + structured-data app. Read `SETUP_STEPS.md` (environment) and `GITHUB_STEPS.md` (team workflow).
`TEAM_GUIDE.md` will be added later.

## Layout
- `app/` FastAPI backend · `ui/` Streamlit (+ Plotly) front end · `db/` SQLAlchemy / Postgres (Neon) code
- `eval/` evaluation · `tests/` pytest · `scripts/` one-off utilities · `data/` local data, **gitignored** (only `.gitkeep` is tracked)
- `download_models.py` downloads and times the local models (run once per laptop, with internet)

## Rules
- **LLM: Groq only**, through the official `groq` SDK; use `instructor` + Pydantic for structured outputs.
  Default model: `GROQ_MODEL` from `.env` (`openai/gpt-oss-20b`). Don't add OpenAI, Anthropic, Ollama or other providers.
  Wrap calls in `tenacity` retries (Groq returns 429 on rate limits); use `diskcache` to cache LLM responses during development.
- **Config from `.env`** via `pydantic-settings` / `python-dotenv`: `GROQ_API_KEY`, `GROQ_MODEL`, `DEVICE`, `DATABASE_URL`.
  `.env` is gitignored and must never be committed, printed or logged. New settings go in `.env.example` too (without values).
- **Pinned versions**: `requirements.txt` pins everything; don't upgrade or add packages without telling the team.
  The RTX 4060 laptop installs the CUDA build of torch separately: never make pip replace it.
- **Windows**: Python 3.11, Command Prompt commands in docs (`.venv\Scripts\activate.bat`), use `pathlib` for file paths.

## Retrieval stack (fixed by `download_models.py`)
- Embeddings: `nomic-ai/nomic-embed-text-v1.5` (sentence-transformers). **Nomic needs prefixes**: `"search_document: "` on
  every indexed chunk, `"search_query: "` on every query. Without them retrieval quality silently drops.
- Slow CPUs: `nomic-ai/nomic-embed-text-v1.5-Q` via FastEmbed (same prefixes), cache `~/.cache/fastembed`.
- Reranker: `Alibaba-NLP/gte-reranker-modernbert-base` (`CrossEncoder`), plain text, **no** Nomic prefixes.
- Vector store `chromadb`, keyword search `rank-bm25`; documents via `pymupdf` (keep page numbers), `python-docx`,
  `openpyxl`; OCR for scanned pages with `rapidocr`; fuzzy matching of names/IDs with `rapidfuzz`.
- SQL from the LLM must be parsed and guarded with `sqlglot`: SELECT only, table allowlist.
- At the venue set `HF_HUB_OFFLINE=1` so nothing waits on Wi-Fi.

## Git workflow
- One branch per task: `<name>/<task>`, small commits, push, open a PR to `main`; the lead merges. Don't commit to `main` directly.
- Run `git status` before `git add .` and make sure `.env` is not listed.
- A Groq key starts with `gsk_`; `git grep -n "gsk_"` must print nothing before any push or submission.

## Commands
- Lint: `ruff check .` · Format: `ruff format .` · Tests: `pytest`
