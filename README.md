# Policy Document Q&A and Compliance Evidence Assistant

Search historical UK legislation, compare document versions, and inspect the passages behind each answer. The assistant uses the original VersionQA-Legal Markdown and creates its own recursive chunks. Benchmark questions stay in the evaluation workflow.

## Repository layout

| Location | Purpose |
| --- | --- |
| `backend/main.py`, `backend/api/`, `backend/services/` | FastAPI entry point, HTTP routes, and service initialization |
| `backend/ingestion/`, `backend/retrieval/`, `backend/rag/` | Document processing, search, and answer workflow |
| `backend/evaluation/` | Benchmark logic shared by the API and CLI |
| `frontend/app.py`, `frontend/views/` | Streamlit entry point, navigation, and views |
| `scripts/`, `tests/` | Setup and benchmark commands, and automated checks |
| `data/`, `storage/`, `results/` | Local dataset, runtime storage, and generated reports |

## Local setup

Open this repository, `D:\HCL_hackathon\hcl-hackathon`, as your working directory. [SETUP_STEPS.md](SETUP_STEPS.md) contains dependency installation, Linux setup, and dataset download instructions.

Configure the repository's ignored `.env` with `JWT_SECRET`, `GROQ_API_KEY`, and `GROQ_MODEL`. Use a random secret of at least 32 bytes for JWT signing. Groq lists `openai/gpt-oss-20b` as a model that supports structured output. [Groq structured output documentation](https://console.groq.com/docs/structured-outputs#supported-models)

From PowerShell in the existing workspace:

```powershell
$python = '..\.venv\Scripts\python.exe'
& $python -m scripts.initialize_database
& $python -m scripts.build_index
```

The initializer displays generated passwords for newly created demo accounts. The default index uses up to 30 complete snapshots across five categories. Add `--full` to the index command for the full corpus. Stop the API during command-line indexing so a single process owns the local Chroma directory.

Start the backend and frontend in separate terminals:

```powershell
& ..\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
& ..\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1
```

On Linux, use the same modules with the activated environment's `python`. The Swagger API is at `http://127.0.0.1:8000/docs` and Streamlit is at `http://127.0.0.1:8501`.

## Evaluation

Use the administrator's Evaluation Dashboard or run `python -m scripts.run_evaluation --seed 42 --limit 30`. The CLI writes the measured report to `results/benchmark.json`. The official CSV contains generated reference answers and has no gold passage IDs. Precision@K, Recall@K and MRR therefore appear as N/A. Token overlap is a lexical baseline for reviewing answer similarity.

For a focused multi-part run, use `python -m scripts.run_evaluation --seed 42 --limit 30 --multipart-only` or select the matching checkbox in the dashboard. The runner samples the same 30 questions, then evaluates the official Content Retrieval Complex cases across all three modes. The CLI saves this report to `results/benchmark-multipart.json`.

The first automated checks live in `tests/test_foundation.py`. Run them later with `python -m pytest` after installing the pinned requirements.

[Architecture and access controls](ARCHITECTURE.md) · [Design decisions](DESIGN_DECISIONS.md) · [Validation status](REPORT.md)
