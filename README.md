# Policy Document Q&A and Compliance Evidence Assistant

Ask questions about policy documents and get answers backed by verified quotes from the source. The demo corpus is historical UK legislation from [VersionQA-Legal](https://huggingface.co/datasets/VersionRAG/VersionQA-Legal): 355 dated snapshots of 96 documents across five Acts.

## What it does

- **Grounded answers**: a short answer followed by verbatim quotes, each checked against the retrieved text and cited with its document, version and section.
- **Version awareness**: uses the latest eligible version, or the exact date or version the question asks about.
- **Version comparison**: section-by-section differences between two versions, computed without the LLM.
- **No-answer handling**: abstains when evidence is missing and asks when the version is ambiguous.
- **Access control**: five roles; restricted documents never reach search results, answers or the audit log.
- **Audit and feedback**: every answer is logged with its evidence; users and reviewers add feedback.
- **Evaluation**: compares vector, hybrid and reranked retrieval on the dataset's benchmark questions.

## Stack

FastAPI · Streamlit · Groq (`openai/gpt-oss-20b`) through LangChain and LangGraph · Nomic embeddings · ChromaDB · BM25 · SQLite

## Quick start

Python 3.11 or 3.12. From the repository root, with a virtual environment active (on an NVIDIA GPU, install the CUDA build of PyTorch first, see [SETUP_STEPS.md](SETUP_STEPS.md)):

```bat
pip install -r requirements.txt
copy .env.example .env
python scripts\download_dataset.py
python download_models.py
python -m scripts.initialize_database
python -m scripts.build_index --full
```

In `.env`, set `GROQ_API_KEY`, `GROQ_MODEL` and a random `JWT_SECRET` of at least 32 characters. `initialize_database` prints the demo account passwords once. Then start the API and the UI in two terminals:

```bat
python -m uvicorn backend.main:app --port 8000
python -m streamlit run frontend\app.py
```

The UI opens at http://127.0.0.1:8501 and the API docs at http://127.0.0.1:8000/docs. Run the tests with `python -m pytest`.

## Repository layout

- `backend/`: API, ingestion, retrieval (`retrieval/`), answer workflow (`rag/`) and evaluation
- `frontend/`: Streamlit app
- `scripts/`: dataset download, database setup, indexing and evaluation commands
- `tests/`: automated tests

[Setup](SETUP_STEPS.md) · [Architecture](ARCHITECTURE.md) · [Design decisions](DESIGN_DECISIONS.md) · [Validation status](REPORT.md)
