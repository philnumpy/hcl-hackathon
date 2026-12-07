# Policy Document Q&A Setup

Run these commands from the `hcl-hackathon` repository. The existing Windows workspace has Python 3.12, CPU PyTorch and both model caches. Its virtual environment is one directory above the repository.

```powershell
$python = '..\.venv\Scripts\python.exe'
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python scripts\download_dataset.py
$env:HF_HUB_CACHE = (Resolve-Path '..\.cache\huggingface\hub').Path
& $python download_models.py --offline
```

The existing virtual environment is missing `langchain`, `langchain-groq`, `langchain-text-splitters`, `langgraph`, and `PyJWT`. Pip resolves their dependencies without upgrading the installed packages. SQLite comes with Python.

For a fresh CPU environment, run the following from the repository. On Windows, use `py -3.12 -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python scripts/download_dataset.py
python download_models.py
```

Copy `.env.example` to `.env` if needed. Before running hosted Q&A, set `GROQ_API_KEY`, configure `GROQ_MODEL` after verifying structured output support, and set a unique `JWT_SECRET`.

## Dataset snapshot

The download script pins [VersionQA-Legal revision `6490cd7`](https://huggingface.co/datasets/VersionRAG/VersionQA-Legal/commit/6490cd770a69ddb451fed57a7cddf8ada9824f16) and saves the full revision in `data/versionqa_legal/REVISION`.

| Path in `data/versionqa_legal/` | Verified contents |
| --- | --- |
| `corpus/` | 355 Markdown snapshots across 96 document families and five legislative categories. This is the input for the project's recursive chunking. |
| `chunks/chunks.parquet` | Upstream benchmark artifact with 18,935 unique chunk IDs. Columns are `chunk_id`, `doc_type`, `category`, `document`, `version_raw`, `chunk_index`, `text`, and `file_path`. |
| `evaluation/evaluation_set.csv` | 547 rows. Columns are `type`, `question`, and `answer`. |
| `LICENSES.md`, `SOURCES.md` | Licensing and source attribution, including URLs for individual snapshots |

Build the application's retrieval chunks from `corpus/` with `RecursiveCharacterTextSplitter` from `langchain-text-splitters`. Use the embedding model's tokenizer to start with a 400-token target and 60-token overlap. Preserve Markdown headings, source URLs and snapshot dates. All 355 distinct Parquet `file_path` values resolve under `corpus/` after stripping the leading `raw/`.

The benchmark's questions and reference answers are model-generated and validated against the corpus. Keep `evaluation/` and `gold_audit/` separate from ingestion. The corpus contains historical snapshots, so verify current law directly with the original source when needed.

Git ignores downloaded data, generated results, and runtime storage.
