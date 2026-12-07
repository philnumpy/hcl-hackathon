# Implementation and validation status

The repository contains the dataset download and local model setup scripts, a SQLite-backed FastAPI backend, Streamlit views, an index builder, a benchmark runner, and the initial automated tests.

The data preparation phase confirmed 355 Markdown snapshots across 96 families, 18,935 upstream chunks, and 547 official benchmark questions. The application indexes recursively split Markdown from the pinned corpus. The upstream chunk table remains available for benchmark reference.

The new application code, indexing process, and tests await their first execution. No benchmark scores, end-to-end test results, or application latency measurements are available yet. Use the generated benchmark report to record measured results after the environment is configured.

Development-mode benchmark coverage depends on questions that can be matched to indexed document versions. The released benchmark lacks passage-level labels, so retrieval precision and recall require a separately verified evidence subset. The current answer-overlap score measures shared tokens. Review semantic correctness, version choice, abstention and access-control outcomes separately during validation.
