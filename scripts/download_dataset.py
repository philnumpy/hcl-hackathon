"""Download the pinned VersionQA-Legal dataset into the project data directory."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET_ID = "VersionRAG/VersionQA-Legal"
DATASET_REVISION = "6490cd770a69ddb451fed57a7cddf8ada9824f16"
DEFAULT_DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "versionqa_legal"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DATASET_PATH)
    args = parser.parse_args()

    dataset_path = Path(
        snapshot_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=args.output,
            token=False,
        )
    )
    required_files = (
        "chunks/chunks.parquet",
        "evaluation/evaluation_set.csv",
        "LICENSES.md",
        "SOURCES.md",
    )
    missing = [name for name in required_files if not (dataset_path / name).is_file()]
    if not any((dataset_path / "corpus").rglob("*.md")):
        missing.append("corpus/*.md")
    if missing:
        parser.exit(1, f"Incomplete dataset download. Missing: {', '.join(missing)}\n")

    (dataset_path / "REVISION").write_text(f"{DATASET_REVISION}\n", encoding="utf-8")
    print(f"{DATASET_ID} at {DATASET_REVISION}\n{dataset_path.resolve()}")


if __name__ == "__main__":
    main()
