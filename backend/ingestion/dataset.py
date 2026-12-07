"""Read complete VersionQA-Legal sources and choose the development corpus."""

from collections import defaultdict
from pathlib import Path

from backend.ingestion.documents import read_snapshot
from backend.schemas import Category, SourceDocument


def load_corpus(dataset_path: Path, full: bool = False) -> list[SourceDocument]:
    root = dataset_path / "corpus"
    revision_path = dataset_path / "REVISION"
    if not root.is_dir() or not revision_path.is_file():
        raise ValueError("Download the pinned VersionQA-Legal snapshot before building the index")
    revision = revision_path.read_text(encoding="utf-8").strip()
    paths = sorted(root.glob("*/*/*.md"))
    if not paths:
        raise ValueError("The snapshot contains no legislative Markdown files")
    if full:
        return [read_snapshot(path, root, revision) for path in paths]

    families: dict[Path, list[Path]] = defaultdict(list)
    for path in paths:
        families[path.parent].append(path)

    selected: list[Path] = []
    for category in Category:
        candidates = [
            versions for family, versions in families.items()
            if family.parent.name == category and len(versions) >= 2
        ]
        candidates.sort(key=lambda versions: (-min(len(versions), 3), versions[0]))
        for versions in candidates[:2]:
            selected += versions[-3:]
    return [read_snapshot(path, root, revision) for path in selected]
