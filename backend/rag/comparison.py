"""Compare complete authorized section text with evidence from each source."""

from collections import defaultdict
from difflib import unified_diff

from backend.schemas import ClauseComparison, ComparisonStatus, RetrievedChunk, SourceBlock, SourceDocument


def _sections(blocks: list[SourceBlock]) -> dict[str, str]:
    sections: dict[str, list[str]] = defaultdict(list)
    for block in blocks:
        label = block.section or (f"Page {block.page}" if block.page else "Document text")
        sections[label].append(block.text)
    return {label: "\n\n".join(texts) for label, texts in sections.items()}


def compare_sections(
    first: SourceDocument,
    second: SourceDocument,
    chunks: list[RetrievedChunk],
    clause: str | None,
) -> tuple[list[ClauseComparison], list[RetrievedChunk], int]:
    earlier = _sections(first.blocks)
    later = _sections(second.blocks)
    query = clause.casefold() if clause else None
    selected = [
        label for label in dict.fromkeys([*earlier, *later])
        if query is None or query in f"{label}\n{earlier.get(label, '')}\n{later.get(label, '')}".casefold()
    ]
    selected.sort(key=lambda label: earlier.get(label) == later.get(label))
    decisions: list[ClauseComparison] = []
    evidence: list[RetrievedChunk] = []
    for label in selected[:12]:
        a = earlier.get(label)
        b = later.get(label)
        changes = []
        if a is None or b is None:
            status = ComparisonStatus.ONLY_IN_SECOND if a is None else ComparisonStatus.ONLY_IN_FIRST
        else:
            status = ComparisonStatus.UNCHANGED
            if " ".join(a.split()) != " ".join(b.split()):
                status = ComparisonStatus.MODIFIED
                changes = list(unified_diff(a.splitlines(), b.splitlines(), "first", "second", n=1, lineterm=""))
        supporting = [
            chunk for chunk in chunks if (
                chunk.citation.section or (f"Page {chunk.citation.page}" if chunk.citation.page else "Document text")
            ) == label
        ]
        evidence.extend(supporting)
        decisions.append(ClauseComparison(
            section=label,
            status=status,
            first=a,
            second=b,
            changes=changes,
            citations=[chunk.citation for chunk in supporting],
        ))
    return decisions, evidence, len(selected)
