"""Compare complete authorized section text with evidence from each source."""

import re
from collections import defaultdict
from difflib import unified_diff

from backend.schemas import ClauseComparison, ComparisonStatus, RetrievedChunk, SourceBlock, SourceDocument

_FOOTNOTE_LINK = re.compile(r"\[[A-Z]?\d+\]\(#[^)]*\)")
_MARKUP = re.compile(r"[\s\[\]*#]+")


def heading_key(label: str) -> str:
    """A section heading without footnote links, brackets, Markdown marks or spacing.

    An amendment often adds a footnote link to a heading ("33[F1](#...)Other definitions"); the
    section is still the same one and must be compared, not reported as removed and added."""
    return _MARKUP.sub("", _FOOTNOTE_LINK.sub("", label)).casefold()


def _align(earlier: dict[str, str], later: dict[str, str]) -> dict[str, str]:
    """Rename the later document's sections to the earlier document's labels for the same section.

    First by the full heading path; then, for sections still unmatched, by their own heading when
    it is unique in both documents (a parent heading such as "Appeals against Revenue decisions on
    tax" may be renamed "Reviews and appeals" while "Right of appeal" stays the same section)."""
    by_path = {heading_key(label): label for label in earlier}
    renamed = {label: by_path.get(heading_key(label)) for label in later}
    matched = {target for target in renamed.values() if target}
    leaf = lambda label: heading_key(label.rsplit(" / ", 1)[-1])  # noqa: E731
    spare = defaultdict(list)
    for label in earlier:
        if label not in matched:
            spare[leaf(label)].append(label)
    unmatched = defaultdict(list)
    for label, target in renamed.items():
        if target is None:
            unmatched[leaf(label)].append(label)
    for key, labels in unmatched.items():
        if len(labels) == 1 and len(spare.get(key, [])) == 1:
            renamed[labels[0]] = spare[key][0]
    return {renamed[label] or label: text for label, text in later.items()}


def section_texts(document: SourceDocument) -> dict[str, str]:
    return _sections(document.blocks)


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
    sections: list[str] | None = None,
) -> tuple[list[ClauseComparison], list[RetrievedChunk], int]:
    earlier = _sections(first.blocks)
    later = _align(earlier, _sections(second.blocks))
    wanted = None if sections is None else {heading_key(label) for label in sections}
    query = clause.casefold() if clause else None
    selected = [
        label for label in dict.fromkeys([*earlier, *later])
        if (wanted is None or heading_key(label) in wanted) and (
            query is None or query in f"{label}\n{earlier.get(label, '')}\n{later.get(label, '')}".casefold()
        )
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
            chunk for chunk in chunks if heading_key(
                chunk.citation.section or (f"Page {chunk.citation.page}" if chunk.citation.page else "Document text")
            ) == heading_key(label)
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
