"""Plan focused searches for the separate parts of a content question."""

import re
from dataclasses import dataclass
from itertools import zip_longest

from backend.schemas import RetrievedChunk

_QUESTION_START = r"(?:what|which|who|whom|when|where|why|how|(?:under|in|for|to)\s+(?:what|which|whom))"
_COMMAND_START = r"(?:identify|list|describe|explain|state|specify|give|name|outline)"
_ASK_START = rf"(?:{_QUESTION_START}|{_COMMAND_START})\b"
_LIST_MARKER = r"(?:\d+[.)]|[-*])\s+"
_PART_BOUNDARY = re.compile(
    rf"[,;]?\s+and\s+(?:also\s+)?(?={_QUESTION_START}\b)"
    rf"|[?;.]\s+(?:and\s+)?(?:{_LIST_MARKER})?(?={_ASK_START})"
    rf"|\n\s*{_LIST_MARKER}(?={_ASK_START})",
    re.I,
)
_FIRST_LIST_MARKER = re.compile(rf"^{_LIST_MARKER}(?={_ASK_START})", re.I)
_ASK = re.compile(rf"\b{_ASK_START}", re.I)
_LEADING_CONTEXT = re.compile(rf"^(.+?),\s*(?={_QUESTION_START}\b)", re.I)
_PROVISION = re.compile(
    r"\b(?P<kind>sections?|paragraphs?)\s+(?P<number>\d+[A-Z]*(?:\([A-Z0-9]+\))*)(?!\w)", re.I
)
_PROVISION_PAIR = re.compile(
    r"\b(?P<kind>sections|paragraphs)\s+(?P<first>\d+[A-Z]*(?:\([A-Z0-9]+\))*)"
    r"\s+(?:and|or|versus|vs\.?)\s+(?P<second>\d+[A-Z]*(?:\([A-Z0-9]+\))*)(?!\w)", re.I
)
_RELATION = re.compile(r"\b(?:and|between|compare|comparison|contrast|differ\w*|versus|vs)\b", re.I)
_CONTRAST = re.compile(r"\b(?:compare|comparison|contrast|differ\w*|versus|vs)\b", re.I)
_VERSION_WORDS = re.compile(r"\b(?:versions?|snapshots?)\b", re.I)


@dataclass(frozen=True)
class QuestionPart:
    label: str
    search_query: str


def question_parts(question: str) -> list[QuestionPart]:
    """Identify explicit follow-ups or separate provisions to search within one question."""
    # A bounded split keeps local retrieval work predictable for long input. The last
    # part keeps any remaining wording, and answer generation sees the whole question.
    request = _FIRST_LIST_MARKER.sub("", question)
    fragments = [fragment.strip(" ,;") for fragment in _PART_BOUNDARY.split(request, maxsplit=4)]
    if len(fragments) > 1 and _ASK.search(fragments[0]):
        shared = _LEADING_CONTEXT.match(fragments[0])
        context = shared[1] if shared else fragments[0]
        return [
            QuestionPart(fragment, fragment if index == 0 else f"{fragment}\nContext: {context}")
            for index, fragment in enumerate(fragments)
        ]

    if not _RELATION.search(question):
        return []
    references = [
        (match.start(), match["kind"].lower().rstrip("s"), match["number"].upper())
        for match in _PROVISION.finditer(question)
    ]
    references.extend(
        (match.start("second"), match["kind"].lower().rstrip("s"), match["second"].upper())
        for match in _PROVISION_PAIR.finditer(question)
    )
    labels = list(dict.fromkeys(f"{kind} {number}" for _, kind, number in sorted(references)))
    if len(labels) < 2:
        return []
    context = _PROVISION.sub("", _PROVISION_PAIR.sub("", question))
    if len(labels) > 5:
        labels = [*labels[:4], ", ".join(labels[4:])]
    return [QuestionPart(label, f"{label}\n{context}") for label in labels]


def compares_provisions(question: str, parts: list[QuestionPart]) -> bool:
    """Identify a content comparison that can run within one authorized snapshot scope."""
    return bool(parts and _CONTRAST.search(question) and not _VERSION_WORDS.search(question))


def merge_evidence(rankings: list[list[RetrievedChunk]], limit: int) -> list[RetrievedChunk]:
    """Take the best unseen passage for each part before taking lower-ranked passages."""
    selected: dict[str, RetrievedChunk] = {}
    for rank in zip_longest(*rankings):
        for chunk in rank:
            if chunk is None or chunk.citation.chunk_id in selected:
                continue
            selected[chunk.citation.chunk_id] = chunk
            if len(selected) == limit:
                return list(selected.values())
    return list(selected.values())
