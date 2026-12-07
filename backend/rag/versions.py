"""Resolve authorized policy families, exact versions and snapshot defaults."""

import re
from collections import defaultdict
from datetime import date

from backend.schemas import Category, DocumentMetadata, QueryIntent, QueryRequest

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MONTHS = {
    name.casefold(): number for number, name in enumerate(
        "January February March April May June July August September October November December".split(), start=1
    )
}
_WRITTEN_DATE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + "|".join(_MONTHS) + r")\s+(\d{4})\b", re.I
)
_COMPARE = re.compile(r"\b(compare|comparison|differ(?:ence|ent)|what changed|changes between)\b", re.I)
_LIST = re.compile(r"\b(list|show|which|what)\b.*\b(versions|snapshots)\b", re.I)
_NEWEST = re.compile(r"\b(latest|newest|most recent)\s+(?:available\s+)?(?:version|snapshot)\b", re.I)
_OLDEST = re.compile(r"\b(oldest|earliest|first)\s+(?:available\s+)?(?:version|snapshot)\b", re.I)
_HISTORICAL = re.compile(r"\b(as of|in force on|as at|historical|at the time)\b", re.I)
_LEGISLATION_NAMES = {
    category: category.value.replace("_", " ") for category in Category
} | {Category.INCOME_TAX: "income tax earnings and pensions act 2003"}


def normalize_title(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def snapshot_dates(question: str) -> list[str]:
    values = [(match.start(), match[0]) for match in _DATE.finditer(question)]
    for match in _WRITTEN_DATE.finditer(question):
        try:
            value = date(int(match[3]), _MONTHS[match[2].casefold()], int(match[1]))
        except ValueError:
            continue
        values.append((match.start(), value.isoformat()))
    return list(dict.fromkeys(value for _, value in sorted(values)))


def classify(request: QueryRequest) -> QueryIntent:
    if _COMPARE.search(request.question):
        return QueryIntent.COMPARE
    if _LIST.search(request.question) or _NEWEST.search(request.question) or _OLDEST.search(request.question):
        return QueryIntent.LIST_VERSIONS
    if request.version or snapshot_dates(request.question) or _HISTORICAL.search(request.question):
        return QueryIntent.HISTORICAL
    return QueryIntent.QUESTION


def _policy_scope(request: QueryRequest, documents: list[DocumentMetadata]) -> list[DocumentMetadata]:
    if request.policy_id:
        return [document for document in documents if document.policy_id == request.policy_id]
    query = f" {normalize_title(request.question)} "
    exact_titles = [document for document in documents if f" {normalize_title(document.title)} " in query]
    if exact_titles:
        return exact_titles
    mentioned = {category for category, name in _LEGISLATION_NAMES.items() if f" {name} " in query}
    return [document for document in documents if document.category in mentioned] if mentioned else documents


def resolve(
    request: QueryRequest, intent: QueryIntent, documents: list[DocumentMetadata]
) -> tuple[list[DocumentMetadata], str]:
    scope = _policy_scope(request, documents)
    if intent is QueryIntent.LIST_VERSIONS:
        scope.sort(key=lambda item: (item.policy_id, item.version.snapshot_date or date.min))
        newest = bool(_NEWEST.search(request.question))
        oldest = bool(_OLDEST.search(request.question))
        if newest != oldest:
            chosen: dict[str, DocumentMetadata] = {}
            for item in scope:
                if item.version.snapshot_date and (newest or item.policy_id not in chosen):
                    chosen[item.policy_id] = item
            qualifier = "Latest" if newest else "Earliest"
            return list(chosen.values()), f"{qualifier} authorized snapshots in the local index."
        return scope, "Available authorized versions and dataset snapshots."
    if not scope:
        return [], "No authorized sources match the requested policy."

    dates = snapshot_dates(request.question)
    if len(dates) > 1 and not request.version:
        return [], "Choose one snapshot date, or select both documents in Policy Comparison."
    requested_version = request.version or (dates[0] if dates else None)
    if requested_version:
        matches = [document for document in scope if document.version.label == requested_version]
        if len({document.policy_id for document in matches}) != len(matches):
            return [], "Multiple authorized records share that version label. Choose a document."
        return matches, (
            "Matched the explicitly requested version. Dataset dates identify snapshots."
            if matches else "No authorized source has that exact version label."
        )
    if intent is QueryIntent.HISTORICAL:
        return [], "Provide the version label or an exact snapshot date in YYYY-MM-DD format."

    families: dict[str, list[DocumentMetadata]] = defaultdict(list)
    for document in scope:
        families[document.policy_id].append(document)

    result = []
    selected_snapshot = False
    for family in families.values():
        approved = [
            document for document in family
            if document.version.approval_status == "approved"
            and document.version.effective_date is not None
            and document.version.effective_date <= date.today()
        ]
        dated = [document for document in family if document.version.snapshot_date]
        if approved:
            latest = max(document.version.effective_date for document in approved)
            candidates = [document for document in approved if document.version.effective_date == latest]
        elif dated:
            latest = max(document.version.snapshot_date for document in dated)
            candidates = [document for document in dated if document.version.snapshot_date == latest]
            selected_snapshot = True
        else:
            candidates = family
            selected_snapshot = True
        if len(candidates) == 1:
            result.extend(candidates)
        elif request.policy_id or len(families) == 1:
            return [], "More than one authorized version is eligible. Specify the version to use."
    note = (
        "Using the latest available authorized snapshots or documents with unknown approval status."
        if selected_snapshot else "Using the most recent verified approved and effective versions."
    )
    if len(result) < len(families):
        note += " Families with ambiguous versions require an explicit selection."
    return result, note


def resolve_compare_targets(request: QueryRequest, documents: list[DocumentMetadata]) -> list[str]:
    scope = _policy_scope(request, documents)
    dates = snapshot_dates(request.question)
    if len(dates) != 2:
        return []
    matches = [[document for document in scope if document.version.label == label] for label in dates]
    if all(len(group) == 1 for group in matches):
        first, second = matches
        return [first[0].document_id, second[0].document_id]
    return []
