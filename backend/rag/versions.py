"""Resolve authorized policy families, exact versions and snapshot defaults."""

import re
from collections import defaultdict
from collections.abc import Callable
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
_CHANGE = re.compile(r"\b(chang\w*|amend\w*|introduc\w*|insert\w*|substitut\w*|repeal\w*|omit\w*|between)\b", re.I)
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
    # Two different snapshot dates in one question ("What change was made ... between its
    # 2009-04-01 version and its 2024-02-22 version", "What were the rules in version A and
    # version B?") can only be answered by comparing the two snapshots.
    dates = snapshot_dates(request.question)
    if not request.version and (len(dates) == 2 or (len(dates) > 2 and _CHANGE.search(request.question))):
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


_SCHEDULE_PART = re.compile(r"\bschedule\s+(\d+[a-z]?)\s*,?\s*part\s+(\d+[a-z]?)\b|\bpart\s+(\d+[a-z]?)\s+of\s+schedule\s+(\d+[a-z]?)\b", re.I)
_SCHEDULE = re.compile(r"\bschedule\s+(\d+[a-z]?)\b", re.I)
_PART = re.compile(r"\bpart\s+(\d+[a-z]?)\b", re.I)


def _locator(question: str) -> str | None:
    """The part of an act a question names, in the corpus's policy-ID form (e.g. schedule_5_part_7)."""
    if match := _SCHEDULE_PART.search(question):
        schedule, part = (match[1], match[2]) if match[1] else (match[4], match[3])
        return f"schedule_{schedule}_part_{part}".casefold()
    if match := _SCHEDULE.search(question):
        return f"schedule_{match[1]}".casefold()
    if match := _PART.search(question):
        return f"part_{match[1]}".casefold()
    return None


def resolve_compare_targets(
    request: QueryRequest,
    documents: list[DocumentMetadata],
    contains_focus: Callable[[DocumentMetadata], bool] | None = None,
) -> tuple[list[str], str]:
    """Two authorized snapshots of one document family, earlier first, or a reason to clarify.

    `contains_focus` tells whether a document has the section or paragraph the question names;
    it settles questions such as "section 85(7) of the Equality Act 2010" when several parts of
    the act have both snapshots."""
    scope = _policy_scope(request, documents)
    dates = snapshot_dates(request.question)
    if len(dates) > 2:
        # Other dates in the wording ("bodies added on 6th April 2011"): keep the snapshot labels.
        labels = {document.version.label for document in scope}
        dates = [value for value in dates if value in labels]
    if len(dates) not in (1, 2):
        return [], "Select two authorized documents or snapshots in Policy Comparison."
    families: dict[str, dict[str, list[DocumentMetadata]]] = defaultdict(lambda: defaultdict(list))
    for document in scope:
        families[document.policy_id][document.version.label or ""].append(document)
    if locator := _locator(request.question):
        named = {
            policy_id: versions for policy_id, versions in families.items()
            if policy_id.rsplit("/", 1)[-1] == locator or policy_id.rsplit("/", 1)[-1].startswith(f"{locator}_")
        }
        if named:
            families = named

    def pair(versions: dict[str, list[DocumentMetadata]]) -> list[str]:
        # One date ("how is it different now from 1 April 2009?"): compare with the latest snapshot.
        if len(dates) == 2:
            return sorted(dates)
        latest = max((label for label in versions if label), default="")
        return [dates[0], latest] if latest > dates[0] else []

    complete = {
        policy_id: (versions, pair(versions)) for policy_id, versions in families.items()
        if pair(versions) and all(len(versions.get(label, [])) == 1 for label in pair(versions))
    }
    if len(complete) > 1 and contains_focus is not None:
        focused = {
            policy_id: entry for policy_id, entry in complete.items()
            if any(contains_focus(entry[0][label][0]) for label in entry[1])
        }
        if focused:
            complete = focused
    if len(complete) == 1:
        versions, (earlier, later) = next(iter(complete.values()))
        latest = " (the latest available)" if len(dates) == 1 else ""
        return [versions[earlier][0].document_id, versions[later][0].document_id], (
            f"Compared the {earlier} and {later}{latest} snapshots of {versions[earlier][0].title}."
        )
    if len(complete) > 1:
        titles = sorted({entry[0][entry[1][0]][0].title for entry in complete.values()})
        shown = "; ".join(titles[:5]) + ("; …" if len(titles) > 5 else "")
        return [], f"Several authorized documents have both snapshots ({shown}). Name the part or schedule to compare."
    if len(families) == 1:
        versions = next(iter(families.values()))
        available = ", ".join(sorted(label for label in versions if label))
        return [], f"No authorized snapshot matches both dates. Available snapshots: {available}."
    return [], "No authorized document has snapshots on both requested dates."


_SECTION_NUMBER = re.compile(r"\bsection\s+(\d+[A-Z]?)\b", re.I)
_PARAGRAPH_NUMBER = re.compile(r"\bparagraph\s+(\d+[A-Z]?)", re.I)
_QUOTED = re.compile(r"[‘'“\"]([^'’”\"]{4,120})['’”\"]")


def compare_focus(question: str, sections: dict[str, str]) -> list[str]:
    """Section labels the question points at: a numbered section, a paragraph number, or a quoted
    heading. Empty when the question names none of them, or none is found."""
    def last_segment(label: str) -> str:
        return label.rsplit(" / ", 1)[-1].lstrip("*# ")

    if match := _SECTION_NUMBER.search(question):
        number = re.compile(rf"^{re.escape(match[1])}(?![\d])", re.I)
        found = [label for label in sections if number.match(last_segment(label))]
        if found:
            return found
    if match := _PARAGRAPH_NUMBER.search(question):
        number = re.compile(rf"(?:^|\n)\W*{re.escape(match[1])}(?![\d])", re.I)
        found = [label for label, text in sections.items() if number.search(text)]
        if found:
            return found
    for quoted in _QUOTED.findall(question):
        needle = normalize_title(quoted)
        found = [label for label in sections if needle and needle in normalize_title(label)]
        if found:
            return found
    return []
