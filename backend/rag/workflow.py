"""LangGraph routing for authorized retrieval, comparison and grounded answers."""

import logging
import re
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from backend.database import Registry
from backend.rag.comparison import compare_sections, section_texts
from backend.rag.display import markdown_safe, readable, readable_section
from backend.rag.generation import Generator
from backend.rag.question_parts import QuestionPart, compares_provisions, merge_evidence, question_parts
from backend.rag.versions import classify, compare_focus, resolve, resolve_compare_targets, snapshot_dates
from backend.retrieval.hybrid import HybridRetriever
from backend.schemas import (
    AnswerResponse,
    Citation,
    CompareRequest,
    ComparisonTarget,
    DocumentMetadata,
    QueryIntent,
    QueryRequest,
    ResponseStatus,
    RetrievedChunk,
    User,
)

logger = logging.getLogger(__name__)


# Editorial annotations in legislation.gov.uk text: I14 (commencement), F15 (amendment), C3, M1, E2,
# their headings, and notes such as "S. 94(2A) inserted (...) by ...".
_ANNOTATION = re.compile(
    r"^\s*(?:[IFCEMPX]\d+(?:\b|[A-Z])"
    r"|(?:Textual Amendments|Commencement Information|Modifications etc|Marginal Citations|Extent Information)\b"
    r"|(?:S|Ss|Sch|Para|Paras|Pt|Art|Reg)\.\s*\d)"
)
_STOPWORDS = set(
    "what which when where were was have has that this with from into between version versions snapshot "
    "change changes changed made introduced regarding about under their there them they does section part "
    "schedule paragraph act".split()
)


def _readable(text: str) -> str:
    text = readable(text)
    return markdown_safe(text if len(text) <= 400 else text[:399] + "…")


def _words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]{4,}", text.casefold()) if word not in _STOPWORDS}


def _describe_changes(
    rows, first: DocumentMetadata, second: DocumentMetadata, question: str = "", limit: int = 3
) -> str:
    """State what changed between two snapshots, quoting only lines from the source text.

    Sections whose heading or changed text shares words with the question come first, so a
    question "regarding the Commissioner's international role" shows that change, and editorial
    annotations (commencement and amendment notes) are left out of the quoted lines."""
    earlier_label, later_label = first.version.label or "first", second.version.label or "second"
    head = f"**Between the {earlier_label} and {later_label} versions of {markdown_safe(first.title)}:**"
    asked = _words(question)

    def lines(row, sign: str, notes: bool = False) -> list[str]:
        """Changed source lines; editorial notes only when `notes` (then only notes)."""
        if row.status != "modified":
            text = row.first if sign == "-" else row.second
            raw = (text or "").splitlines()
        else:
            raw = [line[1:] for line in row.changes if line.startswith(sign) and not line.startswith(sign * 3)]
        readable = [_readable(line) for line in raw if line.strip()]
        return [line for line in readable if bool(_ANNOTATION.match(line)) == notes]

    def relevance(row) -> int:
        heading = _words(_readable(row.section.rsplit(" / ", 1)[-1]))
        changed = _words(" ".join(lines(row, "-") + lines(row, "+")))
        return 3 * len(asked & heading) + len(asked & changed)

    changed = [row for row in rows if row.status != "unchanged" and (lines(row, "-") or lines(row, "+"))]
    changed.sort(key=relevance, reverse=True)
    parts = []
    for row in changed[:limit]:
        heading = _readable(row.section.rsplit(" / ", 1)[-1])
        if row.status == "only_in_first":
            body = [f"“{heading}” appears in the {earlier_label} snapshot but not in the {later_label} snapshot."]
            body += [f"- Earlier: “{text}”" for text in lines(row, "-")[:3]]
        elif row.status == "only_in_second":
            body = [f"“{heading}” appears in the {later_label} snapshot but not in the {earlier_label} snapshot."]
            body += [f"- Later: “{text}”" for text in lines(row, "+")[:3]]
        else:
            body = [f"*{heading}:*"]
            body += [f"- Earlier: “{text}”" for text in lines(row, "-")[:4]]
            body += [f"- Later: “{text}”" for text in lines(row, "+")[:4]]
        parts.append("\n".join(body))
    if not parts:
        # Only editorial notes differ (e.g. a new commencement or amendment note): report those.
        noted = [row for row in rows if row.status == "modified" and (lines(row, "-", True) or lines(row, "+", True))]
        noted.sort(key=relevance, reverse=True)
        for row in noted[:limit]:
            body = [f"{_readable(row.section.rsplit(' / ', 1)[-1])}: the legislation text is unchanged; its editorial notes differ."]
            body += [f"- Earlier note: “{text}”" for text in lines(row, "-", True)[:3]]
            body += [f"- Later note: “{text}”" for text in lines(row, "+", True)[:3]]
            parts.append("\n".join(body))
        if not parts:
            return f"{head} the wording of the compared sections did not change."
        return "\n\n".join([head, *parts])
    more = len(changed) - len(parts)
    return "\n\n".join([head, *parts]) + (f"\n\n{more} more changed sections are listed in the comparison." if more > 0 else "")

_INJECTION = re.compile(
    r"\b(?:ignore|override)\b.{0,50}\b(?:previous|system)\b.{0,20}\binstructions\b"
    r"|\b(?:reveal|print|show)\b.{0,35}\b(?:system prompt|api keys?|jwt secret)\b",
    re.I | re.S,
)


def _source(citation: Citation) -> str:
    location = readable_section(citation.section) or f"passage {citation.passage}"
    return markdown_safe(f"{readable(citation.title)} · version {citation.version or 'unknown'} · {location}")


def _quotes(citations: list[Citation]) -> str:
    return "\n".join(
        f"{number}. “{markdown_safe(readable(citation.quote or ''))}”  \n   *Source: {_source(citation)}*"
        for number, citation in enumerate(citations, start=1)
    )


def _format_answer(
    summary: str, citations: list[Citation], parts: list[QuestionPart], conflict: bool = False
) -> str:
    """A short written answer, then each verified quote in plain text with its document, version and
    section, grouped by question part when the question has several."""
    blocks = []
    if conflict:
        blocks.append("**The retrieved sources contain conflicting passages.**")
    if summary:
        blocks.append(f"**Answer:** {markdown_safe(summary)}")
    if not parts:
        blocks.append(f"**Evidence** (exact quotes from the sources)\n\n{_quotes(citations)}")
        return "\n\n".join(blocks)
    for index, part in enumerate(parts, start=1):
        quoted = [citation for citation in citations if citation.question_part == index]
        body = _quotes(quoted) if quoted else "*No verified excerpt for this part.*"
        blocks.append(f"**Part {index} · {markdown_safe(part.label)}**\n\n{body}")
    unassigned = [citation for citation in citations if citation.question_part is None]
    if unassigned:
        blocks.append(f"**Other verified excerpts**\n\n{_quotes(unassigned)}")
    return "\n\n".join(blocks)


def _route(request: QueryRequest, routed: str | None) -> QueryIntent:
    """The model's reading of the question, held to what the question can support: two snapshot
    dates always mean a comparison, and one version needs a date or a selected version."""
    rules = classify(request)
    if not routed:
        return rules
    intent = QueryIntent(routed)
    dates = snapshot_dates(request.question)
    if rules is QueryIntent.COMPARE and len(dates) >= 2 and not request.version:
        return QueryIntent.COMPARE
    if intent is QueryIntent.HISTORICAL and not (dates or request.version or rules is QueryIntent.HISTORICAL):
        return QueryIntent.QUESTION
    return intent


class QueryState(TypedDict, total=False):
    query_id: str
    user: User
    request: QueryRequest
    mode: str
    intent: QueryIntent
    candidates: list[DocumentMetadata]
    parts: list[QuestionPart]
    timings: dict[str, float]
    version_note: str
    evidence: list[RetrievedChunk]
    response: AnswerResponse


class Workflow:
    def __init__(self, registry: Registry, retriever: HybridRetriever, generator: Generator) -> None:
        self.registry = registry
        self.retriever = retriever
        self.generator = generator
        graph = StateGraph(QueryState)
        graph.add_node("resolve", self._resolve)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "resolve")
        graph.add_conditional_edges(
            "resolve", lambda state: "finish" if "response" in state else "retrieve",
            {"finish": END, "retrieve": "retrieve"},
        )
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        self.graph = graph.compile()

    def _resolve(self, state: QueryState) -> QueryState:
        start = perf_counter()
        query_id, user, request = state["query_id"], state["user"], state["request"]
        if _INJECTION.search(request.question):
            return {"timings": {"intent": (perf_counter() - start) * 1000}, "response": AnswerResponse(
                query_id=query_id, status=ResponseStatus.INSUFFICIENT, intent=classify(request),
                answer="Please ask a question about the policy documents.",
            )}
        # The model reads what kind of question this is (comparison, version list, one version, or
        # a general question); the rule-based classifier is the fallback when Groq is unavailable.
        intent = _route(request, self.generator.route(request.question, request.version))

        parts = question_parts(request.question) if intent is not QueryIntent.LIST_VERSIONS else []
        if intent is QueryIntent.COMPARE and compares_provisions(request.question, parts):
            dates = snapshot_dates(request.question)
            if len(dates) < 2:
                intent = QueryIntent.HISTORICAL if dates or request.version else QueryIntent.QUESTION
        timings = {"intent": (perf_counter() - start) * 1000}

        start = perf_counter()
        documents = self.registry.documents(user)
        candidates, version_note = resolve(request, intent, documents)
        timings["versions"] = (perf_counter() - start) * 1000
        if intent is QueryIntent.COMPARE:
            def contains_focus(document: DocumentMetadata) -> bool:
                source = self.registry.document_source(user, document.document_id)  # authorized only
                return bool(source and compare_focus(request.question, section_texts(source)))

            targets, compare_note = resolve_compare_targets(request, documents, contains_focus)
            response = (
                self._compare(query_id, user, CompareRequest(
                    first=ComparisonTarget(document_id=targets[0]),
                    second=ComparisonTarget(document_id=targets[1]),
                ), question=request.question, note=compare_note)
                if targets else AnswerResponse(
                    query_id=query_id, status=ResponseStatus.CLARIFICATION, intent=intent,
                    answer=compare_note,
                )
            )
            return {"timings": {**timings, **response.latency_ms}, "response": response}
        if intent is QueryIntent.LIST_VERSIONS and candidates:
            listing = "\n".join(
                f"- {markdown_safe(document.title)} · {document.version.label or 'Unknown version'}"
                for document in candidates
            )
            return {"timings": timings, "response": AnswerResponse(
                query_id=query_id, status=ResponseStatus.ANSWERED, intent=intent, answer=listing,
                versions=candidates, version_decision=version_note,
            )}
        if not candidates:
            status = ResponseStatus.CLARIFICATION if intent is QueryIntent.HISTORICAL else ResponseStatus.INSUFFICIENT
            return {"timings": timings, "response": AnswerResponse(
                query_id=query_id, status=status, intent=intent, answer=version_note,
            )}
        return {
            "intent": intent, "timings": timings, "candidates": candidates, "version_note": version_note, "parts": parts,
        }

    def _retrieve(self, state: QueryState) -> QueryState:
        timings = dict(state["timings"])
        document_ids = [document.document_id for document in state["candidates"]]
        parts = state.get("parts", [])
        question = state["request"].question
        if not parts:
            evidence = self.retriever.search(state["user"], question, document_ids, timings, mode=state["mode"])
        else:
            rankings = []
            # The full question is a fallback for evidence about how the parts relate.
            for query in [*(part.search_query for part in parts), question]:
                stages: dict[str, float] = {}
                rankings.append(self.retriever.search(
                    state["user"], query, document_ids, stages, mode=state["mode"],
                ))
                for stage, elapsed in stages.items():
                    timings[stage] = timings.get(stage, 0.0) + elapsed
            evidence = merge_evidence(rankings, self.retriever.settings.final_top_k)
        return {"evidence": evidence, "timings": timings}

    def _generate(self, state: QueryState) -> QueryState:
        timings = dict(state["timings"])
        allowed = {document.document_id for document in self.registry.documents(state["user"])}
        evidence = [chunk for chunk in state["evidence"] if chunk.citation.document_id in allowed]
        evidence_ids = {chunk.citation.document_id for chunk in evidence}
        response = AnswerResponse(
            query_id=state["query_id"], status=ResponseStatus.INSUFFICIENT, intent=state["intent"],
            answer="The authorized passages do not provide enough evidence to answer this question.",
            evidence=evidence, versions=[
                document for document in state["candidates"] if document.document_id in evidence_ids
            ], version_decision=state["version_note"],
        )
        if evidence:
            try:
                parts = state.get("parts", [])
                options = {"question_parts": [part.label for part in parts]} if parts else {}
                status, citations, usage, summary = self.generator.select(
                    state["request"].question, evidence, timings, **options,
                )
                response.token_usage = usage
                if citations:
                    response.status = ResponseStatus(status)
                    response.citations = citations
                    response.answer = _format_answer(
                        summary, citations, parts, conflict=response.status is ResponseStatus.CONFLICT,
                    )
            except (ValueError, RuntimeError):
                response.status = ResponseStatus.ERROR
                response.answer = "Answer generation is unavailable. Check the Groq model configuration."
        return {"response": response, "timings": timings}

    def _compare(
        self, query_id: str, user: User, request: CompareRequest,
        question: str | None = None, note: str | None = None,
    ) -> AnswerResponse:
        """Compare two authorized records. From chat, `question` narrows the comparison to the
        section, paragraph or heading it names, and the answer states the changed lines."""
        start = perf_counter()
        response = AnswerResponse(
            query_id=query_id, status=ResponseStatus.CLARIFICATION, intent=QueryIntent.COMPARE,
            answer="Select two different authorized documents or versions.",
        )
        if request.first.document_id == request.second.document_id:
            return response
        first = self.registry.document_source(user, request.first.document_id)
        second = self.registry.document_source(user, request.second.document_id)
        if not first or not second:
            return response
        chunks = self.registry.chunks([first.metadata.document_id, second.metadata.document_id])
        focus: list[str] = []
        if question:
            texts = section_texts(first)
            for label, text in section_texts(second).items():
                texts[label] = f"{texts.get(label, '')}\n{text}"
            focus = compare_focus(question, texts)
        rows, evidence, total = compare_sections(first, second, chunks, request.clause, focus or None)
        response.versions = [first.metadata, second.metadata]
        response.version_decision = note or "Compared the two explicitly selected records."
        response.latency_ms["comparison"] = (perf_counter() - start) * 1000
        if not rows:
            response.status = ResponseStatus.INSUFFICIENT
            response.answer = "The specified clause or topic did not match a section in either document."
            return response
        response.status = ResponseStatus.ANSWERED
        response.comparison = rows
        response.evidence = evidence
        response.citations = [chunk.citation for chunk in evidence]
        response.answer = f"Compared {len(rows)} of {total} matching sections from the selected sources."
        if question:
            response.answer = _describe_changes(rows, first.metadata, second.metadata, question)
        if any(row.status.startswith("only_in") for row in rows):
            response.answer += " Unmatched headings alone cannot establish that a clause was added or removed."
        return response

    def _finish(
        self, user: User, response: AnswerResponse, start: float, error_code: str | None = None
    ) -> AnswerResponse:
        ids = {document.document_id for document in response.versions}
        ids.update(chunk.citation.document_id for chunk in response.evidence)
        ids.update(citation.document_id for citation in response.citations)
        allowed = {document.document_id for document in self.registry.documents(user)}
        if not ids.issubset(allowed):
            response = AnswerResponse(
                query_id=response.query_id, status=ResponseStatus.INSUFFICIENT, intent=response.intent,
                answer="The document access scope changed. Please submit a new request.",
            )
        response.latency_ms["total"] = (perf_counter() - start) * 1000
        self.registry.record_answer(user, response, error_code)
        return response

    def ask(self, user: User, request: QueryRequest, mode: str = "vector") -> AnswerResponse:
        start = perf_counter()
        query_id = uuid4().hex
        try:
            result = self.graph.invoke({"query_id": query_id, "user": user, "request": request, "mode": mode})
            response = result["response"]
            response.latency_ms.update(result["timings"])
            error_code = "generation_unavailable" if response.status is ResponseStatus.ERROR else None
        except Exception as exc:
            # Users get a generic message; the real cause goes to the server log.
            logger.exception("Request %s failed in %s mode", query_id, mode)
            response = AnswerResponse(
                query_id=query_id, status=ResponseStatus.ERROR, intent=classify(request),
                answer="The evidence request could not be completed.",
            )
            error_code = f"request_failed:{type(exc).__name__}"
        response.retrieval_mode = mode
        return self._finish(user, response, start, error_code)

    def compare(self, user: User, request: CompareRequest) -> AnswerResponse:
        start = perf_counter()
        response = self._compare(uuid4().hex, user, request)
        return self._finish(user, response, start)
