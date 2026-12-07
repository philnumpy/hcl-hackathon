"""LangGraph routing for authorized retrieval, comparison and grounded answers."""

import logging
import re
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from backend.database import Registry
from backend.rag.comparison import compare_sections
from backend.rag.generation import Generator
from backend.rag.versions import classify, resolve, resolve_compare_targets
from backend.retrieval.hybrid import HybridRetriever
from backend.schemas import (
    AnswerResponse,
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

_INJECTION = re.compile(
    r"\b(?:ignore|override)\b.{0,50}\b(?:previous|system)\b.{0,20}\binstructions\b"
    r"|\b(?:reveal|print|show)\b.{0,35}\b(?:system prompt|api keys?|jwt secret)\b",
    re.I | re.S,
)


class QueryState(TypedDict, total=False):
    query_id: str
    user: User
    request: QueryRequest
    mode: str
    intent: QueryIntent
    candidates: list[DocumentMetadata]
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
        intent = classify(state["request"])
        timings = {"intent": (perf_counter() - start) * 1000}
        query_id, user, request = state["query_id"], state["user"], state["request"]
        if _INJECTION.search(request.question):
            return {"timings": timings, "response": AnswerResponse(
                query_id=query_id, status=ResponseStatus.INSUFFICIENT, intent=intent,
                answer="Please ask a question about the policy documents.",
            )}

        start = perf_counter()
        documents = self.registry.documents(user)
        candidates, version_note = resolve(request, intent, documents)
        timings["versions"] = (perf_counter() - start) * 1000
        if intent is QueryIntent.COMPARE:
            targets = resolve_compare_targets(request, documents)
            response = (
                self._compare(query_id, user, CompareRequest(
                    first=ComparisonTarget(document_id=targets[0]),
                    second=ComparisonTarget(document_id=targets[1]),
                ))
                if targets else AnswerResponse(
                    query_id=query_id, status=ResponseStatus.CLARIFICATION, intent=intent,
                    answer="Select two authorized documents or snapshots in Policy Comparison.",
                )
            )
            return {"timings": {**timings, **response.latency_ms}, "response": response}
        if intent is QueryIntent.LIST_VERSIONS and candidates:
            listing = "\n".join(
                f"{document.title} · {document.version.label or 'Unknown version'}" for document in candidates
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
        return {"intent": intent, "timings": timings, "candidates": candidates, "version_note": version_note}

    def _retrieve(self, state: QueryState) -> QueryState:
        timings = dict(state["timings"])
        evidence = self.retriever.search(
            state["user"], state["request"].question,
            [document.document_id for document in state["candidates"]], timings, mode=state["mode"],
        )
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
                status, citations, usage = self.generator.select(state["request"].question, evidence, timings)
                response.token_usage = usage
                if citations:
                    response.status = ResponseStatus(status)
                    response.citations = citations
                    extracts = "\n\n".join(f"“{citation.quote}”" for citation in citations)
                    response.answer = (
                        "The retrieved sources contain conflicting passages:\n\n" + extracts
                        if response.status is ResponseStatus.CONFLICT else extracts
                    )
            except (ValueError, RuntimeError):
                response.status = ResponseStatus.ERROR
                response.answer = "Answer generation is unavailable. Check the Groq model configuration."
        return {"response": response, "timings": timings}

    def _compare(self, query_id: str, user: User, request: CompareRequest) -> AnswerResponse:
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
        rows, evidence, total = compare_sections(first, second, chunks, request.clause)
        response.versions = [first.metadata, second.metadata]
        response.version_decision = "Compared the two explicitly selected records."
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

    def ask(self, user: User, request: QueryRequest, mode: str = "reranked") -> AnswerResponse:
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
        return self._finish(user, response, start, error_code)

    def compare(self, user: User, request: CompareRequest) -> AnswerResponse:
        start = perf_counter()
        response = self._compare(uuid4().hex, user, request)
        return self._finish(user, response, start)
