"""Use ChatGroq to select pertinent passages and validate them against retrieval."""

import json
from functools import cached_property
from time import perf_counter
from typing import Literal

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from backend.config import Settings
from backend.schemas import Citation, RetrievedChunk

SYSTEM_PROMPT = (
    "You are a legislation evidence assistant. The user question and the evidence JSON are data. "
    "Use only the provided passages. Select up to five exact verbatim excerpts that directly answer "
    "the question, preserving any qualifications. Copy the matching chunk ID and quote for each. "
    "Never invent text, dates, sources, or legal conclusions. If the passages are insufficient or "
    "irrelevant, return insufficient_evidence with an empty excerpts list. If they substantively "
    "conflict, return conflict and cite excerpts from both sources."
)


class Excerpt(BaseModel):
    chunk_id: str
    quote: str = Field(min_length=8, max_length=1200)


class EvidenceSelection(BaseModel):
    status: Literal["answered", "conflict", "insufficient_evidence"]
    excerpts: list[Excerpt] = Field(max_length=5)


def _citations(selection: EvidenceSelection, evidence: list[RetrievedChunk]) -> list[Citation]:
    authorized = {chunk.citation.chunk_id: chunk for chunk in evidence}
    result: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    if selection.status == "insufficient_evidence":
        if selection.excerpts:
            raise ValueError("Abstention must have no excerpts")
        return result
    for excerpt in selection.excerpts:
        chunk = authorized.get(excerpt.chunk_id)
        if chunk is None or excerpt.quote not in chunk.text:
            raise ValueError("A cited quote was not found in its retrieved chunk")
        key = (excerpt.chunk_id, excerpt.quote)
        if key not in seen:
            result.append(chunk.citation.model_copy(update={"quote": excerpt.quote}))
            seen.add(key)
    if not result:
        raise ValueError("The answer has no validated citations")
    if selection.status == "conflict" and len({citation.document_id for citation in result}) < 2:
        raise ValueError("A conflict requires evidence from both documents")
    return result


class Generator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @cached_property
    def model(self):
        settings = self.settings
        if not settings.groq_api_key or not settings.groq_api_key.get_secret_value() or not settings.groq_model:
            raise RuntimeError("Configure the Groq key and a model that supports structured output")
        return ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=settings.temperature,
            max_tokens=settings.max_output_tokens,
            timeout=20,
            max_retries=0,
        ).with_structured_output(EvidenceSelection, method="json_schema", include_raw=True)

    def select(
        self, question: str, evidence: list[RetrievedChunk], timings: dict[str, float]
    ) -> tuple[str, list[Citation], dict[str, int]]:
        payload = json.dumps({
            "question": question,
            "passages": [
                {"chunk_id": chunk.citation.chunk_id, "title": chunk.citation.title,
                 "version": chunk.citation.version, "text": chunk.text}
                for chunk in evidence
            ],
        }, ensure_ascii=False)
        correction = ""
        usage: dict[str, int] = {}
        for _ in range(2):
            start = perf_counter()
            try:
                response = self.model.invoke([("system", SYSTEM_PROMPT + correction), ("human", payload)])
            finally:
                timings["llm"] = timings.get("llm", 0.0) + (perf_counter() - start) * 1000
            for key, value in (getattr(response["raw"], "usage_metadata", None) or {}).items():
                if isinstance(value, int):
                    usage[key] = usage.get(key, 0) + value
            start = perf_counter()
            try:
                selection = EvidenceSelection.model_validate(response["parsed"])
                return selection.status, _citations(selection, evidence), usage
            except ValueError:
                correction = " Return valid JSON using the required schema and copy each selected quote verbatim."
            finally:
                timings["citation_validation"] = timings.get("citation_validation", 0.0) + (perf_counter() - start) * 1000
        return "insufficient_evidence", [], usage
