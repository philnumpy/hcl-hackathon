"""Regressions for multi-part retrieval, authorization, and cited responses."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from backend.config import Settings
from backend.evaluation.benchmark import sample_cases
from backend.rag.generation import Generator
from backend.rag.question_parts import merge_evidence, question_parts
from backend.rag.workflow import Workflow
from backend.schemas import (
    Category,
    Citation,
    DocumentMetadata,
    EvaluationCase,
    QueryIntent,
    QueryRequest,
    ResponseStatus,
    RetrievedChunk,
    Role,
    User,
)


def _chunk(chunk_id: str, text: str, document_id: str = "authorized") -> RetrievedChunk:
    return RetrievedChunk(
        text=text,
        citation=Citation(chunk_id=chunk_id, document_id=document_id, title="Test source", passage=1),
    )


@pytest.fixture
def document() -> DocumentMetadata:
    return DocumentMetadata(
        document_id="authorized",
        policy_id="data_protection_act_2018/part_2",
        title="Data Protection Act 2018 - Part 2",
        category=Category.DATA_PROTECTION,
        source_name="part_2.md",
        content_digest="fixture",
    )


def test_parts_preserve_context_and_leave_single_question_alone():
    question = (
        "Under Part 2 of the Data Protection Act 2018, what is a public authority, "
        "and what limitation applies to that definition?"
    )
    parts = question_parts(question)
    assert len(parts) == 2
    assert parts[1].label == "what limitation applies to that definition?"
    assert "Under Part 2 of the Data Protection Act 2018" in parts[1].search_query
    assert not question_parts("What does the Income Tax (Earnings and Pensions) Act 2003 say about income?")


def test_provision_references_support_a_single_sentence_comparison():
    parts = question_parts("How do sections 68 and 69 differ in their application?")
    assert [part.label for part in parts] == ["section 68", "section 69"]
    assert parts[0].search_query.startswith("section 68\n")
    assert parts[1].search_query.startswith("section 69\n")


def test_numbered_questions_split_without_treating_numbering_as_a_part():
    parts = question_parts("1. What duties apply?\n2. Which exceptions apply?")
    assert [part.label.rstrip("?") for part in parts] == ["What duties apply", "Which exceptions apply"]


def test_evidence_budget_allocates_slots_to_different_parts():
    first = _chunk("first", "First relevant passage")
    second = _chunk("second", "Second relevant passage")
    shared = _chunk("shared", "Shared context")
    later = _chunk("later", "Additional detail")
    result = merge_evidence([[first, shared, later], [second, shared], [first, later]], limit=3)
    assert [hit.citation.chunk_id for hit in result] == ["first", "second", "shared"]


def test_multipart_benchmark_filters_the_existing_sample():
    types = [
        "Content Retrieval", "Content Retrieval Complex", "Version-Specific Content Retrieval",
        "Version Listing & Inquiry", "Change Retrieval (e)", "Change Retrieval (i)",
    ]
    cases = [
        EvaluationCase(case_id=f"{kind}-{index}", type=kind, question="Fixture question", reference_answer="Fixture")
        for kind in types for index in range(10)
    ]
    full = sample_cases(cases, limit=30, seed=42)
    focused = sample_cases(cases, limit=30, seed=42, multipart_only=True)
    assert len(focused) == 5
    assert focused == [case for case in full if case.type == "Content Retrieval Complex"]


def test_workflow_searches_each_part_and_generates_once(document, monkeypatch):
    question = "What is a public authority, and what limitation applies to that definition?"
    first = _chunk("first", "The first passage supplies the definition.")
    second = _chunk("second", "The second passage supplies the limitation.")
    shared = _chunk("shared", "A passage with background context.")
    registry = SimpleNamespace(documents=Mock(return_value=[document]), record_answer=Mock())
    settings = Settings(_env_file=None, final_top_k=3)
    retriever = SimpleNamespace(settings=settings, search=Mock(side_effect=[
        [first, shared], [second, shared], [first, second],
    ]))
    generator = Generator(settings)
    invoke = Mock(return_value={
        "raw": SimpleNamespace(usage_metadata={"total_tokens": 20}),
        "parsed": {
            "status": "answered",
            "excerpts": [
                {"chunk_id": "first", "quote": first.text, "question_part": 1},
                {"chunk_id": "second", "quote": second.text, "question_part": 2},
            ],
        },
    })
    monkeypatch.setattr(generator, "_invoke", invoke)
    user = User(user_id="hr", username="hr", role=Role.HR)
    response = Workflow(registry, retriever, generator).ask(user, QueryRequest(question=question), mode="hybrid")

    assert [call.args[1] for call in retriever.search.call_args_list] == [
        *(part.search_query for part in question_parts(question)), question,
    ]
    assert all(call.args[0] == user and call.args[2] == ["authorized"] for call in retriever.search.call_args_list)
    assert all(call.kwargs["mode"] == "hybrid" for call in retriever.search.call_args_list)
    invoke.assert_called_once()
    payload = json.loads(invoke.call_args.args[0][1][1])
    assert [part["part"] for part in payload["question_parts"]] == [1, 2]
    assert [passage["chunk_id"] for passage in payload["passages"]] == ["first", "second", "shared"]
    assert response.status is ResponseStatus.ANSWERED
    assert [citation.question_part for citation in response.citations] == [1, 2]
    assert first.text in response.answer and second.text in response.answer


def test_same_snapshot_provision_comparison_reports_an_unverified_part(document, monkeypatch):
    question = "Compare section 7 and section 8 of the Data Protection Act 2018."
    first = _chunk("first", "The first passage supplies a definition.")
    restricted = _chunk("restricted", "This passage must stay outside the prompt.", document_id="restricted")
    registry = SimpleNamespace(documents=Mock(return_value=[document]), record_answer=Mock())
    settings = Settings(_env_file=None)
    retriever = SimpleNamespace(settings=settings, search=Mock(side_effect=[[first], [restricted], []]))
    generator = Generator(settings)
    invoke = Mock(return_value={
        "raw": SimpleNamespace(usage_metadata={}),
        "parsed": {
            "status": "answered",
            "excerpts": [
                {"chunk_id": "first", "quote": first.text, "question_part": 1},
                {"chunk_id": "restricted", "quote": restricted.text, "question_part": 2},
            ],
        },
    })
    monkeypatch.setattr(generator, "_invoke", invoke)
    user = User(user_id="hr", username="hr", role=Role.HR)
    response = Workflow(registry, retriever, generator).ask(user, QueryRequest(question=question))

    invoke.assert_called_once()
    assert restricted.text not in invoke.call_args.args[0][1][1]
    assert response.intent is QueryIntent.QUESTION
    assert response.status is ResponseStatus.ANSWERED
    assert [citation.chunk_id for citation in response.citations] == ["first"]
    assert "**Part 2 · section 8**\n\n*No verified excerpt for this part.*" in response.answer
