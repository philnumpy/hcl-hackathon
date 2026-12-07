"""Deterministic coverage for source extraction, version selection and access control."""

from datetime import date
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from backend.database import Registry
from backend.ingestion.chunking import split_document
from backend.ingestion.documents import read_snapshot
from backend.rag.comparison import compare_sections
from backend.rag.generation import EvidenceSelection, _citations
from backend.rag.versions import classify, resolve
from backend.config import Settings
from backend.retrieval.hybrid import HybridRetriever, fuse
from backend.schemas import Category, PolicyVersion, QueryIntent, QueryRequest, Role, User


@pytest.fixture
def snapshot(tmp_path: Path):
    def make_snapshot(label: str, text: str = "Data Protection Act 2018"):
        root = tmp_path / "corpus"
        path = root / Category.DATA_PROTECTION / "part_2" / f"part_2_{label}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            (
                "# Data Protection Act 2018 - Part 2\r\n"
                "Source: https://www.legislation.gov.uk/ukpga/2018/12/part/2\r\n"
                f"Version: {label}\r\n---\r\n"
                f"## General processing\r\n{text}\r\n"
            ).encode(),
        )
        return read_snapshot(path, root, "test-revision")

    return make_snapshot


def test_metadata_normalizes_scalars():
    version = PolicyVersion(label=np.int64(3), snapshot_date=pd.Timestamp("2022-03-01"), effective_date=pd.NaT)
    assert version.label == "3"
    assert version.snapshot_date == date(2022, 3, 1)
    assert version.effective_date is None
    assert PolicyVersion(label=np.nan).label is None
    with pytest.raises(ValidationError):
        PolicyVersion(snapshot_date="unknown")


def test_recursive_chunks_preserve_snapshot_metadata(snapshot):
    document = snapshot("2018-05-25")
    splitter = RecursiveCharacterTextSplitter(chunk_size=30, chunk_overlap=5)
    chunks = split_document(document, splitter)
    assert document.metadata.version.snapshot_date == date(2018, 5, 25)
    assert document.metadata.version.effective_date is None
    assert len(chunks) > 1
    assert all(chunk.citation.section == "General processing" for chunk in chunks)
    assert all(chunk.citation.page is None for chunk in chunks)
    assert [chunk.citation.chunk_id for chunk in chunks] == [
        chunk.citation.chunk_id for chunk in split_document(document, splitter)
    ]


def test_version_resolution_supports_natural_dates(snapshot):
    first = snapshot("2018-05-25").metadata
    later = snapshot("2022-01-01").metadata
    request = QueryRequest(question="What applied as in force on 25 May 2018?", policy_id=first.policy_id)
    assert classify(request) == QueryIntent.HISTORICAL
    assert resolve(request, classify(request), [first, later])[0] == [first]
    default = QueryRequest(question="General processing", policy_id=first.policy_id)
    results, decision = resolve(default, QueryIntent.QUESTION, [first, later])
    assert results == [later]
    assert "snapshot" in decision


def test_permission_override_applies_to_listing_and_preview(tmp_path, snapshot):
    registry = Registry(tmp_path / "app.db")
    registry.initialize()
    document = snapshot("2018-05-25")
    metadata = document.metadata
    hr = User(user_id=uuid4().hex, username="hr", role=Role.HR)
    employee = User(user_id=uuid4().hex, username="employee", role=Role.EMPLOYEE)
    with registry.connection() as connection:
        connection.executemany(
            "INSERT INTO users VALUES (?, ?, ?, ?)", [(user.user_id, user.username, b"hash", user.role) for user in (hr, employee)]
        )
        connection.execute(
            "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
            (metadata.document_id, metadata.policy_id, metadata.category, metadata.model_dump_json(), document.model_dump_json()),
        )
    assert registry.documents(employee) == []
    assert registry.document_source(employee, metadata.document_id) is None
    assert registry.documents(hr) == [metadata]
    assert registry.set_document_permission(metadata.document_id, Role.HR, False)
    assert registry.documents(hr) == []
    assert registry.document_source(hr, metadata.document_id) is None


def test_citation_rejects_quotes_and_ids_outside_evidence(snapshot):
    document = snapshot("2018-05-25")
    chunk = split_document(document, RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=10))[0]
    exact = EvidenceSelection(status="answered", excerpts=[
        {"chunk_id": chunk.citation.chunk_id, "quote": "Data Protection Act 2018"},
    ])
    assert _citations(exact, [chunk])[0].quote == "Data Protection Act 2018"
    with pytest.raises(ValueError):
        _citations(exact, [])


def test_comparison_returns_verified_changed_lines(snapshot):
    first = snapshot("2018-05-25", "Data Protection Act 2018")
    second = snapshot("2022-01-01", "Data Protection Act 2018 - Part 2")
    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=10)
    chunks = [*split_document(first, splitter), *split_document(second, splitter)]
    rows, evidence, count = compare_sections(first, second, chunks, "general processing")
    assert count == 1
    assert rows[0].status == "modified"
    assert "+Data Protection Act 2018 - Part 2" in rows[0].changes
    assert len({chunk.citation.document_id for chunk in evidence}) == 2


def test_fusion_counts_a_chunk_once_per_ranking():
    assert list(fuse([["a", "a", "b"], ["b", "c"]], 60)) == ["b", "a", "c"]


def test_retrieval_only_ranks_authorized_documents(tmp_path, snapshot):
    registry = Registry(tmp_path / "scoped.db")
    registry.initialize()
    document = snapshot("2018-05-25")
    restricted = document.metadata
    permitted = restricted.model_copy(update={
        "document_id": uuid4().hex,
        "policy_id": "equality_act_2010/part_1",
        "title": "Equality Act 2010",
        "category": Category.EQUALITY,
    })
    employee = User(user_id=uuid4().hex, username="employee", role=Role.EMPLOYEE)
    admissible = document.model_copy(update={"metadata": permitted})
    splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=10)
    accessible_chunk = split_document(admissible, splitter)[0]
    restricted_chunk = split_document(document, splitter)[0]
    with registry.connection() as connection:
        connection.execute("INSERT INTO users VALUES (?, ?, ?, ?)", (employee.user_id, employee.username, b"hash", employee.role))
        for item, chunk in ((admissible, accessible_chunk), (document, restricted_chunk)):
            meta = item.metadata
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (meta.document_id, meta.policy_id, meta.category, meta.model_dump_json(), item.model_dump_json()),
            )
            connection.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?)",
                (chunk.citation.chunk_id, meta.document_id, chunk.citation.passage, chunk.model_dump_json()),
            )

    class Vectors:
        profile = "test"

        def search(self, vector, scope, limit):
            assert scope == (permitted.document_id,)
            return [restricted_chunk.citation.chunk_id, accessible_chunk.citation.chunk_id]

    class Models:
        def embed(self, texts, *, query=False):
            assert query
            return [[1.0]]

        def rerank(self, question, texts):
            assert texts == [accessible_chunk.text]
            return [0.5]

    retriever = HybridRetriever(registry, Vectors(), Models(), Settings(_env_file=None))
    evidence = retriever.search(employee, "general processing", [restricted.document_id, permitted.document_id], {})
    assert [chunk.citation.document_id for chunk in evidence] == [permitted.document_id]


def test_generator_rotates_groq_keys_on_rate_limit(monkeypatch):
    import httpx
    from groq import RateLimitError

    from backend.rag import generation
    from backend.rag.generation import Generator

    request = httpx.Request("POST", "https://api.groq.com")
    limited = RateLimitError(
        "rate limited", response=httpx.Response(429, headers={"retry-after": "1"}, request=request), body=None
    )
    calls: list[str] = []

    class Fake:
        def __init__(self, name, failures):
            self.name, self.failures = name, failures

        def invoke(self, messages):
            calls.append(self.name)
            if self.failures:
                self.failures -= 1
                raise limited
            return {"key": self.name}

    settings = Settings(_env_file=None, groq_api_key="a", groq_api_keys="b, c,a", groq_model="m")
    generator = Generator(settings)
    assert generator._api_keys() == ["a", "b", "c"]

    generator.__dict__["models"] = [Fake("a", 1), Fake("b", 0), Fake("c", 0)]
    assert generator._invoke([]) == {"key": "b"}  # a is limited, so the next key answers
    assert generator._invoke([]) == {"key": "b"}  # calls rotate: this one starts at b
    assert calls == ["a", "b", "b"]

    pauses: list[float] = []
    monkeypatch.setattr(generation, "sleep", pauses.append)
    calls.clear()
    generator.__dict__["models"] = [Fake("a", 1), Fake("b", 1)]
    generator._turn = iter(range(100))
    assert generator._invoke([]) == {"key": "a"}  # both limited once: wait retry-after, then retry
    assert pauses == [1.0] and calls == ["a", "b", "a"]


def test_generator_retries_empty_structured_output():
    import httpx
    from groq import BadRequestError

    from backend.rag.generation import JSON_RETRIES, Generator

    request = httpx.Request("POST", "https://api.groq.com")

    def bad_request(code):
        body = {"error": {"message": "Failed", "code": code, "failed_generation": ""}}
        return BadRequestError(f"Error code: 400 - {body}", response=httpx.Response(400, request=request), body=body)

    class Fake:
        def __init__(self, errors):
            self.errors, self.calls = list(errors), 0

        def invoke(self, messages):
            self.calls += 1
            if self.errors:
                raise self.errors.pop(0)
            return {"ok": True}

    generator = Generator(Settings(_env_file=None, groq_api_key="a", groq_model="m"))

    # Groq's random empty JSON is retried and then succeeds
    generator.__dict__["models"] = [Fake([bad_request("json_validate_failed")] * 2)]
    assert generator._invoke([]) == {"ok": True}

    # It gives up after JSON_RETRIES retries
    always = Fake([bad_request("json_validate_failed")] * 10)
    generator.__dict__["models"] = [always]
    with pytest.raises(BadRequestError):
        generator._invoke([])
    assert always.calls == JSON_RETRIES + 1

    # Any other 400 is not retried
    other = Fake([bad_request("invalid_api_key")])
    generator.__dict__["models"] = [other]
    with pytest.raises(BadRequestError):
        generator._invoke([])
    assert other.calls == 1


def test_quote_matching_ignores_spacing_and_markdown_but_stays_verbatim():
    from backend.rag.generation import _locate

    source = "#### 21New arrangements with respect to governance\n\n(b)the  trustees, and “partners”"
    # The model adds spaces, drops Markdown marks and uses straight quotes: still found, and the
    # returned quote is the source's own text, so citations remain exact substrings.
    found = _locate('21 New arrangements with respect to governance', source)
    assert found == "21New arrangements with respect to governance" and found in source
    found = _locate('(b) the trustees, and "partners"', source)
    assert found == "(b)the  trustees, and “partners”" and found in source
    # Editorial footnote links inside the sentence are skipped
    linked = '(a)has the meaning given by [[F1](#commentary-c21907921 "View the commentary text")section 1(1)];'
    found = _locate("(a) has the meaning given by section 1(1);", linked)
    assert found == linked and found in linked
    # Invented or altered wording is still rejected
    assert _locate("(b) the directors", source) is None
    assert _locate("short", source) is None


def test_retry_after_reads_daily_limit_message():
    import httpx
    from groq import RateLimitError

    from backend.rag.generation import _retry_after

    request = httpx.Request("POST", "https://api.groq.com")
    message = "Rate limit reached on tokens per day (TPD). Please try again in 4m25.68s."
    error = RateLimitError(message, response=httpx.Response(429, request=request), body=None)
    assert _retry_after(error) == pytest.approx(265.68)
    with_header = RateLimitError(
        message, response=httpx.Response(429, headers={"retry-after": "7"}, request=request), body=None
    )
    assert _retry_after(with_header) == 7.0
