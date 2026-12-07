"""Deterministic coverage for source extraction, version selection and access control."""

from datetime import date
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from backend.config import Settings
from backend.database import Registry
from backend.ingestion.chunking import split_document
from backend.ingestion.documents import read_snapshot
from backend.rag.comparison import compare_sections
from backend.rag.generation import EvidenceSelection, _citations
from backend.rag.versions import classify, resolve
from backend.retrieval.hybrid import HybridRetriever, fuse
from backend.schemas import (
    Category,
    ClauseComparison,
    PolicyVersion,
    QueryIntent,
    QueryRequest,
    Role,
    User,
)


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
    # One invented excerpt next to a verified one: keep only the verified one
    mixed = EvidenceSelection(status="answered", excerpts=[
        {"chunk_id": chunk.citation.chunk_id, "quote": "Data Protection Act 2018"},
        {"chunk_id": chunk.citation.chunk_id, "quote": "an invented sentence that is not there"},
        {"chunk_id": "unknown-chunk", "quote": "Data Protection Act 2018"},
    ])
    assert [citation.quote for citation in _citations(mixed, [chunk])] == ["Data Protection Act 2018"]
    # Nothing verified: still rejected
    invented = EvidenceSelection(status="answered", excerpts=[
        {"chunk_id": chunk.citation.chunk_id, "quote": "an invented sentence that is not there"},
    ])
    with pytest.raises(ValueError):
        _citations(invented, [chunk])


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
    # Ordinary Markdown link targets are skipped; the link text must still match
    cited = 'Words in [Sch. 15 para. 11(2C)](/id/ukpga/2003/14/schedule/15 "Go to Sch. 15 para. 11(2C)") inserted'
    found = _locate("Words in Sch. 15 para. 11(2C) inserted", cited)
    assert found == cited and found in cited
    assert _locate("Words in Sch. 15 para. 11(2D) inserted", cited) is None
    # Invented or altered wording is still rejected
    assert _locate("(b) the directors", source) is None
    assert _locate("short", source) is None
    # A changed date, number or negation is never accepted as the same quote
    rule = "notice must be given within 92 days after 6 April 2014 and must not be withdrawn"
    assert _locate("notice must be given within 92 days after 6 April 2014", rule) is not None
    assert _locate("notice must be given within 93 days after 6 April 2014", rule) is None
    assert _locate("notice must be given within 92 days after 6 April 2015", rule) is None
    assert _locate("notice must be given within 92 days after 6 May 2014", rule) is None
    assert _locate("and must be withdrawn", rule) is None
    assert _locate("notice need not be given within 92 days", rule) is None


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


def _family(metadata, part: str):
    """The same snapshot, presented as another part of the act (a different document family)."""
    return metadata.model_copy(update={
        "document_id": f"{metadata.document_id}-{part}",
        "policy_id": metadata.policy_id.replace("part_2", part),
        "title": metadata.title.replace("Part 2", part.replace("_", " ").title()),
    })


def test_two_version_questions_route_to_comparison(snapshot):
    from backend.rag.versions import resolve_compare_targets

    early, late = snapshot("2018-05-25").metadata, snapshot("2022-01-01").metadata
    for question in (
        (
            "What change was made to section 4 of the Data Protection Act 2018 Part 2 between its 2018-05-25 "
            "version and its 2022-01-01 version?"
        ),
        "What were the rules in the Data Protection Act 2018 Part 2 on 1 January 2022 and on 25 May 2018?",
    ):
        request = QueryRequest(question=question)
        assert classify(request) == QueryIntent.COMPARE
        targets, note = resolve_compare_targets(request, [early, late])
        assert targets == [early.document_id, late.document_id]  # earlier snapshot first
        assert "2018-05-25 and 2022-01-01" in note
    # One date is still an ordinary historical question
    assert classify(QueryRequest(question="What applied on 2018-05-25?")) == QueryIntent.HISTORICAL


def test_two_version_routing_asks_when_ambiguous_or_missing(snapshot):
    from backend.rag.versions import resolve_compare_targets

    early, late = snapshot("2018-05-25").metadata, snapshot("2022-01-01").metadata
    other_early, other_late = _family(early, "part_3"), _family(late, "part_3")
    documents = [early, late, other_early, other_late]
    # Two families have both snapshots and the question names neither part: ask
    vague = QueryRequest(question="What changed in the Data Protection Act 2018 between 2018-05-25 and 2022-01-01?")
    targets, note = resolve_compare_targets(vague, documents)
    assert targets == [] and "Several authorized documents" in note
    # Naming the part resolves it
    named = QueryRequest(question="What changed in Data Protection Act 2018 Part 3 between 2018-05-25 and 2022-01-01?")
    assert resolve_compare_targets(named, documents)[0] == [other_early.document_id, other_late.document_id]
    # A section number settles it when only one family contains that section
    by_section = QueryRequest(question="What changed to section 7 of the Data Protection Act 2018 between 2018-05-25 and 2022-01-01?")
    has_section_7 = {other_early.document_id, other_late.document_id}
    targets, _ = resolve_compare_targets(by_section, documents, lambda document: document.document_id in has_section_7)
    assert targets == [other_early.document_id, other_late.document_id]
    # Other dates in the wording are ignored when they are not snapshot labels
    extra = QueryRequest(question="What change was made to the bodies added on 6th April 2011 in Data Protection Act "
                                  "2018 Part 2 between its 2018-05-25 version and its 2022-01-01 version?")
    assert classify(extra) == QueryIntent.COMPARE
    assert resolve_compare_targets(extra, documents)[0] == [early.document_id, late.document_id]
    # A date with no snapshot lists the available ones
    missing = QueryRequest(question="What changed in Data Protection Act 2018 Part 2 between 2018-05-25 and 2019-01-01?")
    targets, note = resolve_compare_targets(missing, [early, late])
    assert targets == [] and "2018-05-25, 2022-01-01" in note


def test_two_version_routing_respects_access(tmp_path, snapshot):
    from backend.rag.versions import resolve_compare_targets

    registry = Registry(tmp_path / "app.db")
    registry.initialize()
    employee = User(user_id=uuid4().hex, username="employee", role=Role.EMPLOYEE)
    hr = User(user_id=uuid4().hex, username="hr", role=Role.HR)
    with registry.connection() as connection:
        connection.executemany(
            "INSERT INTO users VALUES (?, ?, ?, ?)", [(user.user_id, user.username, b"hash", user.role) for user in (employee, hr)]
        )
        for document in (snapshot("2018-05-25"), snapshot("2022-01-01")):
            meta = document.metadata
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (meta.document_id, meta.policy_id, meta.category, meta.model_dump_json(), document.model_dump_json()),
            )
    request = QueryRequest(question="What changed in Data Protection Act 2018 Part 2 between 2018-05-25 and 2022-01-01?")
    # Employees may not read data protection documents: nothing is resolved or revealed
    targets, note = resolve_compare_targets(request, registry.documents(employee))
    assert targets == [] and "No authorized document" in note
    assert len(resolve_compare_targets(request, registry.documents(hr))[0]) == 2


def test_comparison_focus_and_change_description(snapshot):
    from backend.rag.comparison import section_texts
    from backend.rag.versions import compare_focus
    from backend.rag.workflow import _describe_changes

    first = snapshot("2018-05-25", "7(1) Notice must be given within 92 days.\n\nI14 S. 7 in force at Royal Assent")
    second = snapshot("2022-01-01", "7(1) Notice must be given on or before 6 July.")
    texts = section_texts(first)
    assert compare_focus("What changed in paragraph 7 between ...", texts) == ["General processing"]
    assert compare_focus("What changed to 'General processing' between ...", texts) == ["General processing"]
    assert compare_focus("What changed in section 99 between ...", texts) == []
    rows, _, _ = compare_sections(first, second, [], None, ["General processing"])
    answer = _describe_changes(rows, first.metadata, second.metadata, "What changed in paragraph 7?")
    assert "Between the 2018-05-25 and 2022-01-01 versions" in answer
    assert "Earlier: “7(1) Notice must be given within 92 days.”" in answer
    assert "Later: “7(1) Notice must be given on or before 6 July.”" in answer
    assert "Royal Assent" not in answer  # editorial annotation left out


def test_comparison_aligns_renamed_headings_and_reports_editorial_changes():
    from backend.rag.comparison import _align
    from backend.rag.workflow import _describe_changes

    earlier = {
        "**Part 7** U.K.Appeals against Revenue decisions on tax / Right of appealU.K.": "35(1) An appeal may be brought.",
        "33Other definitionsU.K.": "(1) Definitions.",
    }
    later = {
        "**Part 7**U.K.[[F1](#commentary-key-0af8 \"View\")Reviews and appeals] / Right of appealU.K.": "35(1) An appeal may be brought.\n(e) a determination",
        "33[F2](#commentary-c1 \"View\")Other definitionsU.K.": "(1) Definitions.\n(6A) Sensitive processing.",
    }
    # A footnote link in the heading or a renamed parent heading is still the same section
    assert set(_align(earlier, later)) == set(earlier)

    first, second = "General processing", "General processing"
    rows = [ClauseComparison(
        section="186 CommencementE+W", status="modified", first=first, second=second,
        changes=["--- first", "+++ second", "+I2 S. 186 in force at 1.4.2012 by S.I. 2012/628"],
    )]
    meta = PolicyVersion(label="2012-01-15")
    early = type("M", (), {"version": meta, "title": "Localism Act 2011 - Part 8"})()
    late = type("M", (), {"version": PolicyVersion(label="2012-05-03"), "title": "Localism Act 2011 - Part 8"})()
    answer = _describe_changes(rows, early, late, "What changed to section 186?")
    assert "editorial notes differ" in answer and "Later note: “I2 S. 186 in force at 1.4.2012" in answer


def test_generator_retries_network_errors(monkeypatch):
    import httpx
    from groq import APIConnectionError

    from backend.rag import generation
    from backend.rag.generation import NETWORK_RETRIES, Generator

    monkeypatch.setattr(generation, "sleep", lambda seconds: None)
    request = httpx.Request("POST", "https://api.groq.com")

    class Fake:
        def __init__(self, failures):
            self.failures, self.calls = failures, 0

        def invoke(self, messages):
            self.calls += 1
            if self.failures:
                self.failures -= 1
                raise APIConnectionError(request=request)  # e.g. a DNS failure on the laptop
            return {"ok": True}

    generator = Generator(Settings(_env_file=None, groq_api_key="a", groq_model="m"))
    generator.__dict__["models"] = [Fake(2)]
    assert generator._invoke([]) == {"ok": True}
    down = Fake(100)
    generator.__dict__["models"] = [down]
    with pytest.raises(APIConnectionError):
        generator._invoke([])
    assert down.calls == NETWORK_RETRIES + 1


def test_vector_search_is_the_default_retrieval_mode():
    import inspect

    from backend.rag.workflow import Workflow

    assert QueryRequest(question="q").retrieval_mode == "vector"
    assert QueryRequest(question="q", retrieval_mode="hybrid").retrieval_mode == "hybrid"
    with pytest.raises(ValidationError):
        QueryRequest(question="q", retrieval_mode="bm25")
    assert inspect.signature(Workflow.ask).parameters["mode"].default == "vector"


def test_answers_are_readable_and_the_written_answer_is_grounded():
    from backend.rag.display import readable, readable_section
    from backend.rag.generation import grounded_answer
    from backend.schemas import Citation

    raw = (
        '(3)“Charity”—\n\n(a)in relation to England and Wales, has the meaning given by '
        '[[F1](#commentary-c21907921 "View the commentary text for this item")section 1(1) of the Charities Act 2011];'
    )
    assert readable(raw) == (
        "(3) “Charity”— (a) in relation to England and Wales, has the meaning given by "
        "section 1(1) of the Charities Act 2011;"
    )
    assert readable("74(1)The trustees must pay—U.K.") == "74(1) The trustees must pay—"
    assert readable("the U.K. economy") == "the U.K. economy"
    assert readable("(b). . . . . . . .") == "(b) … (text omitted)"
    assert readable_section("**Part 14** E+W+SGeneral exceptions / 194Charities: supplementaryE+W+S") == (
        "Part 14 General exceptions › 194 Charities: supplementary"
    )

    citation = Citation(
        chunk_id="c", document_id="d", policy_id="p", title="Equality Act 2010 - Part 14", version="2012-10-01",
        passage=1, quote="has the meaning given by section 1(1) of the Charities Act 2011",
    )
    question = "In which version was the definition of 'Charity' updated?"
    ok = "In the 2012-10-01 version, 'Charity' refers to section 1(1) of the Charities Act 2011."
    assert grounded_answer(ok, question, [citation]) == ok
    assert grounded_answer("It refers to the Charities Act 2006.", question, [citation]) == ""  # invented year
    assert grounded_answer("It does not refer to the Charities Act 2011.", question, [citation]) == ""  # negation


def test_model_routing_with_rule_fallback(monkeypatch):
    from unittest.mock import Mock

    from backend.rag.generation import Generator

    generator = Generator(Settings(_env_file=None, groq_api_key="k", groq_model="m"))
    question = "How does section 4 read now compared with back in 2018?"
    monkeypatch.setattr(generator, "_invoke", Mock(return_value={"parsed": {"intent": "compare"}, "raw": None}))
    assert generator.route(question) == "compare"
    monkeypatch.setattr(generator, "_invoke", Mock(side_effect=RuntimeError("rate limited")))
    assert generator.route(question) is None  # the workflow then uses classify()
    assert Generator(Settings(_env_file=None)).route(question) is None  # no key: no call


def test_routing_safeguards_and_one_date_comparison(snapshot):
    from backend.rag.versions import resolve_compare_targets
    from backend.rag.workflow import _route

    early, late = snapshot("2018-05-25").metadata, snapshot("2022-01-01").metadata
    two_dates = QueryRequest(question="What did section 4 say back in 2018-05-25 and then in 2022-01-01?")
    assert _route(two_dates, "historical") is QueryIntent.COMPARE  # two snapshot dates: always a comparison
    undated = QueryRequest(question="According to the Data Protection Act 2018 Part 2, what is processing?")
    assert _route(undated, "historical") is QueryIntent.QUESTION  # one version needs a date
    assert _route(undated, None) is classify(undated)  # model unavailable: rules
    assert _route(QueryRequest(question="Which snapshots do we hold?"), "list_versions") is QueryIntent.LIST_VERSIONS

    since = QueryRequest(question="How is the Data Protection Act 2018 Part 2 different now from 25 May 2018?")
    targets, note = resolve_compare_targets(since, [early, late])
    assert targets == [early.document_id, late.document_id] and "latest available" in note
