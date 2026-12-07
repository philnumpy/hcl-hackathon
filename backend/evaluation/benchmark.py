"""Run a reproducible retrieval comparison on held-out VersionQA-Legal questions."""

import csv
import random
import re
from collections import Counter, defaultdict
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median

from backend.rag.versions import normalize_title, snapshot_dates
from backend.rag.workflow import Workflow
from backend.schemas import EvaluationCase, EvaluationResult, QueryRequest, User

_WORD = re.compile(r"\w+")
_MULTIPART_CASE_TYPE = "content retrieval complex"


def load_cases(path: Path) -> list[EvaluationCase]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            EvaluationCase(
                case_id=sha256(f"{row['type']}\n{row['question']}".encode()).hexdigest()[:16],
                type=row["type"], question=row["question"], reference_answer=row["answer"],
            )
            for row in csv.DictReader(stream)
        ]


def sample_cases(
    cases: list[EvaluationCase], limit: int, seed: int, *, multipart_only: bool = False
) -> list[EvaluationCase]:
    groups: dict[str, list[EvaluationCase]] = defaultdict(list)
    for case in cases:
        groups[case.type].append(case)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    result = []
    while len(result) < limit and any(groups.values()):
        for case_type in sorted(groups):
            if groups[case_type]:
                result.append(groups[case_type].pop())
            if len(result) == limit:
                break
    if multipart_only:
        # Filter the sampled set so focused runs keep the same cases as the full benchmark.
        return [case for case in result if case.type.casefold() == _MULTIPART_CASE_TYPE]
    return result


def _token_f1(answer: str, reference: str) -> float:
    predicted = Counter(_WORD.findall(answer.casefold()))
    expected = Counter(_WORD.findall(reference.casefold()))
    denominator = sum(predicted.values()) + sum(expected.values())
    return 2 * sum((predicted & expected).values()) / denominator if denominator else 0.0


def _retrieval_scores(retrieved: list[str], gold: list[str], cutoff: int) -> dict[str, float | None]:
    if not gold:
        return {"precision_at_k": None, "recall_at_k": None, "mrr": None}
    expected = set(gold)
    hits = [position for position, key in enumerate(retrieved[:cutoff], 1) if key in expected]
    return {
        "precision_at_k": len(hits) / cutoff,
        "recall_at_k": len(hits) / len(expected),
        "mrr": 1 / hits[0] if hits else 0.0,
    }


def _mean_metric(rows: list[EvaluationResult], key: str) -> float | None:
    values = [row.metrics[key] for row in rows if row.metrics[key] is not None]
    return sum(values) / len(values) if values else None


def run_benchmark(
    workflow: Workflow, user: User, cases: list[EvaluationCase], limit: int, seed: int,
    *, multipart_only: bool = False,
) -> dict:
    if not cases:
        raise ValueError("The official evaluation set is empty")
    settings = workflow.retriever.settings
    revision = (settings.dataset_path / "REVISION").read_text(encoding="utf-8").strip()
    metadata = workflow.registry.documents(user)
    known_sources = list((settings.dataset_path / "corpus").rglob("*.md"))
    indexed_sources = [document for document in metadata if document.dataset_revision == revision]
    if len(indexed_sources) != len(known_sources):
        # The official CSV has no passage IDs or document IDs. Only select rows with
        # an identifiable indexed family and exact snapshot in development mode.
        names = [(normalize_title(doc.title), doc.version.label) for doc in indexed_sources if doc.version.label]
        eligible = []
        for case in cases:
            corpus = f"{case.question}\n{case.reference_answer}".casefold()
            dates = set(snapshot_dates(corpus))
            normalized = f" {normalize_title(corpus)} "
            matching_dates = {version for title, version in names if f" {title} " in normalized}
            if dates and dates.issubset(matching_dates):
                eligible.append(case)
        cases = eligible
    if not cases:
        raise ValueError("No benchmark questions can be matched to the indexed development subset")
    cases = sample_cases(cases, limit, seed, multipart_only=multipart_only)
    if not cases:
        raise ValueError("The sampled benchmark has no Content Retrieval Complex questions")

    runs: dict[str, list[dict]] = {}
    summary: dict[str, dict] = {}
    for mode in ("vector", "hybrid", "reranked"):
        results = []
        for case in cases:
            response = workflow.ask(user, QueryRequest(question=case.question), mode=mode)
            evidence = {chunk.citation.chunk_id: chunk.text for chunk in response.evidence}
            citation_validity = [
                item.chunk_id in evidence and (item.quote is None or item.quote in evidence[item.chunk_id])
                for item in response.citations
            ]
            active = response.status.value in {"answered", "conflict"}
            results.append(EvaluationResult(
                case_id=case.case_id,
                type=case.type,
                status=response.status,
                answer=response.answer,
                retrieved_chunk_ids=list(evidence),
                latency_ms=response.latency_ms,
                metrics={
                    "citation_validity": sum(citation_validity) / len(citation_validity) if citation_validity else None,
                    "answer_token_f1": _token_f1(response.answer, case.reference_answer) if active else None,
                    **_retrieval_scores(list(evidence), case.gold_chunk_ids, settings.final_top_k),
                },
            ))
        runs[mode] = [row.model_dump(mode="json") for row in results]
        times = sorted(row.latency_ms["total"] for row in results)
        summary[mode] = {
            "cases": len(results),
            "status_counts": dict(Counter(row.status.value for row in results)),
            "mean_answer_token_f1": _mean_metric(results, "answer_token_f1"),
            "mean_citation_validity": _mean_metric(results, "citation_validity"),
            "median_latency_ms": median(times),
            "p95_latency_ms": times[ceil(0.95 * len(times)) - 1],
            "precision_at_k": _mean_metric(results, "precision_at_k"),
            "recall_at_k": _mean_metric(results, "recall_at_k"),
            "mrr": _mean_metric(results, "mrr"),
        }
    return {
        "seed": seed,
        "sample_limit": limit,
        "multipart_only": multipart_only,
        "case_ids": [case.case_id for case in cases],
        "dataset_revision": revision,
        "index_profile": workflow.retriever.vectors.profile,
        "model": settings.groq_model,
        "summary": summary,
        "runs": runs,
    }
