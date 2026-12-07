"""Shared types for ingestion, retrieval, generation and the API."""

from datetime import date, datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

import numpy as np
import pandas as pd
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, field_validator


class Role(StrEnum):
    EMPLOYEE = "employee"
    HR = "hr"
    FINANCE = "finance"
    COMPLIANCE = "compliance"
    ADMIN = "admin"


class Category(StrEnum):
    DATA_PROTECTION = "data_protection_act_2018"
    EQUALITY = "equality_act_2010"
    FINANCE = "finance_act_2003"
    INCOME_TAX = "income_tax_earnings_pensions_act_2003"
    LOCALISM = "localism_act_2011"


class QueryIntent(StrEnum):
    QUESTION = "question"
    HISTORICAL = "historical"
    LIST_VERSIONS = "list_versions"
    COMPARE = "compare"


class ResponseStatus(StrEnum):
    ANSWERED = "answered"
    CONFLICT = "conflict"
    INSUFFICIENT = "insufficient_evidence"
    CLARIFICATION = "clarification_required"
    ERROR = "error"


class ComparisonStatus(StrEnum):
    UNCHANGED = "unchanged"
    MODIFIED = "modified"
    ONLY_IN_FIRST = "only_in_first"
    ONLY_IN_SECOND = "only_in_second"


def _optional_scalar(value: object) -> object:
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


class User(BaseModel):
    user_id: str
    username: str
    role: Role


class AuthenticationRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=72)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: User


class PolicyVersion(BaseModel):
    label: str | None = None
    snapshot_date: date | None = None
    effective_date: date | None = None
    approval_status: str | None = None

    @field_validator("label", mode="before")
    @classmethod
    def normalize_label(cls, value: object) -> object:
        value = _optional_scalar(value)
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, str):
            return value.strip() or None
        return value

    @field_validator("snapshot_date", "effective_date", mode="before")
    @classmethod
    def normalize_date(cls, value: object) -> object:
        value = _optional_scalar(value)
        return value.date() if isinstance(value, datetime) else value


class DocumentMetadata(BaseModel):
    document_id: str
    policy_id: str
    title: str = Field(min_length=1)
    category: Category
    version: PolicyVersion = Field(default_factory=PolicyVersion)
    source_url: AnyHttpUrl | None = None
    source_name: str
    dataset_revision: str | None = None
    content_digest: str

    @field_validator("document_id", "policy_id", mode="before")
    @classmethod
    def normalize_id(cls, value: object) -> object:
        return str(value) if isinstance(value, UUID) else value


class SourceBlock(BaseModel):
    text: str = Field(min_length=1)
    section: str | None = None
    page: int | None = Field(default=None, ge=1)


class SourceDocument(BaseModel):
    metadata: DocumentMetadata
    blocks: list[SourceBlock] = Field(min_length=1)


class Citation(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    version: str | None = None
    page: int | None = None
    section: str | None = None
    passage: int = Field(ge=1)
    source_url: AnyHttpUrl | None = None
    quote: str | None = None
    question_part: int | None = Field(default=None, ge=1)


class RetrievedChunk(BaseModel):
    text: str
    citation: Citation
    score: float | None = Field(default=None, allow_inf_nan=False)


class ComparisonTarget(BaseModel):
    document_id: str


class CompareRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    first: ComparisonTarget
    second: ComparisonTarget
    clause: str | None = Field(default=None, max_length=250)


class QueryRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=1500)
    policy_id: str | None = Field(default=None, max_length=160)
    version: str | None = Field(default=None, max_length=80)
    # Plain vector search is the evaluated default (benchmark run 3); hybrid adds BM25 keywords
    # with reciprocal rank fusion, reranked also applies the cross-encoder.
    retrieval_mode: Literal["vector", "hybrid", "reranked"] = "vector"


class ClauseComparison(BaseModel):
    section: str
    status: ComparisonStatus
    first: str | None = None
    second: str | None = None
    changes: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    query_id: str
    status: ResponseStatus
    intent: QueryIntent
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[RetrievedChunk] = Field(default_factory=list)
    comparison: list[ClauseComparison] = Field(default_factory=list)
    versions: list[DocumentMetadata] = Field(default_factory=list)
    version_decision: str | None = None
    latency_ms: dict[str, float] = Field(default_factory=dict)
    token_usage: dict[str, int] = Field(default_factory=dict)
    retrieval_mode: str | None = None


class FeedbackRequest(BaseModel):
    query_id: str
    helpful: bool
    comment: str | None = Field(default=None, max_length=2000)


class AuditRecord(BaseModel):
    query_id: str
    user: User
    timestamp: datetime
    response: AnswerResponse
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    feedback: FeedbackRequest | None = None
    reviewer_comment: str | None = Field(default=None, max_length=2000)
    error_code: str | None = None


class EvaluationCase(BaseModel):
    case_id: str
    type: str
    question: str
    reference_answer: str
    gold_chunk_ids: list[str] = Field(default_factory=list)


class EvaluationResult(BaseModel):
    case_id: str
    type: str
    status: ResponseStatus
    latency_ms: dict[str, float] = Field(default_factory=dict)
    answer: str
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, float | None] = Field(default_factory=dict)
