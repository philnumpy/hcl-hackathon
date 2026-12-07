"""HTTP routes and authentication dependencies for the policy evidence assistant."""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.evaluation.benchmark import load_cases, run_benchmark
from backend.ingestion.documents import read_upload
from backend.schemas import (
    AnswerResponse,
    AuditRecord,
    AuthenticationRequest,
    Category,
    CompareRequest,
    DocumentMetadata,
    FeedbackRequest,
    PolicyVersion,
    QueryRequest,
    Role,
    SourceDocument,
    TokenResponse,
    User,
)
from backend.services.runtime import Services

router = APIRouter(prefix="/api")
bearer = HTTPBearer(auto_error=False)


def services(request: Request) -> Services:
    return request.app.state.services


ServiceDependency = Annotated[Services, Depends(services)]


def session(
    context: ServiceDependency,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> tuple[User, str]:
    try:
        identity = context.auth.identify(credentials.credentials) if credentials else None
    except RuntimeError as exc:
        raise HTTPException(503, "Local authentication is not configured") from exc
    if identity is None:
        raise HTTPException(401, "Sign in to continue", headers={"WWW-Authenticate": "Bearer"})
    return identity


def current_user(identity: Annotated[tuple[User, str], Depends(session)]) -> User:
    return identity[0]


UserDependency = Annotated[User, Depends(current_user)]


def admin(user: UserDependency) -> User:
    if user.role is not Role.ADMIN:
        raise HTTPException(403, "Administrator access required")
    return user


@router.get("/health")
def health() -> dict:
    return {"status": "ready"}


@router.post("/auth/login", response_model=TokenResponse)
def login(credentials: AuthenticationRequest, context: ServiceDependency):
    try:
        token = context.auth.login(credentials)
    except RuntimeError as exc:
        raise HTTPException(503, "Local authentication is not configured") from exc
    if token is None:
        raise HTTPException(401, "Invalid username or password")
    return token


@router.get("/auth/me")
def me(user: UserDependency) -> User:
    return user


@router.post("/auth/logout")
def logout(identity: Annotated[tuple[User, str], Depends(session)], context: ServiceDependency) -> dict:
    context.auth.logout(identity[1])
    return {"status": "signed_out"}


@router.get("/documents", response_model=list[DocumentMetadata])
def list_documents(context: ServiceDependency, user: UserDependency):
    return context.registry.documents(user)


@router.get("/documents/{document_id}/versions", response_model=list[DocumentMetadata])
def versions(document_id: str, context: ServiceDependency, user: UserDependency):
    scope = context.registry.documents(user)
    selected = next((document for document in scope if document.document_id == document_id), None)
    if selected is None:
        raise HTTPException(404, "Document unavailable")
    return [document for document in scope if document.policy_id == selected.policy_id]


@router.get("/documents/{document_id}/preview", response_model=SourceDocument)
def preview(document_id: str, context: ServiceDependency, user: UserDependency):
    source = context.registry.document_source(user, document_id)
    if source is None:
        raise HTTPException(404, "Document unavailable")
    return source


@router.get("/documents/{document_id}/download", response_class=PlainTextResponse)
def download(document_id: str, context: ServiceDependency, user: UserDependency) -> PlainTextResponse:
    source = preview(document_id, context, user)
    return PlainTextResponse(
        "\n\n".join(block.text for block in source.blocks),
        headers={"Content-Disposition": 'attachment; filename="source-extract.txt"'},
    )


@router.post("/documents/upload")
async def upload(
    context: ServiceDependency,
    user: Annotated[User, Depends(admin)],
    file: Annotated[UploadFile, File()],
    category: Annotated[Category, Form()],
    title: Annotated[str | None, Form(max_length=250)] = None,
    version: Annotated[str | None, Form(max_length=80)] = None,
) -> dict:
    limit = context.settings.max_upload_bytes
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, "Upload exceeds the size limit")
    try:
        document = await run_in_threadpool(
            read_upload, file.filename or "", content, category, title, PolicyVersion(label=version), limit,
        )
    except ValueError as exc:
        raise HTTPException(422, "The file is invalid or contains no extractable text") from exc
    try:
        count = await run_in_threadpool(context.index.ingest, document)
    except Exception as exc:
        raise HTTPException(503, "Indexing is unavailable. Check the local model and index settings.") from exc
    return {"document": document.metadata, "status": "indexed" if count else "already_indexed", "chunks": count}


class PermissionUpdate(BaseModel):
    role: Role
    allowed: bool


@router.put("/documents/{document_id}/permissions")
def permissions(
    document_id: str, update: PermissionUpdate, context: ServiceDependency, user: Annotated[User, Depends(admin)],
) -> dict:
    if not context.registry.set_document_permission(document_id, update.role, update.allowed):
        raise HTTPException(404, "Document unavailable")
    return {"status": "updated"}


@router.post("/chat")
def chat(request: QueryRequest, context: ServiceDependency, user: UserDependency) -> AnswerResponse:
    return context.workflow.ask(user, request, mode=request.retrieval_mode)


@router.post("/compare")
def compare(request: CompareRequest, context: ServiceDependency, user: UserDependency) -> AnswerResponse:
    return context.workflow.compare(user, request)


@router.get("/audit", response_model=list[AuditRecord])
def audit(context: ServiceDependency, user: UserDependency):
    return context.registry.audit_records(user)


@router.post("/feedback")
def feedback(request: FeedbackRequest, context: ServiceDependency, user: UserDependency) -> dict:
    if not context.registry.save_feedback(user, request):
        raise HTTPException(404, "Query unavailable")
    return {"status": "recorded"}


class ReviewRequest(BaseModel):
    comment: str = Field(min_length=1, max_length=2000)


@router.put("/audit/{query_id}/review")
def review(
    query_id: str, request: ReviewRequest, context: ServiceDependency, user: Annotated[User, Depends(admin)],
) -> dict:
    if not context.registry.save_review(user, query_id, request.comment):
        raise HTTPException(404, "Query unavailable")
    return {"status": "recorded"}


class RunRequest(BaseModel):
    limit: int = Field(default=30, ge=1, le=50)
    seed: int = 42
    multipart_only: bool = False


def _evaluation_job(context: Services, user: User, request: RunRequest, scope: frozenset[str]) -> None:
    try:
        cases = load_cases(context.settings.dataset_path / "evaluation" / "evaluation_set.csv")
        result = run_benchmark(
            context.workflow, user, cases, request.limit, request.seed, multipart_only=request.multipart_only,
        )
        report = {"status": "complete", **result}
    except Exception:
        report = {"status": "error", "detail": "Check the indexed corpus and evaluation configuration."}
    with context.evaluation_lock:
        context.evaluations[user.user_id] = (scope, report)


@router.post("/evaluation/run", status_code=202)
def start_evaluation(
    request: RunRequest, tasks: BackgroundTasks, context: ServiceDependency,
    user: Annotated[User, Depends(admin)],
) -> dict:
    scope = frozenset(document.document_id for document in context.registry.documents(user))
    if not scope:
        raise HTTPException(409, "Build the index before starting evaluation")
    with context.evaluation_lock:
        current = context.evaluations.get(user.user_id)
        if current and current[1]["status"] == "running":
            raise HTTPException(409, "An evaluation is already running")
        context.evaluations[user.user_id] = (scope, {"status": "running"})
    tasks.add_task(_evaluation_job, context, user, request, scope)
    return {"status": "running"}


@router.get("/evaluation/results")
def evaluation_results(context: ServiceDependency, user: Annotated[User, Depends(admin)]) -> dict:
    with context.evaluation_lock:
        current = context.evaluations.get(user.user_id)
    if current is None:
        return {"status": "idle"}
    snapshot, report = current
    allowed = {document.document_id for document in context.registry.documents(user)}
    if not snapshot.issubset(allowed):
        raise HTTPException(404, "Evaluation unavailable")
    return report


@router.get("/metrics")
def metrics(context: ServiceDependency, user: Annotated[User, Depends(admin)]) -> dict:
    return evaluation_results(context, user).get("summary", {})
