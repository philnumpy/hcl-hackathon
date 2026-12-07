"""FastAPI entry point for the policy evidence assistant."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.api.routes import router
from backend.config import get_settings
from backend.services.runtime import create_services


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.services = create_services(get_settings())
    yield


app = FastAPI(title="Policy Evidence Assistant", version="0.1.0", lifespan=lifespan)
app.include_router(router)


@app.middleware("http")
async def constrain_requests(request: Request, call_next):
    if request.method == "POST" and request.url.path == "/api/documents/upload":
        length = request.headers.get("content-length", "")
        if not length.isdecimal():
            return JSONResponse({"detail": "Content-Length is required for an upload"}, status_code=411)
        if int(length) > get_settings().max_upload_bytes + 64 * 1024:
            return JSONResponse({"detail": "Upload exceeds the size limit"}, status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response
