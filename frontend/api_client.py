"""HTTP client for the Streamlit interface."""

import os

import httpx


class APIError(Exception):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class APIClient:
    def __init__(self, token: str | None = None) -> None:
        self.base_url = os.getenv("POLICY_API_URL", "http://127.0.0.1:8000").rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def call(self, method: str, path: str, **kwargs):
        try:
            response = httpx.request(
                method, f"{self.base_url}/api{path}", headers=self.headers, timeout=120, **kwargs
            )
        except httpx.HTTPError as exc:
            raise APIError(503, "The backend is unavailable or the request timed out.") from exc
        if not response.is_success:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            raise APIError(
                response.status_code,
                detail if isinstance(detail, str) else "The backend rejected the request.",
            )
        return response.json()
