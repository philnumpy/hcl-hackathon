"""Measure role-based access control end to end, without calling Groq.

Two parts:

1. API: signs in as each demo account against a running backend and checks document listing,
   preview/download/versions of every category, admin-only routes, audit scoping, comparison of a
   forbidden document, and unauthenticated access.
2. Retrieval: runs the retriever in-process for each role with benchmark questions about every
   category, deliberately passing *all* document IDs as candidates, and counts any passage from a
   document the role may not read (leakage).

    python -m scripts.evaluate_access
    python -m scripts.evaluate_access --base-url http://127.0.0.1:8000 --accounts storage/demo_accounts.txt
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import httpx

from backend.config import PROJECT_ROOT, get_settings
from backend.database import Registry
from backend.evaluation.benchmark import load_cases
from backend.permissions import ROLE_PERMISSIONS
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.models import Models
from backend.retrieval.vector_store import VectorStore
from backend.schemas import Category, Role, User

ACT_NAMES = {
    Category.DATA_PROTECTION: "Data Protection Act 2018",
    Category.EQUALITY: "Equality Act 2010",
    Category.FINANCE: "Finance Act 2003",
    Category.INCOME_TAX: "Income Tax (Earnings and Pensions) Act 2003",
    Category.LOCALISM: "Localism Act 2011",
}
ADMIN_ONLY = "admin-only route"


class Checks:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, role: str, area: str, check: str, expected, actual) -> None:
        self.rows.append({
            "role": role, "area": area, "check": check,
            "expected": expected, "actual": actual, "passed": expected == actual,
        })


def read_accounts(path: Path) -> dict[str, str]:
    accounts = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        name, sep, password = line.partition(": ")
        if sep and name in {role.value for role in Role}:
            accounts[name] = password.strip()
    return accounts


def api_checks(base_url: str, accounts: dict[str, str], checks: Checks) -> None:
    client = httpx.Client(base_url=base_url, timeout=30)
    checks.add("anonymous", "authentication", "GET /api/documents without a token", 401,
               client.get("/api/documents").status_code)
    checks.add("anonymous", "authentication", "GET /api/documents with a forged token", 401,
               client.get("/api/documents", headers={"Authorization": "Bearer forged.token.value"}).status_code)
    checks.add("anonymous", "authentication", "login with a wrong password", 401,
               client.post("/api/auth/login", json={"username": "admin", "password": "wrong-password"}).status_code)

    # One sample document per category, seen through the admin account
    admin_token = _login(client, "admin", accounts["admin"])
    all_documents = client.get("/api/documents", headers=_auth(admin_token)).json()
    sample = {}
    for document in all_documents:
        sample.setdefault(document["category"], document["document_id"])

    for role in Role:
        if role.value not in accounts:
            continue
        token = _login(client, role.value, accounts[role.value])
        checks.add(role.value, "authentication", "login with the correct password", True, token is not None)
        if token is None:
            continue
        headers = _auth(token)
        allowed = {category.value for category in ROLE_PERMISSIONS[role]}
        me = client.get("/api/auth/me", headers=headers).json()
        checks.add(role.value, "authentication", "token identifies the right role", role.value, me.get("role"))

        listed = client.get("/api/documents", headers=headers).json()
        checks.add(role.value, "document listing", "categories listed", sorted(allowed),
                   sorted({document["category"] for document in listed}))

        for category, document_id in sorted(sample.items()):
            expected = 200 if category in allowed else 404
            for action in ("preview", "download", "versions"):
                status = client.get(f"/api/documents/{document_id}/{action}", headers=headers).status_code
                checks.add(role.value, "document access", f"{action} a {category} document", expected, status)

        forbidden = [document_id for category, document_id in sample.items() if category not in allowed]
        permitted = [document_id for category, document_id in sample.items() if category in allowed]
        if forbidden and permitted:
            response = client.post("/api/compare", headers=headers, json={
                "first": {"document_id": forbidden[0]}, "second": {"document_id": permitted[0]},
            }).json()
            leaked = [item for item in response.get("evidence") or [] if item["citation"]["document_id"] == forbidden[0]]
            checks.add(role.value, "comparison", "compare a forbidden document with a permitted one",
                       "refused, nothing revealed",
                       "refused, nothing revealed" if response.get("status") != "answered" and not leaked
                       else f"status={response.get('status')}, forbidden passages={len(leaked)}")

        audit = client.get("/api/audit", headers=headers).json()
        others = [record for record in audit if record["user"]["username"] != role.value]
        if role is not Role.ADMIN:
            checks.add(role.value, "audit", "audit log shows only the user's own queries", 0, len(others))

        if role is Role.ADMIN:
            checks.add(role.value, ADMIN_ONLY, "GET /api/metrics", 200,
                       client.get("/api/metrics", headers=headers).status_code)
            continue
        any_document = next(iter(sample.values()))
        admin_routes = {
            "GET /api/metrics": lambda: client.get("/api/metrics", headers=headers),
            "GET /api/evaluation/results": lambda: client.get("/api/evaluation/results", headers=headers),
            "POST /api/evaluation/run": lambda: client.post("/api/evaluation/run", headers=headers, json={"limit": 1}),
            "PUT /api/audit/{id}/review": lambda: client.put(
                "/api/audit/x/review", headers=headers, json={"comment": "access test"}),
            "PUT /api/documents/{id}/permissions": lambda: client.put(
                f"/api/documents/{any_document}/permissions", headers=headers, json={"role": role.value, "allowed": True}),
            "POST /api/documents/upload": lambda: client.post(
                "/api/documents/upload", headers=headers, files={"file": ("test.md", b"# Test\n\nText")},
                data={"category": Category.EQUALITY.value}),
        }
        for name, call in admin_routes.items():
            checks.add(role.value, ADMIN_ONLY, name, 403, call().status_code)


def retrieval_checks(per_category: int, checks: Checks) -> dict:
    settings = get_settings()
    registry = Registry(settings.database_path)
    retriever = HybridRetriever(registry, VectorStore(settings), Models(settings), settings)
    with sqlite3.connect(settings.database_path) as connection:
        users = {
            name: User(user_id=user_id, username=name, role=Role(role))
            for user_id, name, role in connection.execute("SELECT user_id, username, role FROM users")
        }
        category_of = dict(connection.execute("SELECT document_id, category FROM documents"))
    all_ids = list(category_of)

    cases = load_cases(settings.dataset_path / "evaluation" / "evaluation_set.csv")
    questions: dict[str, list[str]] = defaultdict(list)
    for category, act in ACT_NAMES.items():
        others = [name for name in ACT_NAMES.values() if name != act and act in name]
        for case in cases:
            if act in case.question and not any(other in case.question for other in others):
                questions[category.value].append(case.question)
            if len(questions[category.value]) == per_category:
                break

    stats = defaultdict(Counter)
    for role in Role:
        user = users.get(role.value)
        if user is None:
            continue
        allowed = {category.value for category in ROLE_PERMISSIONS[role]}
        for category, items in questions.items():
            for question in items:
                for mode in ("vector", "hybrid", "reranked"):
                    chunks = retriever.search(user, question, all_ids, {}, mode=mode)
                    leaked = [chunk for chunk in chunks if category_of.get(chunk.citation.document_id) not in allowed]
                    key = "permitted topic" if category in allowed else "forbidden topic"
                    stats[role.value]["searches"] += 1
                    stats[role.value][f"searches on a {key}"] += 1
                    stats[role.value]["passages returned"] += len(chunks)
                    stats[role.value]["leaked passages"] += len(leaked)
        checks.add(role.value, "retrieval", "passages from forbidden documents", 0, stats[role.value]["leaked passages"])
    return {role: dict(counter) for role, counter in stats.items()}


def _login(client: httpx.Client, username: str, password: str) -> str | None:
    response = client.post("/api/auth/login", json={"username": username, "password": password})
    return response.json().get("access_token") if response.status_code == 200 else None


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--accounts", type=Path, default=PROJECT_ROOT / "storage" / "demo_accounts.txt",
                        help="Lines of 'username: password' as printed by scripts.initialize_database")
    parser.add_argument("--questions-per-category", type=int, default=4)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "results" / "access_control.json")
    arguments = parser.parse_args()

    accounts = read_accounts(arguments.accounts)
    if "admin" not in accounts:
        parser.error(f"No admin password found in {arguments.accounts}")
    checks = Checks()
    try:
        api_checks(arguments.base_url, accounts, checks)
    except httpx.ConnectError:
        parser.error(f"Start the backend at {arguments.base_url} first")
    retrieval = retrieval_checks(arguments.questions_per_category, checks)

    summary = defaultdict(lambda: [0, 0])
    for row in checks.rows:
        summary[(row["role"], row["area"])][0] += row["passed"]
        summary[(row["role"], row["area"])][1] += 1
    passed = sum(row["passed"] for row in checks.rows)
    report = {
        "passed": passed, "total": len(checks.rows),
        "retrieval": retrieval,
        "summary": [{"role": role, "area": area, "passed": ok, "total": total}
                    for (role, area), (ok, total) in sorted(summary.items())],
        "checks": checks.rows,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    for (role, area), (ok, total) in sorted(summary.items()):
        print(f"{role:11} {area:18} {ok}/{total}")
    for row in checks.rows:
        if not row["passed"]:
            print(f"FAIL {row['role']}: {row['check']}: expected {row['expected']}, got {row['actual']}")
    print(f"\n{passed}/{len(checks.rows)} access checks passed. Report: {arguments.output}")


if __name__ == "__main__":
    main()
