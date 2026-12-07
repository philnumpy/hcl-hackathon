"""Streamlit views for sign-in, chat, comparisons, documents, evaluation and audit."""

import streamlit as st

from backend.rag.display import readable, readable_section
from frontend.api_client import APIClient, APIError


def document_label(document: dict) -> str:
    version = document["version"]["label"] or "Unknown version"
    return f"{document['title']} · {version}"


def document_choice(documents: list[dict], label: str, key: str) -> dict:
    by_id = {document["document_id"]: document for document in documents}
    selected = st.selectbox(label, list(by_id), format_func=lambda key: document_label(by_id[key]), key=key)
    return by_id[selected]


def login() -> None:
    with st.form("login"):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        signed_in = st.form_submit_button("Sign in", type="primary")
    if signed_in:
        try:
            result = APIClient().call("POST", "/auth/login", json={"username": username, "password": password})
        except APIError as exc:
            st.error(str(exc))
        else:
            st.session_state.token = result["access_token"]
            st.rerun()


def show_answer(response: dict) -> None:
    guidance = {
        "conflict": st.warning,
        "insufficient_evidence": st.info,
        "clarification_required": st.info,
        "error": st.error,
    }
    guidance.get(response["status"], st.markdown)(response["answer"])
    if response["version_decision"]:
        st.caption(response["version_decision"])
    if response["versions"]:
        with st.expander("Selected sources"):
            st.dataframe(
                [{
                    "Document": doc["title"],
                    "Version": doc["version"]["label"],
                    "Snapshot date": doc["version"]["snapshot_date"],
                    "Effective date": doc["version"]["effective_date"],
                    "Approval status": doc["version"]["approval_status"] or "Unknown",
                } for doc in response["versions"]],
                hide_index=True,
            )
    if response["evidence"]:
        with st.expander(f"Supporting passages ({len(response['evidence'])})"):
            quoted = {citation["chunk_id"] for citation in response["citations"]}
            for chunk in response["evidence"]:
                citation = chunk["citation"]
                name = f"{citation['title']} · {citation['version'] or 'Unknown version'}"
                st.write(name)
                location = readable_section(citation["section"]) or (
                    f"Page {citation['page']}" if citation["page"] else f"Passage {citation['passage']}"
                )
                source_status = " · Cited" if citation["chunk_id"] in quoted else ""
                st.caption(f"{location}{source_status} · {citation['chunk_id']}")
                st.text("\n".join(filter(None, (readable(line) for line in chunk["text"].splitlines()))))
                if citation["source_url"]:
                    st.link_button("Original source", citation["source_url"])
    total = response.get("latency_ms", {}).get("total")
    if total is not None:
        mode = response.get("retrieval_mode")
        detail = f" · {mode} retrieval" if mode and response.get("evidence") else ""
        st.caption(f"Response time {total / 1000:.2f} s{detail}")


def chat(client: APIClient, user: dict, documents: list[dict]) -> None:
    by_policy = {document["policy_id"]: document["title"] for document in documents}
    selected = st.selectbox(
        "Policy family", [None, *sorted(by_policy)],
        format_func=lambda policy: by_policy.get(policy, "All authorized policies"),
    )
    labels = sorted({
        doc["version"]["label"] for doc in documents
        if doc["policy_id"] == selected and doc["version"]["label"]
    }, reverse=True)
    selected_version = st.selectbox(
        "Version", [None, *labels], format_func=lambda label: label or "Latest eligible version"
    )
    compare_modes = st.toggle(
        "Also answer with hybrid search",
        help="Vector search is the default. Hybrid adds keyword (BM25) matching; the two answers are shown side by side.",
    )
    history = client.call("GET", "/audit")
    questions = st.session_state.setdefault("questions", {})
    pairs = st.session_state.setdefault("mode_pairs", {})  # vector query ID -> hybrid query ID
    responses = {record["response"]["query_id"]: record["response"] for record in history}
    paired = set(pairs.values())
    for record in reversed(history):
        response = record["response"]
        if (
            record["user"]["user_id"] != user["user_id"]
            or response["intent"] == "compare"
            or response["query_id"] in paired
            or response["query_id"] not in questions  # this session's conversation only; older answers are in Audit
        ):
            continue
        question = questions.get(response["query_id"])
        if question:
            with st.chat_message("user"):
                st.text(question)
        with st.chat_message("assistant"):
            other = responses.get(pairs.get(response["query_id"], ""))
            if other:
                left, right = st.columns(2)
                with left:
                    st.markdown("**Vector search** (default)")
                    show_answer(response)
                with right:
                    st.markdown("**Hybrid search** (vector + keyword)")
                    show_answer(other)
            else:
                show_answer(response)
    question = st.chat_input("Ask about a policy or version", max_chars=1500)
    if question:
        body = {"question": question, "policy_id": selected, "version": selected_version}
        with st.spinner("Finding evidence…"):
            response = client.call("POST", "/chat", json={**body, "retrieval_mode": "vector"})
            questions[response["query_id"]] = question
            if compare_modes:
                hybrid = client.call("POST", "/chat", json={**body, "retrieval_mode": "hybrid"})
                pairs[response["query_id"]] = hybrid["query_id"]
        st.rerun()


def comparison(client: APIClient, documents: list[dict]) -> None:
    if len(documents) < 2:
        st.info("Two authorized document versions are required.")
        return
    first_column, second_column = st.columns(2)
    with first_column:
        first = document_choice(documents, "First document", "compare_first")
    with second_column:
        second = document_choice(
            [doc for doc in documents if doc["document_id"] != first["document_id"]],
            "Second document", "compare_second",
        )
    clause = st.text_input("Section or topic", max_chars=250)
    if st.button("Compare sources", type="primary"):
        response = client.call("POST", "/compare", json={
            "first": {"document_id": first["document_id"]},
            "second": {"document_id": second["document_id"]},
            "clause": clause or None,
        })
        for row in response["comparison"]:
            with st.expander(f"{row['section']} · {row['status'].replace('_', ' ')}"):
                left, right = st.columns(2)
                with left:
                    st.caption(document_label(first))
                    st.text(row["first"] or "No matching heading")
                with right:
                    st.caption(document_label(second))
                    st.text(row["second"] or "No matching heading")
                if row["changes"]:
                    st.code("\n".join(row["changes"]), language="diff")
        show_answer(response)


def explore(client: APIClient, user: dict, documents: list[dict]) -> None:
    categories = sorted({document["category"] for document in documents})
    category = st.selectbox("Category", [None, *categories], format_func=lambda value: value or "All categories")
    filtered = [document for document in documents if category is None or document["category"] == category]
    if filtered:
        selected = document_choice(filtered, "Document", "explore_doc")
        doc_id = selected["document_id"]
        versions = client.call("GET", f"/documents/{doc_id}/versions")
        st.caption("Available versions · " + ", ".join(doc["version"]["label"] or "Unknown" for doc in versions))
        if selected["source_url"]:
            st.link_button("Original source", selected["source_url"])
        if st.toggle("Show preview"):
            source = client.call("GET", f"/documents/{doc_id}/preview")
            text = "\n\n".join(block["text"] for block in source["blocks"])
            st.text(text)
        if user["role"] == "admin":
            with st.form("access"):
                role = st.selectbox("Role", ["employee", "hr", "finance", "compliance", "admin"])
                allowed = st.checkbox("Allow within the role's existing category permissions", value=True)
                if st.form_submit_button("Save document permission"):
                    client.call("PUT", f"/documents/{doc_id}/permissions", json={"role": role, "allowed": allowed})
                    st.rerun()
    else:
        st.info("No authorized documents match this filter.")

    if user["role"] == "admin":
        with st.form("upload", clear_on_submit=True):
            file = st.file_uploader("Upload a document", type=["pdf", "docx", "txt", "md", "markdown"])
            access_category = st.selectbox("Assignment category", [
                "data_protection_act_2018", "equality_act_2010", "finance_act_2003",
                "income_tax_earnings_pensions_act_2003", "localism_act_2011",
            ])
            title = st.text_input("Document title", max_chars=250)
            version = st.text_input("Version label", max_chars=80)
            if st.form_submit_button("Index document", type="primary") and file:
                with st.spinner("Extracting and indexing…"):
                    result = client.call(
                        "POST", "/documents/upload", files={"file": (file.name, file.getvalue(), file.type)},
                        data={"category": access_category, "title": title, "version": version},
                    )
                st.session_state.upload_notice = f"{result['status'].replace('_', ' ').capitalize()} · {result['chunks']} new passages"
                st.rerun()
        if message := st.session_state.pop("upload_notice", None):
            st.success(message)


def evaluation(client: APIClient) -> None:
    with st.form("benchmark"):
        seed = st.number_input("Random seed", value=42, step=1)
        limit = st.slider("Maximum questions", min_value=1, max_value=50, value=30)
        multipart_only = st.checkbox("Evaluate only complex content questions from the sample")
        if st.form_submit_button("Run benchmark", type="primary"):
            client.call(
                "POST", "/evaluation/run",
                json={"seed": seed, "limit": limit, "multipart_only": multipart_only},
            )
    st.button("Refresh results")
    report = client.call("GET", "/evaluation/results")
    if report["status"] == "running":
        st.info("The benchmark is running. Refresh to check progress.")
    elif report["status"] == "error":
        st.error(report["detail"])
    elif report["status"] == "complete":
        st.dataframe([{"Configuration": name, **metrics} for name, metrics in report["summary"].items()])
        mode = st.selectbox("Configuration", list(report["runs"]))
        st.dataframe(report["runs"][mode], hide_index=True)
    else:
        st.info("Run the official evaluation to compare retrieval settings.")


def audit(client: APIClient, user: dict) -> None:
    records = client.call("GET", "/audit")
    if not records:
        st.info("No authorized query records are available.")
        return
    by_id = {record["query_id"]: record for record in records}
    query_id = st.selectbox(
        "Query", list(by_id), format_func=lambda key: f"{by_id[key]['timestamp']} · {by_id[key]['response']['status']}"
    )
    record = by_id[query_id]
    show_answer(record["response"])
    with st.expander("Audit details"):
        st.json(record, expanded=False)
    if record["user"]["user_id"] == user["user_id"]:
        previous = record["feedback"] or {}
        with st.form("feedback"):
            helpful = st.checkbox("The evidence was helpful", value=previous.get("helpful", False))
            comment = st.text_area("Feedback", value=previous.get("comment") or "", max_chars=2000)
            if st.form_submit_button("Save feedback"):
                client.call("POST", "/feedback", json={"query_id": query_id, "helpful": helpful, "comment": comment})
                st.success("Feedback recorded.")
    if user["role"] == "admin":
        with st.form("review"):
            review = st.text_area("Reviewer comment", value=record["reviewer_comment"] or "", max_chars=2000)
            if st.form_submit_button("Save review") and review.strip():
                client.call("PUT", f"/audit/{query_id}/review", json={"comment": review})
                st.success("Review recorded.")
