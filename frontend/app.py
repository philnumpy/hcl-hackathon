"""Streamlit entry point and navigation for the policy evidence assistant."""

import streamlit as st

from frontend.api_client import APIClient, APIError
from frontend.views.pages import audit, chat, comparison, evaluation, explore, login


def main() -> None:
    st.set_page_config(page_title="Policy Evidence Assistant", layout="wide")
    if not st.session_state.get("token"):
        st.title("Policy Evidence Assistant")
        login()
        return
    client = APIClient(st.session_state.token)
    try:
        user = client.call("GET", "/auth/me")
        with st.sidebar:
            st.write(f"{user['username']} · {user['role']}")
            if st.button("Sign out"):
                client.call("POST", "/auth/logout")
                st.session_state.clear()
                st.rerun()
            pages = ["Chat Assistant", "Policy Comparison", "Document Explorer", "Audit and Feedback"]
            if user["role"] == "admin":
                pages.append("Evaluation Dashboard")
            page = st.radio("Go to", pages, label_visibility="collapsed")
        st.title(page)
        if page in {"Chat Assistant", "Policy Comparison", "Document Explorer"}:
            documents = client.call("GET", "/documents")
            if page == "Chat Assistant":
                chat(client, user, documents)
            elif page == "Policy Comparison":
                comparison(client, documents)
            else:
                explore(client, user, documents)
        elif page == "Evaluation Dashboard":
            evaluation(client)
        else:
            audit(client, user)
    except APIError as exc:
        if exc.status_code == 401:
            st.session_state.clear()
            st.rerun()
        st.error(str(exc))


if __name__ == "__main__":
    main()
