"""Optional lightweight Streamlit demo UI for Nexora Enterprise RAG Platform."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import requests
import streamlit as st

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
ALLOWED_DEPARTMENTS = ["general", "engineering", "hr", "finance", "legal"]


def validate_api_base_url(raw_url: str) -> str | None:
    """Ensure API Base URL uses http or https and includes a hostname."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


def extract_error_message(response: requests.Response) -> str:
    """Extract a safe human-readable error message from an API response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and payload.get("message"):
            return f"{response.status_code}: {payload['message']}"
    except ValueError:
        pass
    return f"HTTP {response.status_code} error from API."


def fetch_health(base_url: str) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = requests.get(f"{base_url}/health", timeout=5)
        if resp.status_code == 200:
            return True, resp.json()
        return False, extract_error_message(resp)
    except requests.RequestException as exc:
        return False, f"Unreachable ({type(exc).__name__})"


def main() -> None:
    st.set_page_config(
        page_title="Nexora — Enterprise Knowledge Assistant",
        layout="wide",
    )
    st.title("Nexora — Enterprise Knowledge Assistant")
    st.caption(
        "Hybrid RAG platform (FastEmbed + Qdrant + BM25 + RRF + FlashRank + OpenRouter)"
    )

    with st.sidebar:
        st.header("Connection & Scope")
        raw_base_url = st.text_input(
            "API Base URL",
            value="http://127.0.0.1:8000",
            help="URL of your running Nexora FastAPI server.",
        )
        demo_key = st.text_input(
            "X-Demo-Key",
            type="password",
            help="Shared API key configured in DEMO_API_KEY.",
        )
        department = st.selectbox(
            "Department Scope (X-Department)",
            options=ALLOWED_DEPARTMENTS,
            index=0,
        )

        st.divider()
        st.subheader("Service Health")
        base_url = validate_api_base_url(raw_base_url)
        if base_url is None:
            st.error("Enter a valid http:// or https:// API Base URL.")
        else:
            if st.button("Refresh Health", use_container_width=True):
                pass
            ok, health_data = fetch_health(base_url)
            if ok and isinstance(health_data, dict):
                status_val = health_data.get("status", "unknown")
                db_val = health_data.get("database", "unknown")
                if status_val == "ok" and db_val == "connected":
                    st.success(f"API: {status_val} | DB: {db_val}")
                else:
                    st.warning(f"API: {status_val} | DB: {db_val}")
                st.caption(
                    f"Env: {health_data.get('environment', '-')} | "
                    f"Version: {health_data.get('version', '-')}"
                )
            else:
                st.error(f"Health check failed: {health_data}")

    if base_url is None:
        st.stop()

    auth_headers = {
        "X-Demo-Key": demo_key,
        "X-Department": department,
    }

    tab_docs, tab_query = st.tabs(["Document Management", "Knowledge Search"])

    with tab_docs:
        st.subheader("Upload Knowledge Document")
        uploaded_file = st.file_uploader(
            "Choose a document (.pdf, .docx, .txt, .md — max 2 MB)",
            type=["pdf", "docx", "txt", "md"],
        )

        if st.button("Ingest Document", type="primary", disabled=uploaded_file is None):
            if not demo_key.strip():
                st.error("Please enter X-Demo-Key in the sidebar first.")
            elif uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                if len(raw_bytes) > MAX_UPLOAD_BYTES:
                    st.error(
                        f"File size ({len(raw_bytes):,} bytes) exceeds the 2 MB limit."
                    )
                else:
                    with st.spinner("Parsing, chunking, and indexing document..."):
                        try:
                            resp = requests.post(
                                f"{base_url}/ingest",
                                headers=auth_headers,
                                files={
                                    "file": (
                                        uploaded_file.name,
                                        raw_bytes,
                                        uploaded_file.type or "application/octet-stream",
                                    )
                                },
                                timeout=120,
                            )
                            if resp.status_code in (200, 201):
                                data = resp.json()
                                if data.get("already_exists"):
                                    st.info(
                                        f"already_exists: '{data['filename']}' was previously "
                                        f"indexed in '{data['department']}' "
                                        f"(chunks: {data['chunk_count']}, status: {data['status']})."
                                    )
                                else:
                                    st.success(
                                        f"Status: {data['status']} | Document ID: {data['document_id']} "
                                        f"| Chunks stored: {data['chunk_count']}"
                                    )
                            else:
                                st.error(extract_error_message(resp))
                        except requests.RequestException as exc:
                            st.error(f"Ingestion request failed: {type(exc).__name__}")

        st.divider()
        col_hdr, col_btn = st.columns([4, 1])
        with col_hdr:
            st.subheader(f"Indexed Documents ({department})")
        with col_btn:
            st.button("Refresh List", use_container_width=True)

        if demo_key.strip():
            try:
                list_resp = requests.get(
                    f"{base_url}/documents",
                    headers=auth_headers,
                    params={"limit": 50, "offset": 0},
                    timeout=15,
                )
                if list_resp.status_code == 200:
                    items = list_resp.json().get("items", [])
                    if items:
                        table_rows = [
                            {
                                "Filename": doc["filename"],
                                "Status": doc["status"],
                                "Chunks": doc["chunk_count"],
                                "Type": doc["file_type"],
                                "Size (bytes)": doc["file_size"],
                                "Department": doc["department"],
                                "Created At": doc["created_at"],
                                "Document ID": doc["id"],
                            }
                            for doc in items
                        ]
                        st.dataframe(table_rows, use_container_width=True, hide_index=True)
                    else:
                        st.info(f"No documents indexed yet in '{department}'.")
                else:
                    st.error(extract_error_message(list_resp))
            except requests.RequestException as exc:
                st.error(f"Unable to fetch documents: {type(exc).__name__}")
        else:
            st.info("Enter X-Demo-Key in the sidebar to view department documents.")

    with tab_query:
        st.subheader("Ask a Grounded Question")
        question = st.text_area(
            "Question",
            placeholder="e.g., How many days of paid annual leave do full-time employees accrue?",
            height=90,
        )
        top_k = st.slider("Max Evidence Passages (top_k)", min_value=1, max_value=4, value=4)

        if st.button("Search & Answer", type="primary"):
            if not demo_key.strip():
                st.error("Please enter X-Demo-Key in the sidebar first.")
            elif len(question.strip()) < 3:
                st.error("Please enter a question with at least 3 characters.")
            else:
                with st.spinner("Running hybrid retrieval, FlashRank reranking, and generation..."):
                    try:
                        q_resp = requests.post(
                            f"{base_url}/query",
                            headers={
                                **auth_headers,
                                "Content-Type": "application/json",
                            },
                            json={"question": question.strip(), "top_k": top_k},
                            timeout=60,
                        )
                        if q_resp.status_code != 200:
                            st.error(extract_error_message(q_resp))
                        else:
                            result = q_resp.json()
                            guard_triggered = bool(
                                result.get("hallucination_guard_triggered", False)
                            )
                            model_used = result.get("model") or "None (short-circuited before LLM)"
                            request_id = result.get("request_id") or "-"

                            if guard_triggered:
                                st.warning(
                                    "Hallucination Guard Triggered: Insufficient verified context "
                                    "found to support an answer. The LLM call was blocked or refused."
                                )
                                st.write(result.get("answer", ""))
                            else:
                                st.markdown("### Answer")
                                st.write(result.get("answer", ""))

                            st.caption(f"Model: {model_used} | Request ID: {request_id}")

                            citations = result.get("citations", [])
                            chunks_by_uid = {
                                ch["chunk_uid"]: ch
                                for ch in result.get("retrieved_chunks", [])
                                if "chunk_uid" in ch
                            }

                            st.markdown("### Source Citations")
                            if not citations:
                                st.info("No verified citations returned for this response.")
                            else:
                                for idx, cit in enumerate(citations, start=1):
                                    chunk_uid = cit.get("chunk_uid", "-")
                                    filename = cit.get("filename", "Unknown Document")
                                    page = cit.get("page_number")
                                    section = cit.get("section_title")
                                    score = cit.get("score")

                                    location_parts = []
                                    if page is not None:
                                        location_parts.append(f"Page {page}")
                                    if section:
                                        location_parts.append(f"Section: {section}")
                                    location_label = (
                                        " | ".join(location_parts)
                                        if location_parts
                                        else "Location: N/A"
                                    )

                                    header = f"[{idx}] {filename} ({location_label})"
                                    with st.expander(header, expanded=idx == 1):
                                        st.write(f"**Document:** {filename}")
                                        st.write(f"**Location:** {location_label}")
                                        st.write(f"**Chunk ID:** `{chunk_uid}`")
                                        if score is not None:
                                            st.write(f"**Reranker Score:** {score:.4f}")
                                        matched_chunk = chunks_by_uid.get(chunk_uid)
                                        if matched_chunk and matched_chunk.get("content"):
                                            st.text(matched_chunk["content"])
                    except requests.RequestException as exc:
                        st.error(f"Query request failed: {type(exc).__name__}")


if __name__ == "__main__":
    main()
