"""Polished Streamlit demo workspace for Nexora Enterprise Hybrid RAG Platform."""

from __future__ import annotations

from datetime import datetime
import html
import json
import os
from pathlib import Path
import time
from typing import Any
from urllib.parse import urlparse

import requests
import streamlit as st

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
ALLOWED_DEPARTMENTS = ["general", "engineering", "hr", "finance", "legal"]
STATUS_FILTER_OPTIONS = [
    "ALL",
    "INDEXED",
    "FAILED",
    "PENDING",
    "PARSED",
    "CHUNKS_STORED",
    "VECTORS_UPSERTED",
]
LOCAL_API_URL = "http://127.0.0.1:8000"
RENDER_API_URL = "https://nexora-enterprise-rag-platform.onrender.com"
EVAL_RESULTS_PATH = Path(__file__).resolve().parent.parent / "eval" / "eval_results.json"

DEPARTMENT_PROMPTS: dict[str, list[str]] = {
    "engineering": [
        "How is ERR-K8S-409 resolved?",
        "What does SOC2-CC6.1 require for production access?",
        "What is the corporate vacation carryover limit?",
    ],
    "hr": [
        "How many days of paid annual leave do full-time employees accrue?",
        "How are unused vacation days handled at year-end?",
        "How is ERR-K8S-409 resolved?",
    ],
    "finance": [
        "What is the approval policy under FIN-EXP-204?",
        "What receipts are required for expense reimbursement?",
        "What is the Kubernetes Helm rollback procedure?",
    ],
    "legal": [
        "What is the retention period for financial audit records?",
        "How long must customer contracts be retained?",
        "What is the reimbursement cap for team meals?",
    ],
    "general": [
        "Summarize the key policies available in this knowledge base.",
        "What compliance controls or escalation rules are documented?",
        "What is the CEO's personal phone number?",
    ],
}

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .nexora-hero {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.92));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
        color: #f8fafc;
    }
    .nexora-hero-top {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.75rem;
    }
    .nexora-title {
        font-size: 1.55rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        color: #f8fafc;
    }
    .nexora-subtitle {
        font-size: 0.9rem;
        color: #cbd5e1;
        margin: 0.3rem 0 0 0;
    }
    .nexora-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .nexora-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(148, 163, 184, 0.28);
        background: rgba(15, 23, 42, 0.55);
        color: #e2e8f0;
    }
    .pill-ok {
        border-color: rgba(34, 197, 94, 0.45);
        background: rgba(22, 163, 74, 0.18);
        color: #86efac;
    }
    .pill-warn {
        border-color: rgba(245, 158, 11, 0.45);
        background: rgba(217, 119, 6, 0.2);
        color: #fde68a;
    }
    .pill-err {
        border-color: rgba(239, 68, 68, 0.45);
        background: rgba(220, 38, 38, 0.2);
        color: #fca5a5;
    }
    .pill-dept {
        border-color: rgba(56, 189, 248, 0.45);
        background: rgba(14, 165, 233, 0.18);
        color: #7dd3fc;
    }
    .nexora-card {
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        margin-bottom: 0.75rem;
        background: rgba(15, 23, 42, 0.04);
    }
    .nexora-cit-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.4rem;
    }
    .nexora-cit-title {
        font-weight: 600;
        font-size: 0.94rem;
    }
    .nexora-score-badge {
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.15rem 0.5rem;
        border-radius: 6px;
        background: rgba(14, 165, 233, 0.14);
        border: 1px solid rgba(14, 165, 233, 0.35);
    }
    .nexora-meta-line {
        font-size: 0.8rem;
        opacity: 0.82;
        margin-bottom: 0.45rem;
    }
    .nexora-chunk-box {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.82rem;
        line-height: 1.48;
        white-space: pre-wrap;
        padding: 0.7rem 0.85rem;
        border-radius: 8px;
        border: 1px solid rgba(148, 163, 184, 0.22);
        background: rgba(15, 23, 42, 0.05);
    }
    .nexora-guard-banner {
        border-radius: 10px;
        padding: 0.8rem 1rem;
        border: 1px solid rgba(245, 158, 11, 0.45);
        background: rgba(245, 158, 11, 0.1);
        margin-bottom: 0.65rem;
    }
</style>
"""


def validate_api_base_url(raw_url: str) -> str | None:
    """Ensure API Base URL uses http or https and includes a valid netloc."""
    cleaned = raw_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


def extract_error_message(response: requests.Response) -> str:
    """Extract a structured error message and request_id from an API response."""
    req_id = response.headers.get("X-Request-ID")
    suffix = f" (request_id: {req_id})" if req_id else ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            msg = payload.get("message") or payload.get("detail")
            err_req_id = payload.get("request_id") or req_id
            suffix = f" (request_id: {err_req_id})" if err_req_id else ""
            if msg:
                return f"HTTP {response.status_code}: {msg}{suffix}"
    except ValueError:
        pass
    return f"HTTP {response.status_code} error from API.{suffix}"


def format_bytes(num_bytes: int) -> str:
    """Format byte size into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def format_timestamp(raw_ts: str | None) -> str:
    """Render ISO timestamps concisely."""
    if not raw_ts:
        return "-"
    try:
        dt = datetime.fromisoformat(raw_ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return raw_ts


def init_session_state() -> None:
    """Initialize persistent UI state across Streamlit reruns."""
    env_demo_key = os.getenv("NEXORA_DEMO_KEY", "")
    defaults: dict[str, Any] = {
        "api_preset": "Integrated Backend (Default)",
        "custom_api_url": os.getenv("NEXORA_API_URL", LOCAL_API_URL),
        "demo_key": env_demo_key,
        "admin_key": "",
        "department": "engineering",
        "health_state": None,
        "auth_state": None,
        "docs_cache": None,
        "docs_offset": 0,
        "docs_limit": 25,
        "docs_status_filter": "ALL",
        "docs_search": "",
        "chat_history_by_dept": {},
        "pending_question": None,
        "last_ingest_results": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def api_headers(
    demo_key: str,
    department: str,
    *,
    admin_key: str = "",
    json_body: bool = False,
) -> dict[str, str]:
    headers = {
        "X-Demo-Key": demo_key,
        "X-Department": department,
    }
    if admin_key.strip():
        headers["X-Admin-Key"] = admin_key.strip()
    if json_body:
        headers["Content-Type"] = "application/json"
    return headers


def fetch_health(base_url: str) -> dict[str, Any]:
    """Call GET /health and measure round-trip latency."""
    started = time.perf_counter()
    try:
        resp = requests.get(f"{base_url}/health", timeout=20)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if resp.status_code == 200:
            data = resp.json()
            return {
                "ok": True,
                "data": data,
                "latency_ms": round(elapsed_ms, 1),
                "server_ms": resp.headers.get("X-Process-Time-Ms"),
                "error": None,
            }
        return {
            "ok": False,
            "data": None,
            "latency_ms": round(elapsed_ms, 1),
            "server_ms": resp.headers.get("X-Process-Time-Ms"),
            "error": extract_error_message(resp),
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "data": None,
            "latency_ms": None,
            "server_ms": None,
            "error": f"Unreachable ({type(exc).__name__})",
        }


def fetch_auth_check(
    base_url: str,
    demo_key: str,
    department: str,
    admin_key: str = "",
) -> dict[str, Any]:
    """Verify X-Demo-Key, optional X-Admin-Key, and X-Department via GET /auth-check."""
    if not demo_key.strip():
        return {
            "ok": False,
            "data": None,
            "error": "Enter X-Demo-Key to authenticate.",
        }
    try:
        resp = requests.get(
            f"{base_url}/auth-check",
            headers=api_headers(demo_key, department, admin_key=admin_key),
            timeout=20,
        )
        if resp.status_code == 200:
            return {"ok": True, "data": resp.json(), "error": None}
        return {"ok": False, "data": None, "error": extract_error_message(resp)}
    except requests.RequestException as exc:
        return {"ok": False, "data": None, "error": f"Auth check failed ({type(exc).__name__})"}


def fetch_documents(
    base_url: str,
    demo_key: str,
    department: str,
    *,
    status_filter: str,
    limit: int,
    offset: int,
) -> dict[str, Any]:
    """Fetch paginated documents for the active department."""
    if not demo_key.strip():
        return {"ok": False, "items": [], "total": 0, "error": "Enter X-Demo-Key in the sidebar."}

    params: dict[str, Any] = {"limit": limit, "offset": offset}
    if status_filter != "ALL":
        params["status"] = status_filter

    try:
        resp = requests.get(
            f"{base_url}/documents",
            headers=api_headers(demo_key, department),
            params=params,
            timeout=25,
        )
        if resp.status_code == 200:
            payload = resp.json()
            return {
                "ok": True,
                "items": payload.get("items", []),
                "total": int(payload.get("total", 0)),
                "error": None,
            }
        return {"ok": False, "items": [], "total": 0, "error": extract_error_message(resp)}
    except requests.RequestException as exc:
        return {
            "ok": False,
            "items": [],
            "total": 0,
            "error": f"Unable to fetch documents ({type(exc).__name__}).",
        }


def delete_document_request(
    base_url: str,
    demo_key: str,
    department: str,
    document_id: str,
    admin_key: str = "",
) -> dict[str, Any]:
    """Call DELETE /documents/{document_id} within the active department scope."""
    try:
        resp = requests.delete(
            f"{base_url}/documents/{document_id}",
            headers=api_headers(demo_key, department, admin_key=admin_key),
            timeout=30,
        )
        if resp.status_code == 200:
            return {"ok": True, "data": resp.json(), "error": None}
        return {"ok": False, "data": None, "error": extract_error_message(resp)}
    except requests.RequestException as exc:
        return {"ok": False, "data": None, "error": f"Delete request failed ({type(exc).__name__})."}


def run_query_request(
    base_url: str,
    demo_key: str,
    department: str,
    question: str,
    top_k: int,
) -> dict[str, Any]:
    """Execute POST /query and capture response metadata and latency."""
    started = time.perf_counter()
    try:
        resp = requests.post(
            f"{base_url}/query",
            headers=api_headers(demo_key, department, json_body=True),
            json={"question": question.strip(), "top_k": top_k},
            timeout=90,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)
        if resp.status_code == 200:
            return {
                "ok": True,
                "data": resp.json(),
                "client_ms": elapsed_ms,
                "server_ms": resp.headers.get("X-Process-Time-Ms"),
                "error": None,
            }
        if resp.status_code == 429:
            return {
                "ok": False,
                "data": None,
                "client_ms": elapsed_ms,
                "server_ms": resp.headers.get("X-Process-Time-Ms"),
                "error": "Rate limit reached (POST /query is limited to 5 requests/minute). Wait a few seconds and retry.",
            }
        return {
            "ok": False,
            "data": None,
            "client_ms": elapsed_ms,
            "server_ms": resp.headers.get("X-Process-Time-Ms"),
            "error": extract_error_message(resp),
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "data": None,
            "client_ms": None,
            "server_ms": None,
            "error": f"Query request failed ({type(exc).__name__}).",
        }


def render_hero_header(base_url: str | None, department: str) -> None:
    """Render top workspace header with live API, DB, Auth, and Department pills."""
    health = st.session_state.get("health_state")
    auth = st.session_state.get("auth_state")

    if health and health.get("ok"):
        hdata = health["data"]
        db_status = hdata.get("database", "unknown")
        if hdata.get("status") == "ok" and db_status == "connected":
            api_pill = '<span class="nexora-pill pill-ok">API &amp; DB Online</span>'
        else:
            api_pill = f'<span class="nexora-pill pill-warn">API Degraded (DB: {html.escape(str(db_status))})</span>'
    elif health and not health.get("ok"):
        api_pill = '<span class="nexora-pill pill-err">API Unreachable</span>'
    else:
        api_pill = '<span class="nexora-pill pill-warn">Status Unchecked</span>'

    if auth and auth.get("ok"):
        adata = auth["data"] or {}
        if adata.get("admin_required") and not adata.get("admin_authorized", True):
            auth_pill = '<span class="nexora-pill pill-ok">Demo Ready (Read-Only)</span>'
        elif adata.get("admin_required") and adata.get("admin_authorized"):
            auth_pill = '<span class="nexora-pill pill-ok">Admin Unlocked</span>'
        else:
            auth_pill = '<span class="nexora-pill pill-ok">Key Verified</span>'
    elif st.session_state.get("demo_key", "").strip():
        auth_pill = '<span class="nexora-pill pill-warn">Auth Unverified</span>'
    else:
        auth_pill = '<span class="nexora-pill pill-err">No API Key</span>'

    dept_pill = f'<span class="nexora-pill pill-dept">Scope: {html.escape(department.upper())}</span>'

    st.markdown(
        f"""
        <div class="nexora-hero">
          <div class="nexora-hero-top">
            <div>
              <p class="nexora-title">Nexora — Enterprise Knowledge Workspace</p>
              <p class="nexora-subtitle">
                Hybrid Dense + BM25 (RRF) &bull; FlashRank Refusal Gate &bull; Department-Isolated Grounded Citations
              </p>
            </div>
            <div class="nexora-badges">
              {api_pill}
              {auth_pill}
              {dept_pill}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str | None, str, str, str]:
    """Render connection, auth verification, department scoping, and health panel."""
    env_demo_configured = bool(os.getenv("NEXORA_DEMO_KEY", "").strip())

    with st.sidebar:
        st.header("Workspace Scope")

        prev_dept = st.session_state.get("department", "engineering")
        department = st.selectbox(
            "Department Scope (X-Department)",
            options=ALLOWED_DEPARTMENTS,
            index=ALLOWED_DEPARTMENTS.index(prev_dept) if prev_dept in ALLOWED_DEPARTMENTS else 0,
            key="department",
            help="Strictly isolates document ingestion, document listing, and RAG retrieval.",
        )

        if env_demo_configured:
            st.success("Public Demo Session Active")
            demo_key = st.session_state.get("demo_key", "")
        else:
            demo_key = st.text_input(
                "X-Demo-Key",
                type="password",
                key="demo_key",
                help="Shared API key configured in DEMO_API_KEY.",
            )

        admin_key = st.text_input(
            "X-Admin-Key (Optional — Upload / Delete)",
            type="password",
            key="admin_key",
            help="Required for document ingestion and deletion when ADMIN_API_KEY is enabled.",
        )

        with st.expander("Advanced: API Endpoint", expanded=False):
            preset = st.radio(
                "API Target",
                options=["Integrated Backend (Default)", "Live Render API", "Custom URL"],
                key="api_preset",
                horizontal=False,
            )
            if preset == "Integrated Backend (Default)":
                raw_base_url = os.getenv("NEXORA_API_URL", LOCAL_API_URL)
            elif preset == "Live Render API":
                raw_base_url = RENDER_API_URL
            else:
                raw_base_url = st.text_input(
                    "Custom API Base URL",
                    key="custom_api_url",
                    placeholder="https://your-nexora-api.onrender.com",
                )
            if env_demo_configured:
                override_demo = st.text_input(
                    "Override X-Demo-Key",
                    type="password",
                    key="demo_key",
                    help="Overrides pre-configured NEXORA_DEMO_KEY.",
                )
                demo_key = override_demo

        base_url = validate_api_base_url(raw_base_url)
        if base_url is None:
            st.error("Enter a valid http:// or https:// API URL.")

        # Auto-refresh status once on initial load or when URL/department/keys change.
        last_conn_sig = (base_url, department, bool(demo_key.strip()), admin_key.strip())
        if base_url is not None and st.session_state.get("_last_conn_sig") != last_conn_sig:
            st.session_state["_last_conn_sig"] = last_conn_sig
            st.session_state["health_state"] = fetch_health(base_url)
            if demo_key.strip():
                st.session_state["auth_state"] = fetch_auth_check(
                    base_url, demo_key, department, admin_key
                )
                st.session_state["docs_cache"] = None
            else:
                st.session_state["auth_state"] = None

        if st.button("Verify Connection & Auth", use_container_width=True, type="primary"):
            if base_url is not None:
                with st.spinner("Checking /health and /auth-check..."):
                    st.session_state["health_state"] = fetch_health(base_url)
                    st.session_state["auth_state"] = fetch_auth_check(
                        base_url, demo_key, department, admin_key
                    )
                    st.session_state["docs_cache"] = None

        st.divider()
        st.subheader("Live Service Status")

        health = st.session_state.get("health_state")
        if health is None:
            st.info("Click 'Verify Connection & Auth' to check status.")
        elif health["ok"]:
            hdata = health["data"]
            status_val = hdata.get("status", "unknown")
            db_val = hdata.get("database", "unknown")
            if status_val == "ok" and db_val == "connected":
                st.success(f"API: {status_val} | DB: {db_val}")
            else:
                st.warning(f"API: {status_val} | DB: {db_val}")
            st.caption(
                f"Env: `{hdata.get('environment', '-')}` | "
                f"v`{hdata.get('version', '-')}` | "
                f"RTT: `{health.get('latency_ms', '-')} ms`"
            )
        else:
            st.error(f"Health failed: {health['error']}")

        auth = st.session_state.get("auth_state")
        if auth is not None:
            if auth["ok"]:
                adata = auth["data"]
                mode_label = (
                    "Admin Unlocked"
                    if not adata.get("admin_required") or adata.get("admin_authorized")
                    else "Read-Only Demo"
                )
                st.success(f"Scope: '{adata.get('department', department)}' ({mode_label})")
            else:
                st.error(auth["error"])

        st.divider()
        st.caption(
            "**Rate Limits:** `POST /ingest` 3/min &bull; `POST /query` 5/min\n\n"
            "Note: Render free tier cold starts can take 30–50s on the first request."
        )

    return base_url, demo_key, admin_key, department


def render_citation_card(idx: int, cit: dict[str, Any], matched_chunk: dict[str, Any] | None) -> None:
    """Render an individual grounded citation card with metadata and passage text."""
    filename = html.escape(str(cit.get("filename", "Unknown Document")))
    chunk_uid = html.escape(str(cit.get("chunk_uid", "-")))
    page = cit.get("page_number")
    section = cit.get("section_title")
    score = cit.get("score")

    loc_parts: list[str] = []
    if page is not None:
        loc_parts.append(f"Page {html.escape(str(page))}")
    if section:
        loc_parts.append(f"Section: {html.escape(str(section))}")
    loc_label = " &bull; ".join(loc_parts) if loc_parts else "Location: N/A"

    score_html = (
        f'<span class="nexora-score-badge">FlashRank: {float(score):.4f}</span>'
        if score is not None
        else ""
    )

    st.markdown(
        f"""
        <div class="nexora-card">
          <div class="nexora-cit-header">
            <span class="nexora-cit-title">[{idx}] {filename}</span>
            {score_html}
          </div>
          <div class="nexora-meta-line">{loc_label} &bull; <code>{chunk_uid}</code></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if matched_chunk and matched_chunk.get("content"):
        with st.expander(f"Inspect evidence passage [{idx}]", expanded=idx == 1):
            st.markdown(
                f'<div class="nexora-chunk-box">{html.escape(str(matched_chunk["content"]))}</div>',
                unsafe_allow_html=True,
            )


def render_assistant_result(entry: dict[str, Any]) -> None:
    """Render a single Q&A response entry with guardrails, latency, and citations."""
    result = entry["response"]
    guard_triggered = bool(result.get("hallucination_guard_triggered", False))
    model_used = result.get("model")
    request_id = result.get("request_id") or "-"
    client_ms = entry.get("client_ms")
    server_ms = entry.get("server_ms")

    if guard_triggered:
        reason = (
            "Short-circuited before LLM call (reranker relevance below threshold or no indexed context)."
            if not model_used
            else "Refused by groundedness / citation validation check after generation."
        )
        st.markdown(
            f"""
            <div class="nexora-guard-banner">
              <strong>Hallucination Guard Triggered</strong><br/>
              <span style="font-size:0.88rem;">{html.escape(reason)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write(result.get("answer", ""))
    else:
        st.write(result.get("answer", ""))

    citations = result.get("citations", [])
    retrieved_chunks = result.get("retrieved_chunks", [])

    meta_parts = [
        f"Model: `{model_used or 'short-circuited'}`",
        f"Citations: `{len(citations)}`",
    ]
    if server_ms:
        meta_parts.append(f"API time: `{server_ms} ms`")
    if client_ms is not None:
        meta_parts.append(f"Total RTT: `{client_ms} ms`")
    meta_parts.append(f"Request ID: `{request_id}`")
    st.caption(" | ".join(meta_parts))

    chunks_by_uid = {
        ch["chunk_uid"]: ch
        for ch in retrieved_chunks
        if isinstance(ch, dict) and ch.get("chunk_uid")
    }
    cited_uids = {c.get("chunk_uid") for c in citations if isinstance(c, dict)}

    if citations:
        st.markdown("**Verified Citations**")
        for idx, cit in enumerate(citations, start=1):
            uid = cit.get("chunk_uid", "")
            render_citation_card(idx, cit, chunks_by_uid.get(uid))

    uncited_chunks = [ch for ch in retrieved_chunks if ch.get("chunk_uid") not in cited_uids]
    if uncited_chunks:
        with st.expander(f"Additional retrieved passages not cited ({len(uncited_chunks)})"):
            for ch in uncited_chunks:
                fname = html.escape(str(ch.get("filename", "Unknown")))
                uid = html.escape(str(ch.get("chunk_uid", "-")))
                score = ch.get("score")
                score_str = f" | score: {float(score):.4f}" if score is not None else ""
                st.markdown(f"**{fname}** (`{uid}`{score_str})")
                st.markdown(
                    f'<div class="nexora-chunk-box">{html.escape(str(ch.get("content", "")))}</div>',
                    unsafe_allow_html=True,
                )


def render_query_tab(base_url: str, demo_key: str, department: str) -> None:
    """Render Knowledge Assistant Q&A workspace."""
    history_map: dict[str, list[dict[str, Any]]] = st.session_state["chat_history_by_dept"]
    dept_history = history_map.setdefault(department, [])

    col_title, col_topk, col_clear = st.columns([5, 2, 1.5])
    with col_title:
        st.subheader(f"Knowledge Assistant ({department})")
        st.caption("Answers are strictly grounded in indexed department documents with verified chunk citations.")
    with col_topk:
        top_k = st.slider(
            "Top-K Passages",
            min_value=1,
            max_value=4,
            value=4,
            help="Backend reranks top 8 RRF candidates down to min(top_k, 4) passages.",
        )
    with col_clear:
        st.write("")
        if st.button("Clear Chat", use_container_width=True, disabled=not dept_history):
            history_map[department] = []
            st.rerun()

    # Sample prompt chips for quick exploration
    sample_prompts = DEPARTMENT_PROMPTS.get(department, DEPARTMENT_PROMPTS["general"])
    st.caption("Quick test prompts:")
    chip_cols = st.columns(len(sample_prompts))
    for idx, prompt_text in enumerate(sample_prompts):
        with chip_cols[idx]:
            if st.button(prompt_text, key=f"chip_{department}_{idx}", use_container_width=True):
                st.session_state["pending_question"] = prompt_text

    # Display conversation history for this department
    if not dept_history:
        st.info(
            f"Ask a question scoped to **{department}**, or click one of the quick test prompts above."
        )
    else:
        for entry in dept_history:
            with st.chat_message("user"):
                st.write(entry["question"])
            with st.chat_message("assistant"):
                render_assistant_result(entry)

    typed_question = st.chat_input(
        f"Ask a question in '{department}' (min 3 chars)...",
        key=f"chat_input_{department}",
    )
    question_to_run = typed_question or st.session_state.pop("pending_question", None)

    if question_to_run:
        cleaned_q = question_to_run.strip()
        if not demo_key.strip():
            st.error("Please enter `X-Demo-Key` in the sidebar before querying.")
            return
        if len(cleaned_q) < 3:
            st.error("Please enter a question with at least 3 characters.")
            return

        with st.chat_message("user"):
            st.write(cleaned_q)

        with st.chat_message("assistant"):
            with st.spinner("Running hybrid retrieval, FlashRank reranking, and grounded generation..."):
                outcome = run_query_request(base_url, demo_key, department, cleaned_q, top_k)

            if not outcome["ok"]:
                st.error(outcome["error"])
            else:
                entry = {
                    "question": cleaned_q,
                    "response": outcome["data"],
                    "client_ms": outcome["client_ms"],
                    "server_ms": outcome["server_ms"],
                }
                dept_history.append(entry)
                render_assistant_result(entry)


def render_documents_tab(
    base_url: str,
    demo_key: str,
    admin_key: str,
    department: str,
) -> None:
    """Render Document Vault (multi-file upload + paginated corpus explorer)."""
    auth = st.session_state.get("auth_state")
    adata = (auth or {}).get("data") or {}
    write_locked = bool(adata.get("admin_required") and not adata.get("admin_authorized", True))

    st.subheader(f"Document Ingestion ({department})")
    if write_locked:
        st.info(
            "Read-Only Public Demo: You can browse indexed documents and test Q&A freely. "
            "Enter `X-Admin-Key` in the sidebar to upload or delete documents."
        )
    else:
        st.caption(
            "Upload `.pdf`, `.docx`, `.txt`, or `.md` files (max 2 MB each). "
            "Note: `POST /ingest` is rate-limited to 3 uploads/minute."
        )

        uploaded_files = st.file_uploader(
            "Drop knowledge documents here",
            type=["pdf", "docx", "txt", "md"],
            accept_multiple_files=True,
            key=f"uploader_{department}",
        )

        if uploaded_files:
            preview_rows = [
                {
                    "Filename": f.name,
                    "Size": format_bytes(len(f.getvalue())),
                    "Within 2 MB Limit": len(f.getvalue()) <= MAX_UPLOAD_BYTES and len(f.getvalue()) > 0,
                }
                for f in uploaded_files
            ]
            st.dataframe(preview_rows, use_container_width=True, hide_index=True)

        if st.button(
            f"Ingest {len(uploaded_files)} File(s)" if uploaded_files else "Ingest Document(s)",
            type="primary",
            disabled=not uploaded_files,
        ):
            if not demo_key.strip():
                st.error("Please enter `X-Demo-Key` in the sidebar first.")
            elif uploaded_files:
                results_log: list[dict[str, str]] = []
                progress = st.progress(0.0, text="Starting ingestion...")
                total_files = len(uploaded_files)

                for idx, uploaded in enumerate(uploaded_files, start=1):
                    raw_bytes = uploaded.getvalue()
                    if len(raw_bytes) == 0:
                        results_log.append(
                            {"Filename": uploaded.name, "Outcome": "Error", "Detail": "File is empty."}
                        )
                    elif len(raw_bytes) > MAX_UPLOAD_BYTES:
                        results_log.append(
                            {
                                "Filename": uploaded.name,
                                "Outcome": "Error",
                                "Detail": f"Exceeds 2 MB limit ({format_bytes(len(raw_bytes))}).",
                            }
                        )
                    else:
                        progress.progress(
                            (idx - 1) / total_files,
                            text=f"Ingesting {uploaded.name} ({idx}/{total_files})...",
                        )
                        try:
                            resp = requests.post(
                                f"{base_url}/ingest",
                                headers=api_headers(demo_key, department, admin_key=admin_key),
                                files={
                                    "file": (
                                        uploaded.name,
                                        raw_bytes,
                                        uploaded.type or "application/octet-stream",
                                    )
                                },
                                timeout=120,
                            )
                            if resp.status_code in (200, 201):
                                data = resp.json()
                                if data.get("already_exists"):
                                    results_log.append(
                                        {
                                            "Filename": data["filename"],
                                            "Outcome": "Deduplicated (already_exists)",
                                            "Detail": f"{data['chunk_count']} chunks | ID: {data['document_id']}",
                                        }
                                    )
                                else:
                                    results_log.append(
                                        {
                                            "Filename": data["filename"],
                                            "Outcome": f"Indexed ({data['status']})",
                                            "Detail": f"{data['chunk_count']} chunks | ID: {data['document_id']}",
                                        }
                                    )
                            elif resp.status_code == 429:
                                results_log.append(
                                    {
                                        "Filename": uploaded.name,
                                        "Outcome": "Rate Limited (429)",
                                        "Detail": "POST /ingest allows 3/min. Retry remaining files after 60s.",
                                    }
                                )
                            else:
                                results_log.append(
                                    {
                                        "Filename": uploaded.name,
                                        "Outcome": f"Failed ({resp.status_code})",
                                        "Detail": extract_error_message(resp),
                                    }
                                )
                        except requests.RequestException as exc:
                            results_log.append(
                                {
                                    "Filename": uploaded.name,
                                    "Outcome": "Network Error",
                                    "Detail": type(exc).__name__,
                                }
                            )
                    progress.progress(idx / total_files, text=f"Processed {idx}/{total_files} file(s).")

                st.session_state["last_ingest_results"] = results_log
                st.session_state["docs_cache"] = None

        if st.session_state.get("last_ingest_results"):
            with st.expander("Latest Ingestion Run Summary", expanded=True):
                st.dataframe(
                    st.session_state["last_ingest_results"],
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()
    st.subheader(f"Department Knowledge Base ({department})")

    if not demo_key.strip():
        st.info("Enter `X-Demo-Key` in the sidebar to inspect department documents.")
        return

    f_col1, f_col2, f_col3, f_col4 = st.columns([2, 2.5, 1.5, 1.5])
    with f_col1:
        status_filter = st.selectbox(
            "Status Filter",
            options=STATUS_FILTER_OPTIONS,
            key="docs_status_filter",
        )
    with f_col2:
        search_text = st.text_input(
            "Filter by Filename",
            key="docs_search",
            placeholder="e.g., runbook or policy",
        )
    with f_col3:
        page_size = st.selectbox(
            "Page Size",
            options=[10, 25, 50, 100],
            index=1,
            key="docs_limit",
        )
    with f_col4:
        st.write("")
        if st.button("Refresh List", use_container_width=True):
            st.session_state["docs_cache"] = None

    offset = int(st.session_state.get("docs_offset", 0))
    cache_key = (base_url, department, status_filter, page_size, offset, demo_key)
    cached = st.session_state.get("docs_cache")

    if not cached or cached.get("key") != cache_key:
        docs_result = fetch_documents(
            base_url,
            demo_key,
            department,
            status_filter=status_filter,
            limit=page_size,
            offset=offset,
        )
        st.session_state["docs_cache"] = {"key": cache_key, "result": docs_result}
    else:
        docs_result = cached["result"]

    if not docs_result["ok"]:
        st.error(docs_result["error"])
        return

    items: list[dict[str, Any]] = docs_result["items"]
    total = docs_result["total"]

    # Clamp offset if filter reduced total
    if total > 0 and offset >= total:
        st.session_state["docs_offset"] = 0
        st.session_state["docs_cache"] = None
        st.rerun()

    indexed_count = sum(1 for d in items if d.get("status") == "INDEXED")
    failed_count = sum(1 for d in items if d.get("status") == "FAILED")
    total_chunks = sum(int(d.get("chunk_count", 0)) for d in items)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total in Scope", total)
    m2.metric("Indexed (Page)", indexed_count)
    m3.metric("Failed (Page)", failed_count)
    m4.metric("Chunks (Page)", total_chunks)

    filtered_items = [
        d
        for d in items
        if not search_text.strip()
        or search_text.strip().lower() in str(d.get("filename", "")).lower()
    ]

    if not filtered_items:
        st.info(f"No documents match the current filters in '{department}'.")
    else:
        table_rows = [
            {
                "Filename": doc.get("filename"),
                "Status": doc.get("status"),
                "Chunks": doc.get("chunk_count"),
                "Type": doc.get("file_type"),
                "Size": format_bytes(int(doc.get("file_size", 0))),
                "Updated": format_timestamp(doc.get("updated_at")),
                "Document ID": doc.get("id"),
            }
            for doc in filtered_items
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        failed_docs = [doc for doc in filtered_items if doc.get("error_message")]
        if failed_docs:
            with st.expander(f"Error Diagnostics ({len(failed_docs)} document(s))", expanded=True):
                for doc in failed_docs:
                    st.error(
                        f"**{doc.get('filename')}** (`{doc.get('status')}`): {doc.get('error_message')}"
                    )

        if not write_locked:
            with st.expander("Delete Document from Knowledge Base"):
                doc_options = {
                    f"{doc.get('filename')} ({doc.get('status')}, {doc.get('chunk_count')} chunks) — {doc.get('id')}": str(
                        doc.get("id")
                    )
                    for doc in filtered_items
                }
                del_col1, del_col2 = st.columns([4, 1.5])
                with del_col1:
                    selected_label = st.selectbox(
                        "Select document to permanently remove",
                        options=list(doc_options.keys()),
                        key=f"delete_select_{department}",
                    )
                with del_col2:
                    confirm_del = st.checkbox(
                        "Confirm delete",
                        key=f"delete_confirm_{department}",
                    )
                if st.button(
                    "Delete Selected Document",
                    type="secondary",
                    disabled=not confirm_del,
                    key=f"delete_btn_{department}",
                ):
                    target_id = doc_options[selected_label]
                    with st.spinner("Removing vectors from Qdrant and metadata from PostgreSQL..."):
                        del_res = delete_document_request(
                            base_url, demo_key, department, target_id, admin_key
                        )
                    if del_res["ok"]:
                        st.session_state["docs_cache"] = None
                        st.success(
                            f"Deleted '{del_res['data']['filename']}' from '{del_res['data']['department']}'."
                        )
                        st.rerun()
                    else:
                        st.error(del_res["error"])

    # Pagination controls
    if total > page_size:
        p1, p2, p3 = st.columns([1, 2, 1])
        with p1:
            if st.button("Previous Page", disabled=offset == 0, use_container_width=True):
                st.session_state["docs_offset"] = max(0, offset - page_size)
                st.session_state["docs_cache"] = None
                st.rerun()
        with p2:
            end_idx = min(offset + len(items), total)
            st.caption(f"Showing {offset + 1}–{end_idx} of {total} documents")
        with p3:
            if st.button("Next Page", disabled=offset + page_size >= total, use_container_width=True):
                st.session_state["docs_offset"] = offset + page_size
                st.session_state["docs_cache"] = None
                st.rerun()


def render_telemetry_tab(department: str) -> None:
    """Render RAG pipeline architecture summary and offline RAGAS benchmark results."""
    st.subheader("Hybrid RAG Pipeline Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Embedding Model", "bge-small-en-v1.5", "384-dim ONNX")
    c2.metric("Hybrid Retrieval", "Qdrant + BM25", "RRF (k=60)")
    c3.metric("Reranker", "MiniLM-L-12-v2", "FlashRank ONNX")
    c4.metric("Active Scope", department.upper(), "Strict Filter")

    st.markdown(
        """
        **Request Lifecycle:**
        1. **Auth & Scope:** Constant-time `X-Demo-Key` verification and `X-Department` isolation (`403` on body override).
        2. **Hybrid Retrieval:** Runs department-filtered Qdrant dense search (top 10) in parallel with PostgreSQL `BM25Okapi` lexical search (top 10) and merges via Reciprocal Rank Fusion (`k=60`, top 8).
        3. **FlashRank + Refusal Gate:** Cross-encoder reranks top 8 to top `min(top_k, 4)`. Scores below `RERANKER_SCORE_THRESHOLD` short-circuit before calling OpenRouter.
        4. **Prompt Injection Defense & Citation Validation:** Context chunks are XML-escaped inside `<context_passages>`, and every returned `chunk_uid` is verified against retrieved metadata.
        """
    )

    st.divider()
    st.subheader("Offline RAGAS Benchmark (`eval/eval_results.json`)")

    if not EVAL_RESULTS_PATH.exists():
        st.info("No local `eval/eval_results.json` file found.")
        return

    try:
        report = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        st.warning(f"Could not read `eval/eval_results.json`: {type(exc).__name__}")
        return

    ragas_m = report.get("ragas_metrics", {})
    op_m = report.get("operational_metrics", {})
    cond = report.get("conditions", {})

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Faithfulness", f"{ragas_m['faithfulness']:.4f}" if ragas_m.get("faithfulness") is not None else "N/A")
    r2.metric("Context Recall", f"{ragas_m['context_recall']:.4f}" if ragas_m.get("context_recall") is not None else "N/A")
    r3.metric("Answer Relevancy", f"{ragas_m['answer_relevancy']:.4f}" if ragas_m.get("answer_relevancy") is not None else "N/A")
    r4.metric("Refusal Accuracy", f"{op_m['refusal_accuracy']:.2%}" if op_m.get("refusal_accuracy") is not None else "N/A")

    st.caption(
        f"Evaluated: `{format_timestamp(report.get('evaluated_at'))}` | "
        f"Evaluator LLM: `{cond.get('evaluator_llm', '-')}` | "
        f"Reranker threshold: `{cond.get('reranker_score_threshold', '-')}` | "
        f"Mean latency: `{op_m.get('mean_latency_ms', '-')} ms` | "
        f"P95 latency: `{op_m.get('p95_latency_ms', '-')} ms`"
    )

    cases = report.get("cases", [])
    if cases:
        with st.expander(f"Inspect {len(cases)} Evaluation Cases"):
            st.dataframe(cases, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Nexora — Enterprise Knowledge Workspace",
        page_icon="N",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    base_url, demo_key, admin_key, department = render_sidebar()
    render_hero_header(base_url, department)

    if base_url is None:
        st.warning("Configure a valid API Base URL in the sidebar to begin.")
        st.stop()

    tab_query, tab_docs, tab_telemetry = st.tabs(
        ["Knowledge Assistant", "Document Vault", "Pipeline & Benchmarks"]
    )

    with tab_query:
        render_query_tab(base_url, demo_key, department)

    with tab_docs:
        render_documents_tab(base_url, demo_key, admin_key, department)

    with tab_telemetry:
        render_telemetry_tab(department)


if __name__ == "__main__":
    main()
