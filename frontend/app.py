"""DocuMind AI — Minimalist SaaS Streamlit UI communicating with FastAPI."""

from __future__ import annotations

import html
import os
import uuid
from pathlib import Path
from typing import Dict, List

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
FALLBACK_NO_ANSWER = "There is no answer in this PDF based on your question."
EMPTY_QUESTION_MESSAGE = "Please enter a question."

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
USER_AVATAR = str(ASSETS_DIR / "user_avatar.svg")
AI_AVATAR = str(ASSETS_DIR / "ai_avatar.svg")

# Crisp Lucide-style inline SVG icons (16px-18px, stroke-width 1.75)
ICON_LOGO = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="#2563EB" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/>'
    '<line x1="8" y1="13" x2="16" y2="13"/>'
    '<line x1="8" y1="17" x2="13" y2="17"/></svg>'
)
ICON_UPLOAD = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#475569" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
    '<polyline points="17 8 12 3 7 8"/>'
    '<line x1="12" y1="3" x2="12" y2="15"/></svg>'
)
ICON_FOLDER = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#475569" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>'
)
ICON_FILE = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
    'stroke="#2563EB" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/></svg>'
)
ICON_FILE_MUTED = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
    'stroke="#475569" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
    '<polyline points="14 2 14 8 20 8"/></svg>'
)
ICON_SPARKLES = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
    'stroke="#2563EB" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/></svg>'
)
ICON_ALERT = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
    'stroke="#B45309" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round">'
    '<circle cx="12" cy="12" r="10"/>'
    '<line x1="12" y1="8" x2="12" y2="12"/>'
    '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
)

st.set_page_config(
    page_title="DocuMind AI",
    page_icon=AI_AVATAR if Path(AI_AVATAR).exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply minimalist SaaS typography, layout, and component styling."""
    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"], .stApp {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            }

            /* Hide Streamlit default clutter while preserving sidebar toggle */
            #MainMenu,
            footer,
            .stDeployButton,
            .stAppDeployButton,
            [data-testid="stToolbar"],
            [data-testid="stMainMenu"],
            [data-testid="stDecoration"],
            [data-testid="stStatusWidget"] {
                display: none !important;
                visibility: hidden !important;
            }

            header[data-testid="stHeader"] {
                background: transparent !important;
                height: 2.5rem;
            }

            .stApp {
                background-color: #FFFFFF;
                color: #0F172A;
            }

            .block-container {
                max-width: 820px;
                padding-top: 1.5rem !important;
                padding-bottom: 3rem !important;
            }

            /* Sidebar surface & spacing */
            [data-testid="stSidebar"] {
                background-color: #F8FAFC;
                border-right: 1px solid #E2E8F0;
            }
            [data-testid="stSidebar"] > div:first-child {
                padding-top: 1.25rem;
            }

            .sb-brand {
                display: flex;
                align-items: center;
                gap: 0.55rem;
                margin-bottom: 0.25rem;
            }
            .sb-brand-name {
                font-size: 1.15rem;
                font-weight: 700;
                color: #0F172A;
                letter-spacing: -0.02em;
            }
            .sb-brand-sub {
                font-size: 0.78rem;
                color: #64748B;
                margin-bottom: 0.65rem;
            }
            .sb-status-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 0.3rem 0.65rem;
                border-radius: 999px;
                background-color: #F0FDF4;
                color: #166534;
                border: 1px solid #BBF7D0;
                margin-bottom: 0.5rem;
            }
            .sb-status-pill.offline {
                background-color: #FEF2F2;
                color: #991B1B;
                border-color: #FECACA;
            }
            .sb-section-title {
                display: flex;
                align-items: center;
                gap: 0.45rem;
                font-size: 0.8rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #475569;
                margin: 0.35rem 0 0.5rem 0;
            }
            .sb-doc-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 0.55rem 0.7rem;
                margin-bottom: 0.4rem;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
            }
            .sb-doc-name {
                display: flex;
                align-items: center;
                gap: 0.38rem;
                font-size: 0.82rem;
                font-weight: 600;
                color: #0F172A;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .sb-doc-name span {
                overflow: hidden;
                text-overflow: ellipsis;
            }
            .sb-doc-meta {
                font-size: 0.73rem;
                color: #64748B;
                margin-top: 0.15rem;
                padding-left: 1.15rem;
            }
            .sb-model-badge {
                font-size: 0.74rem;
                color: #64748B;
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.4rem 0.6rem;
                margin-top: 0.5rem;
            }
            .sb-model-badge code {
                color: #0F172A;
                background: transparent;
                font-size: 0.74rem;
            }

            /* Compact Top Workspace Bar */
            .workspace-bar {
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.5rem;
                padding: 0.7rem 0.95rem;
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                margin-bottom: 1.1rem;
            }
            .workspace-scope {
                display: flex;
                align-items: center;
                flex-wrap: wrap;
                gap: 0.4rem;
                font-size: 0.84rem;
                color: #475569;
            }
            .workspace-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.3rem;
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 999px;
                padding: 0.18rem 0.6rem;
                font-size: 0.78rem;
                font-weight: 500;
                color: #0F172A;
            }

            /* Empty state */
            .empty-state-box {
                text-align: center;
                padding: 2.2rem 1.5rem 1.4rem 1.5rem;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                background-color: #F8FAFC;
                margin-bottom: 1rem;
            }
            .empty-state-title {
                font-size: 1.08rem;
                font-weight: 600;
                color: #0F172A;
                margin: 0.55rem 0 0.3rem 0;
            }
            .empty-state-sub {
                font-size: 0.86rem;
                color: #64748B;
                max-width: 520px;
                margin: 0 auto;
                line-height: 1.5;
            }

            /* Chat Messages */
            [data-testid="stChatMessage"] {
                border-radius: 12px;
                padding: 0.95rem 1.15rem;
                margin-bottom: 0.75rem;
                border: 1px solid #E2E8F0;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
                line-height: 1.6;
            }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
                background-color: #F1F5F9;
                border-color: #E2E8F0;
            }
            [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
                background-color: #FFFFFF;
                border-color: #E2E8F0;
            }
            [data-testid="stChatMessage"] p,
            [data-testid="stChatMessage"] li {
                font-size: 0.94rem;
                line-height: 1.62;
                color: #0F172A;
            }
            [data-testid="stChatMessage"] table {
                width: 100%;
                border-collapse: collapse;
                margin: 0.65rem 0;
                font-size: 0.86rem;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                overflow: hidden;
            }
            [data-testid="stChatMessage"] th {
                background-color: #F8FAFC;
                color: #0F172A;
                font-weight: 600;
                text-align: left;
                padding: 0.5rem 0.7rem;
                border-bottom: 1px solid #E2E8F0;
            }
            [data-testid="stChatMessage"] td {
                padding: 0.48rem 0.7rem;
                border-bottom: 1px solid #F1F5F9;
                color: #334155;
                vertical-align: top;
            }

            /* Source citation pills */
            .citation-bar {
                display: flex;
                flex-wrap: wrap;
                align-items: center;
                gap: 0.4rem;
                margin-top: 0.75rem;
                padding-top: 0.65rem;
                border-top: 1px solid #E2E8F0;
            }
            .citation-label {
                font-size: 0.76rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #64748B;
                margin-right: 0.15rem;
            }
            .citation-pill {
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                background-color: #EFF6FF;
                color: #1D4ED8;
                border: 1px solid #BFDBFE;
                border-radius: 999px;
                padding: 0.2rem 0.65rem;
                font-size: 0.78rem;
                font-weight: 600;
            }

            /* Fallback notice */
            .fallback-notice {
                display: flex;
                align-items: center;
                gap: 0.55rem;
                background-color: #FFFBEB;
                border: 1px solid #FDE68A;
                color: #92400E;
                border-radius: 10px;
                padding: 0.65rem 0.9rem;
                font-size: 0.9rem;
                font-weight: 500;
            }

            /* Refined button & input borders */
            .stButton > button {
                border-radius: 10px;
                font-weight: 500;
                font-size: 0.85rem;
                border: 1px solid #E2E8F0;
                transition: all 0.15s ease;
            }
            .stButton > button:hover {
                border-color: #CBD5E1;
            }
            [data-testid="stForm"] {
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 0.55rem 0.65rem;
                background-color: #F8FAFC;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid.uuid4().hex[:10]
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "upload_status" not in st.session_state:
        st.session_state.upload_status = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def api_get_health() -> Dict | None:
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{BACKEND_URL}/health")
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


def api_list_documents() -> List[Dict]:
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{BACKEND_URL}/documents")
            if resp.status_code == 200:
                return resp.json().get("documents", [])
    except Exception:
        pass
    return []


def api_upload_pdfs(uploaded_files) -> tuple[bool, Dict | str]:
    files_payload = [
        ("files", (f.name, f.getvalue(), "application/pdf"))
        for f in uploaded_files
    ]
    try:
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(f"{BACKEND_URL}/upload", files=files_payload)
        if resp.status_code == 200:
            return True, resp.json()
        detail = resp.json().get("detail", "Upload failed.")
        return False, detail
    except httpx.ConnectError:
        return False, "Cannot connect to FastAPI backend. Start the backend server (`python run.py`)."
    except Exception as exc:
        return False, f"Upload request failed: {exc}"


def api_delete_document(document_id: str) -> tuple[bool, str]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.delete(f"{BACKEND_URL}/documents/{document_id}")
        if resp.status_code == 200:
            return True, resp.json().get("message", "Document deleted.")
        return False, resp.json().get("detail", "Could not delete document.")
    except Exception as exc:
        return False, f"Delete failed: {exc}"


def api_chat(
    question: str,
    session_id: str,
    document_ids: List[str] | None,
    history: List[Dict],
    top_k: int,
    similarity_threshold: float,
    retrieval_strategy: str,
) -> tuple[bool, Dict | str]:
    payload = {
        "question": question,
        "session_id": session_id,
        "document_ids": document_ids if document_ids else None,
        "history": [{"role": m["role"], "content": m["content"]} for m in history[-6:]],
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "retrieval_strategy": retrieval_strategy,
    }
    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(f"{BACKEND_URL}/chat", json=payload)
        if resp.status_code == 200:
            return True, resp.json()
        detail = resp.json().get("detail", "Unable to generate answer.")
        return False, detail
    except httpx.ConnectError:
        return False, "Cannot connect to FastAPI backend. Start the backend server (`python run.py`)."
    except Exception as exc:
        return False, f"Request failed: {exc}"


def api_reset_chat(session_id: str) -> None:
    try:
        with httpx.Client(timeout=5.0) as client:
            client.post(f"{BACKEND_URL}/reset", json={"session_id": session_id})
    except Exception:
        pass
    st.session_state.messages = []


def format_pages_label(pages: List[int]) -> str:
    if not pages:
        return "Unknown page"
    if len(pages) == 1:
        return f"Page {pages[0]}"
    if len(pages) == 2:
        return f"Pages {pages[0]}, {pages[1]}"
    return "Pages " + ", ".join(str(p) for p in pages)


def submit_question(
    question_text: str,
    selected_ids: List[str],
    top_k: int,
    similarity_threshold: float,
    retrieval_strategy: str,
) -> None:
    cleaned_q = (question_text or "").strip()
    if not cleaned_q:
        st.warning(EMPTY_QUESTION_MESSAGE)
        return

    with st.spinner("Searching documents and verifying evidence..."):
        ok, response = api_chat(
            question=cleaned_q,
            session_id=st.session_state.session_id,
            document_ids=selected_ids,
            history=st.session_state.messages,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            retrieval_strategy=retrieval_strategy,
        )

    if ok:
        st.session_state.messages.append({"role": "user", "content": cleaned_q})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response["answer"],
                "sources": response.get("sources", []),
                "passages": response.get("passages", []),
                "grounded": response.get("grounded", False),
            }
        )
        st.rerun()
    else:
        st.error(str(response))


def render_sidebar(health: Dict | None, documents: List[Dict]) -> tuple[List[str], int, float, str]:
    """Render minimalist SaaS sidebar with brand, uploader, knowledge base, and footer."""
    with st.sidebar:
        # 1. Brand Header
        st.markdown(
            f"""
            <div class="sb-brand">
                {ICON_LOGO}
                <span class="sb-brand-name">DocuMind AI</span>
            </div>
            <div class="sb-brand-sub">Strict Document-Grounded Assistant</div>
            """,
            unsafe_allow_html=True,
        )

        if health:
            st.markdown(
                f"""
                <div class="sb-status-pill">
                    <span>●</span>
                    <span>Ready · {health['total_documents']} PDFs · {health['total_vectors']} chunks</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if not health.get("groq_configured"):
                st.warning("Configure `GROQ_API_KEY` in `.env` to enable answers.")
        else:
            st.markdown(
                '<div class="sb-status-pill offline"><span>●</span><span>Backend Offline</span></div>',
                unsafe_allow_html=True,
            )

        st.divider()

        # 2. Upload Area
        st.markdown(
            f'<div class="sb-section-title">{ICON_UPLOAD}<span>Upload PDFs</span></div>',
            unsafe_allow_html=True,
        )
        uploaded_files = st.file_uploader(
            "Drag and drop PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"pdf_uploader_{st.session_state.uploader_key}",
        )
        if st.button(
            "Process & Index PDFs",
            type="primary",
            disabled=not uploaded_files,
            use_container_width=True,
        ):
            with st.spinner("Indexing PDF..."):
                ok, result = api_upload_pdfs(uploaded_files)
            if ok:
                st.session_state.upload_status = result
                st.session_state.uploader_key += 1
                st.rerun()
            else:
                st.error(str(result))

        if st.session_state.upload_status:
            for item in st.session_state.upload_status.get("results", []):
                if item["status"] == "processed":
                    st.success(f"{item['document_name']}: {item['message']}")
                elif item["status"] == "duplicate":
                    st.info(f"{item['document_name']}: {item['message']}")
                else:
                    st.error(f"{item['document_name']}: {item['message']}")
            st.session_state.upload_status = None

        st.divider()

        # 3. Knowledge Base
        st.markdown(
            f'<div class="sb-section-title">{ICON_FOLDER}<span>Knowledge Base</span></div>',
            unsafe_allow_html=True,
        )

        if not documents:
            st.caption("No PDFs indexed yet. Upload a PDF above to begin.")
            selected_ids: List[str] = []
        else:
            doc_options = {d["document_name"]: d["document_id"] for d in documents}
            selected_labels = st.multiselect(
                "Filter search scope",
                options=list(doc_options.keys()),
                default=[],
                placeholder="All uploaded PDFs",
                label_visibility="collapsed",
                key="sidebar_doc_select",
            )
            selected_ids = [doc_options[lbl] for lbl in selected_labels]

            for doc in documents:
                c1, c2 = st.columns([5.2, 1])
                with c1:
                    safe_name = html.escape(doc["document_name"])
                    st.markdown(
                        f"""
                        <div class="sb-doc-card" title="{safe_name}">
                            <div class="sb-doc-name">{ICON_FILE_MUTED}<span>{safe_name}</span></div>
                            <div class="sb-doc-meta">{doc['extracted_pages']}/{doc['total_pages']} pages · {doc['total_chunks']} chunks</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button(
                        "✕",
                        key=f"del_{doc['document_id']}",
                        help=f"Remove {doc['document_name']}",
                    ):
                        with st.spinner("Deleting..."):
                            ok, msg = api_delete_document(doc["document_id"])
                        if ok:
                            st.toast(msg)
                            st.rerun()
                        else:
                            st.error(msg)

        st.divider()

        # 4. Footer: Collapsible Retrieval Settings & Model Badge
        with st.expander("Retrieval Settings", expanded=False):
            top_k = st.slider("Top-K Chunks", min_value=1, max_value=12, value=5)
            similarity_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.10,
                max_value=0.80,
                value=0.35,
                step=0.05,
            )
            retrieval_strategy = st.selectbox(
                "Strategy",
                options=["mmr", "semantic"],
                index=0,
                help="MMR balances relevance with diversity across pages.",
            )

        model_name = html.escape(health.get("llm_model", "unavailable") if health else "offline")
        st.markdown(
            f'<div class="sb-model-badge">Model: <code>{model_name}</code></div>',
            unsafe_allow_html=True,
        )

    return selected_ids, top_k, similarity_threshold, retrieval_strategy


def main() -> None:
    init_session_state()
    inject_custom_css()

    health = api_get_health()
    documents = api_list_documents() if health else []

    selected_ids, top_k, similarity_threshold, retrieval_strategy = render_sidebar(
        health, documents
    )

    # Compact Top Workspace Bar
    bar_left, bar_right = st.columns([5.2, 1.1])
    with bar_left:
        if documents:
            active_docs = (
                [d for d in documents if d["document_id"] in selected_ids]
                if selected_ids
                else documents
            )
            scope_text = (
                f"Scoped to {len(active_docs)} PDF(s)"
                if selected_ids
                else f"Searching all {len(active_docs)} PDF(s)"
            )
            pills = "".join(
                f'<span class="workspace-pill">{ICON_FILE_MUTED}'
                f'<span>{html.escape(d["document_name"])} ({d["total_pages"]}p)</span></span>'
                for d in active_docs[:4]
            )
            if len(active_docs) > 4:
                pills += f'<span class="workspace-pill">+{len(active_docs) - 4} more</span>'
            st.markdown(
                f'<div class="workspace-bar"><div class="workspace-scope"><strong>{scope_text}</strong>{pills}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="workspace-bar"><div class="workspace-scope"><strong>Workspace</strong><span>Upload a PDF from the sidebar to begin asking questions</span></div></div>',
                unsafe_allow_html=True,
            )
    with bar_right:
        if st.button("Clear Chat", use_container_width=True):
            api_reset_chat(st.session_state.session_id)
            st.rerun()

    # Handle starter chip click
    if st.session_state.pending_question:
        q_to_run = st.session_state.pending_question
        st.session_state.pending_question = None
        submit_question(q_to_run, selected_ids, top_k, similarity_threshold, retrieval_strategy)

    # Chat Workspace
    if not st.session_state.messages:
        st.markdown(
            f"""
            <div class="empty-state-box">
                <div>{ICON_SPARKLES}</div>
                <div class="empty-state-title">Ask anything about your documents</div>
                <p class="empty-state-sub">
                    DocuMind AI retrieves relevant pages from your indexed PDFs and verifies evidence before answering.
                    Questions outside your documents receive a strict refusal rather than a guess.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if documents:
            c1, c2, c3 = st.columns(3)
            with c1:
                if st.button("Summarize this document", use_container_width=True):
                    st.session_state.pending_question = "Summarize this document"
                    st.rerun()
            with c2:
                if st.button("What are the key topics covered?", use_container_width=True):
                    st.session_state.pending_question = "What are the key topics covered?"
                    st.rerun()
            with c3:
                if st.button("Describe the data in the pdf", use_container_width=True):
                    st.session_state.pending_question = "Describe the data in the pdf"
                    st.rerun()
    else:
        u_avatar = USER_AVATAR if Path(USER_AVATAR).exists() else None
        a_avatar = AI_AVATAR if Path(AI_AVATAR).exists() else None

        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user", avatar=u_avatar):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar=a_avatar):
                    is_fallback = (
                        not msg.get("grounded", False)
                        and msg["content"].strip() == FALLBACK_NO_ANSWER
                    )
                    if is_fallback:
                        st.markdown(
                            f'<div class="fallback-notice">{ICON_ALERT}'
                            f'<span>{html.escape(msg["content"])}</span></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(msg["content"])

                    sources = msg.get("sources") or []
                    passages = msg.get("passages") or []
                    if sources:
                        badges = "".join(
                            f'<span class="citation-pill">{ICON_FILE}'
                            f'<span>{html.escape(s["document_name"])} · {format_pages_label(s["pages"])}</span></span>'
                            for s in sources
                        )
                        st.markdown(
                            f'<div class="citation-bar"><span class="citation-label">Sources</span>{badges}</div>',
                            unsafe_allow_html=True,
                        )

                    if passages:
                        with st.expander("View supporting PDF passages"):
                            for idx, p in enumerate(passages):
                                st.markdown(
                                    f"**{p['document_name']} · Page {p['page_number']}** "
                                    f"`Similarity {p['similarity']:.2f}`"
                                )
                                st.caption(p["excerpt"])
                                if idx < len(passages) - 1:
                                    st.divider()

    # Question Input Form
    with st.form(key="question_form", clear_on_submit=True):
        input_col, btn_col = st.columns([5.3, 1])
        with input_col:
            user_question = st.text_input(
                "Ask a question",
                placeholder="Ask a question grounded in your uploaded PDF...",
                label_visibility="collapsed",
            )
        with btn_col:
            send_clicked = st.form_submit_button(
                "Send",
                type="primary",
                use_container_width=True,
            )

    if send_clicked:
        submit_question(
            user_question,
            selected_ids,
            top_k,
            similarity_threshold,
            retrieval_strategy,
        )


if __name__ == "__main__":
    main()
