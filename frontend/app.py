"""DocuMind AI — Polished, light-themed SaaS Streamlit UI communicating with FastAPI."""

from __future__ import annotations

import html
import os
import uuid
from typing import Dict, List

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
FALLBACK_NO_ANSWER = "There is no answer in this PDF based on your question."
EMPTY_QUESTION_MESSAGE = "Please enter a question."

st.set_page_config(
    page_title="DocuMind AI — Intelligent PDF Q&A",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean SaaS styling: centered readable workspace, crisp borders, subtle elevation, no clutter
st.markdown(
    """
    <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stDeployButton {display: none;}

        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        .block-container {
            max-width: 980px;
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 100%);
            border: 1px solid #DBEAFE;
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .hero-top {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .hero-title {
            font-size: 1.7rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .hero-tagline {
            font-size: 0.95rem;
            font-weight: 600;
            color: #2563EB;
            margin: 0.2rem 0 0.45rem 0;
        }
        .hero-subtitle {
            font-size: 0.88rem;
            color: #475569;
            margin: 0;
            line-height: 1.45;
        }
        .status-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.28rem 0.65rem;
            border-radius: 999px;
            border: 1px solid #BBF7D0;
            background-color: #F0FDF4;
            color: #166534;
        }
        .status-chip-warn {
            border-color: #FECACA;
            background-color: #FEF2F2;
            color: #991B1B;
        }
        .doc-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            background-color: #FFFFFF;
            color: #1E293B;
            border: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 0.28rem 0.7rem;
            font-size: 0.82rem;
            font-weight: 500;
            margin-right: 0.45rem;
            margin-bottom: 0.35rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        .sidebar-doc-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.65rem 0.75rem;
            margin-bottom: 0.5rem;
        }
        .sidebar-doc-name {
            font-size: 0.85rem;
            font-weight: 600;
            color: #0F172A;
            word-break: break-word;
            margin-bottom: 0.2rem;
        }
        .sidebar-doc-meta {
            font-size: 0.75rem;
            color: #64748B;
        }
        .source-section {
            margin-top: 0.55rem;
            padding-top: 0.55rem;
            border-top: 1px solid #E2E8F0;
        }
        .source-badge {
            display: inline-block;
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            padding: 0.22rem 0.6rem;
            font-size: 0.8rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.25rem;
        }
        .fallback-notice {
            background-color: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 4px solid #D97706;
            color: #92400E;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            font-size: 0.92rem;
            font-weight: 500;
        }
        [data-testid="stChatMessage"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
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
        return f"Pages {pages[0]} and {pages[1]}"
    return "Pages " + ", ".join(str(p) for p in pages[:-1]) + f", and {pages[-1]}"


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

    with st.spinner("Searching indexed PDFs and verifying evidence..."):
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


def main() -> None:
    init_session_state()

    health = api_get_health()
    documents = api_list_documents() if health else []

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown("### 📘 DocuMind AI")
        st.caption("Strict PDF-Grounded RAG Assistant")

        if health:
            st.success(
                f"Connected · {health['total_documents']} PDF(s) · {health['total_vectors']} chunks"
            )
            st.caption(f"Model: `{health.get('llm_model', 'unknown')}`")
            if not health.get("groq_configured"):
                st.warning("Set `GROQ_API_KEY` in `.env` to enable answer generation.")
        else:
            st.error("Backend Offline — run `python run.py`")

        st.divider()
        st.markdown("#### 📂 Knowledge Base")

        if not documents:
            st.info("No PDFs uploaded yet. Upload a PDF on the main workspace.")
            selected_ids: List[str] = []
        else:
            doc_options = {
                d["document_name"]: d["document_id"]
                for d in documents
            }
            selected_labels = st.multiselect(
                "Scope search to specific PDFs",
                options=list(doc_options.keys()),
                default=[],
                placeholder="All uploaded PDFs",
                key="sidebar_doc_select",
            )
            selected_ids = [doc_options[lbl] for lbl in selected_labels]

            st.markdown("**Indexed Documents**")
            for doc in documents:
                c1, c2 = st.columns([5, 1])
                with c1:
                    st.markdown(
                        f"""
                        <div class="sidebar-doc-card">
                            <div class="sidebar-doc-name">📄 {html.escape(doc['document_name'])}</div>
                            <div class="sidebar-doc-meta">
                                {doc['extracted_pages']}/{doc['total_pages']} pages · {doc['total_chunks']} chunks
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c2:
                    if st.button(
                        "🗑️",
                        key=f"del_{doc['document_id']}",
                        help=f"Delete {doc['document_name']}",
                    ):
                        with st.spinner("Removing document vectors..."):
                            ok, msg = api_delete_document(doc["document_id"])
                        if ok:
                            st.toast(msg)
                            st.rerun()
                        else:
                            st.error(msg)

        with st.expander("⚙️ Retrieval Settings", expanded=False):
            top_k = st.slider("Top-K Chunks", min_value=1, max_value=12, value=5)
            similarity_threshold = st.slider(
                "Min Similarity Threshold",
                min_value=0.10,
                max_value=0.80,
                value=0.35,
                step=0.05,
            )
            retrieval_strategy = st.selectbox(
                "Retrieval Strategy",
                options=["mmr", "semantic"],
                index=0,
                help="MMR balances relevance with chunk diversity across pages.",
            )

        st.divider()
        if st.button("🧹 Clear Conversation", use_container_width=True):
            api_reset_chat(st.session_state.session_id)
            st.rerun()

        st.caption(
            "DocuMind AI answers strictly from your uploaded PDFs and refuses out-of-scope queries."
        )

    # ---------------- MAIN WORKSPACE ----------------
    status_chip_html = (
        f"<span class='status-chip'>● Ready · {health['total_documents']} PDF(s) · {health['total_vectors']} chunks</span>"
        if health
        else "<span class='status-chip status-chip-warn'>● Backend Offline</span>"
    )

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-top">
                <div>
                    <div class="hero-title">📘 DocuMind AI</div>
                    <div class="hero-tagline">Your Documents. Your Answers. Instantly.</div>
                </div>
                <div>{status_chip_html}</div>
            </div>
            <p class="hero-subtitle">
                Upload PDF textbooks, interview guides, or technical papers and ask natural-language questions.
                Every answer is strictly grounded in retrieved document evidence with verifiable page citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # PDF Upload Card
    with st.expander("📤 Upload PDF Documents", expanded=(len(documents) == 0)):
        uploaded_files = st.file_uploader(
            "Select one or more PDF files (up to 25 MB each)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
        )
        col_btn, col_info = st.columns([1.4, 3.6])
        with col_btn:
            process_clicked = st.button(
                "Process & Index PDFs",
                type="primary",
                disabled=not uploaded_files,
                use_container_width=True,
            )
        with col_info:
            st.caption(
                "Extracts text per page, runs token-aware chunking, generates "
                "`all-MiniLM-L6-v2` embeddings, and persists vectors in ChromaDB."
            )

        if process_clicked and uploaded_files:
            with st.spinner("Extracting text, chunking, embedding, and storing in ChromaDB..."):
                ok, result = api_upload_pdfs(uploaded_files)
            if ok:
                st.session_state.upload_status = result
                st.session_state.uploader_key += 1
                st.rerun()
            else:
                st.error(str(result))

        if st.session_state.upload_status:
            status_data = st.session_state.upload_status
            for item in status_data.get("results", []):
                if item["status"] == "processed":
                    st.success(f"✅ **{item['document_name']}**: {item['message']}")
                elif item["status"] == "duplicate":
                    st.info(f"ℹ️ **{item['document_name']}**: {item['message']}")
                else:
                    st.error(f"❌ **{item['document_name']}**: {item['message']}")
            st.session_state.upload_status = None

    # Active Knowledge Base Bar
    if documents:
        scope_label = (
            f"Scoped to {len(selected_ids)} selected PDF(s)"
            if selected_ids
            else f"Searching all {len(documents)} uploaded PDF(s)"
        )
        pills_html = "".join(
            f"<span class='doc-pill'>📄 {html.escape(d['document_name'])} "
            f"<span style='color:#64748B;'>({d['total_pages']}p)</span></span>"
            for d in documents
        )
        st.markdown(
            f"<div style='margin:0.25rem 0 0.9rem 0;'>"
            f"<span style='font-size:0.85rem;font-weight:600;color:#334155;'>Active Knowledge Base</span> "
            f"<span style='color:#64748B;font-size:0.82rem;'>· {scope_label}</span><br>{pills_html}</div>",
            unsafe_allow_html=True,
        )

    # Chat Header
    chat_col, clear_col = st.columns([5, 1.2])
    with chat_col:
        st.markdown("### 💬 Ask Questions About Your PDFs")
    with clear_col:
        if st.button("Clear Chat", use_container_width=True):
            api_reset_chat(st.session_state.session_id)
            st.rerun()

    # Handle quick-prompt click if triggered
    if st.session_state.pending_question:
        q_to_run = st.session_state.pending_question
        st.session_state.pending_question = None
        submit_question(q_to_run, selected_ids, top_k, similarity_threshold, retrieval_strategy)

    # Chat History
    if not st.session_state.messages:
        st.info(
            "Ask any natural-language question about your uploaded PDFs. "
            "If the answer is not supported by your documents, DocuMind AI refuses rather than guessing."
        )
        if documents:
            st.caption("Quick suggestions:")
            s1, s2, s3 = st.columns(3)
            with s1:
                if st.button("📋 Describe the data in the pdf", use_container_width=True):
                    st.session_state.pending_question = "Describe the data in the pdf"
                    st.rerun()
            with s2:
                if st.button("🔍 Summarize key topics", use_container_width=True):
                    st.session_state.pending_question = "Summarize the PDF"
                    st.rerun()
            with s3:
                if st.button("🚫 Test out-of-scope guardrail", use_container_width=True):
                    st.session_state.pending_question = "What is Quantum Computing?"
                    st.rerun()
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant"):
                    is_fallback = (
                        not msg.get("grounded", False)
                        and msg["content"].strip() == FALLBACK_NO_ANSWER
                    )
                    if is_fallback:
                        st.markdown(
                            f"<div class='fallback-notice'>⚠️ {html.escape(msg['content'])}</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(msg["content"])

                    sources = msg.get("sources") or []
                    passages = msg.get("passages") or []
                    if sources:
                        badges = "".join(
                            f"<span class='source-badge'>📄 {html.escape(s['document_name'])} — {format_pages_label(s['pages'])}</span>"
                            for s in sources
                        )
                        st.markdown(
                            f"<div class='source-section'><strong style='font-size:0.84rem;color:#334155;'>Sources:</strong><br>{badges}</div>",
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
        input_col, btn_col = st.columns([5.2, 1])
        with input_col:
            user_question = st.text_input(
                "Enter your question",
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
