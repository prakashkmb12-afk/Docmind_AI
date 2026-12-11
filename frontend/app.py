"""DocuMind AI — Clean, light-themed Streamlit UI communicating with FastAPI."""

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

# Professional light SaaS styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
        }
        .documind-header {
            padding: 1.25rem 1.5rem;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            background: linear-gradient(135deg, #F8FAFC 0%, #EFF6FF 100%);
            margin-bottom: 1.25rem;
        }
        .documind-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .documind-tagline {
            font-size: 0.98rem;
            font-weight: 500;
            color: #2563EB;
            margin-top: 0.2rem;
            margin-bottom: 0.45rem;
        }
        .documind-intro {
            font-size: 0.92rem;
            color: #475569;
            margin: 0;
        }
        .source-badge {
            display: inline-block;
            background-color: #EFF6FF;
            color: #1D4ED8;
            border: 1px solid #BFDBFE;
            border-radius: 6px;
            padding: 0.2rem 0.6rem;
            font-size: 0.82rem;
            font-weight: 600;
            margin-right: 0.4rem;
            margin-top: 0.25rem;
        }
        .doc-pill {
            display: inline-block;
            background-color: #F1F5F9;
            color: #334155;
            border: 1px solid #CBD5E1;
            border-radius: 999px;
            padding: 0.2rem 0.7rem;
            font-size: 0.82rem;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
        }
        .chat-card-user {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.6rem;
        }
        .chat-card-assistant {
            background-color: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .chat-role {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
            margin-bottom: 0.35rem;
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
    if "selected_doc_ids" not in st.session_state:
        st.session_state.selected_doc_ids = []
    if "upload_status" not in st.session_state:
        st.session_state.upload_status = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0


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
        return False, "Cannot connect to FastAPI backend. Please ensure the backend server is running."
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
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{BACKEND_URL}/chat", json=payload)
        if resp.status_code == 200:
            return True, resp.json()
        detail = resp.json().get("detail", "Unable to generate answer.")
        return False, detail
    except httpx.ConnectError:
        return False, "Cannot connect to FastAPI backend. Start the backend server and retry."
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


def main() -> None:
    init_session_state()

    health = api_get_health()
    documents = api_list_documents() if health else []

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown("## 📘 DocuMind AI")
        st.caption("Strict PDF-Grounded RAG Assistant")

        if health:
            st.success(
                f"Backend Connected · {health['total_documents']} PDF(s) · "
                f"{health['total_vectors']} chunks"
            )
            if not health.get("groq_configured"):
                st.warning(
                    "GROQ_API_KEY is not configured in `.env`. "
                    "Add your key to enable LLM answer generation."
                )
        else:
            st.error("Backend Offline. Start FastAPI (`python run.py`).")

        st.divider()
        st.subheader("Uploaded Documents")

        if not documents:
            st.info("No PDFs uploaded yet. Upload a PDF on the main panel.")
            selected_ids: List[str] = []
        else:
            doc_options = {
                f"{d['document_name']} ({d['total_pages']}p, {d['total_chunks']} chunks)": d["document_id"]
                for d in documents
            }
            selected_labels = st.multiselect(
                "Filter search to specific PDFs (leave empty to search all):",
                options=list(doc_options.keys()),
                default=[],
                key="sidebar_doc_select",
            )
            selected_ids = [doc_options[lbl] for lbl in selected_labels]

            st.markdown("**Manage Indexed PDFs**")
            for doc in documents:
                col_name, col_del = st.columns([4, 1])
                with col_name:
                    st.caption(
                        f"📄 **{doc['document_name']}**\n\n"
                        f"{doc['extracted_pages']}/{doc['total_pages']} pages · "
                        f"{doc['total_chunks']} chunks · `{doc['status']}`"
                    )
                with col_del:
                    if st.button(
                        "🗑️",
                        key=f"del_{doc['document_id']}",
                        help=f"Delete {doc['document_name']} and its vectors",
                    ):
                        with st.spinner("Deleting document vectors..."):
                            ok, msg = api_delete_document(doc["document_id"])
                        if ok:
                            st.toast(msg)
                            st.rerun()
                        else:
                            st.error(msg)

        st.divider()
        st.subheader("Retrieval Settings")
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
            "DocuMind AI answers strictly from your uploaded PDFs. "
            "If evidence is missing, it refuses rather than guessing."
        )

    # ---------------- MAIN PAGE ----------------
    st.markdown(
        """
        <div class="documind-header">
            <div class="documind-title">📘 DocuMind AI</div>
            <div class="documind-tagline">Your Documents. Your Answers. Instantly.</div>
            <p class="documind-intro">
                Upload PDF textbooks, technical manuals, or research papers and ask natural-language questions.
                Every answer is strictly grounded in your documents with exact page references.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # PDF Upload Section
    with st.expander("📤 Upload PDF Documents", expanded=(len(documents) == 0)):
        uploaded_files = st.file_uploader(
            "Select one or more PDF files (up to 25 MB each)",
            type=["pdf"],
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
        )
        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            process_clicked = st.button(
                "Process & Index PDFs",
                type="primary",
                disabled=not uploaded_files,
                use_container_width=True,
            )
        with col_info:
            st.caption(
                "Extracts text page-by-page, performs token-aware chunking, "
                "generates `all-MiniLM-L6-v2` embeddings, and persists to ChromaDB."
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

    # Active Documents Summary
    if documents:
        scope_label = (
            f"Searching {len(selected_ids)} selected PDF(s)"
            if selected_ids
            else f"Searching all {len(documents)} uploaded PDF(s)"
        )
        pills_html = "".join(
            f"<span class='doc-pill'>📄 {html.escape(d['document_name'])} ({d['total_pages']} pages)</span>"
            for d in documents
        )
        st.markdown(
            f"<div style='margin-bottom: 0.8rem;'><strong>Active Knowledge Base</strong> "
            f"<span style='color:#64748B;font-size:0.85rem;'>({scope_label})</span><br>{pills_html}</div>",
            unsafe_allow_html=True,
        )

    # Chat Header + Clear button
    chat_col, clear_col = st.columns([5, 1])
    with chat_col:
        st.subheader("💬 Ask Questions About Your PDFs")
    with clear_col:
        if st.button("Clear Chat", use_container_width=True):
            api_reset_chat(st.session_state.session_id)
            st.rerun()

    # Chat History Display
    if not st.session_state.messages:
        st.info(
            "Ask a question below (e.g., *'What is Gradient Boosting?'*, "
            "*'Explain the difference between bagging and boosting'*, or "
            "*'On which page is Random Forest discussed?'*)."
        )
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant"):
                    st.markdown(msg["content"])

                    sources = msg.get("sources") or []
                    passages = msg.get("passages") or []
                    if sources:
                        badges = "".join(
                            f"<span class='source-badge'>📄 {html.escape(s['document_name'])} — {format_pages_label(s['pages'])}</span>"
                            for s in sources
                        )
                        st.markdown(
                            f"<div style='margin-top:0.25rem;margin-bottom:0.5rem;'><strong>Sources:</strong><br>{badges}</div>",
                            unsafe_allow_html=True,
                        )

                    if passages:
                        with st.expander("View supporting PDF passages"):
                            for p in passages:
                                st.markdown(
                                    f"**{p['document_name']} · Page {p['page_number']}** "
                                    f"(Similarity: `{p['similarity']:.2f}`)"
                                )
                                st.caption(p["excerpt"])
                                st.divider()

    # Question Input Form with Send Button
    with st.form(key="question_form", clear_on_submit=True):
        input_col, btn_col = st.columns([5, 1])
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
        cleaned_q = (user_question or "").strip()
        if not cleaned_q:
            st.warning(EMPTY_QUESTION_MESSAGE)
        else:
            with st.spinner("Searching PDFs and verifying evidence..."):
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
                st.session_state.messages.append(
                    {"role": "user", "content": cleaned_q}
                )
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


if __name__ == "__main__":
    main()
