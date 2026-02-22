# ============================================================
# FILE: app.py
# PURPOSE: Streamlit UI for Multi-Agent RAG Study Assistant
# PHASE: 6 - Streamlit Application
# ============================================================

import streamlit as st
import time
import os
import json
import hashlib
from datetime import datetime
from orchestrator import Orchestrator

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Study Assistant — Multi-Agent RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS — Clean academic look
# ============================================================
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #f8f9fa; }

    /* Chat message bubbles */
    .user-bubble {
        background-color: #0066cc;
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        font-size: 15px;
    }
    .assistant-bubble {
        background-color: #ffffff;
        color: #1a1a1a;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 85%;
        border: 1px solid #e0e0e0;
        font-size: 15px;
        line-height: 1.6;
    }

    /* Confidence badge colors */
    .badge-high   { background:#28a745; color:white; padding:3px 10px; border-radius:12px; font-size:13px; }
    .badge-medium { background:#fd7e14; color:white; padding:3px 10px; border-radius:12px; font-size:13px; }
    .badge-low    { background:#dc3545; color:white; padding:3px 10px; border-radius:12px; font-size:13px; }
    .badge-none   { background:#6c757d; color:white; padding:3px 10px; border-radius:12px; font-size:13px; }

    /* Source card */
    .source-card {
        background: #f1f3f5;
        border-left: 4px solid #0066cc;
        padding: 8px 14px;
        border-radius: 4px;
        margin: 4px 0;
        font-size: 13px;
    }

    /* Subject tag */
    .tag-dbms { background:#6610f2; color:white; padding:2px 8px; border-radius:8px; font-size:12px; }
    .tag-ml   { background:#20c997; color:white; padding:2px 8px; border-radius:8px; font-size:12px; }
    .tag-os   { background:#fd7e14; color:white; padding:2px 8px; border-radius:8px; font-size:12px; }
    .tag-all  { background:#6c757d; color:white; padding:2px 8px; border-radius:8px; font-size:12px; }

    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INIT
# ============================================================
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []     # List of {role, content, metadata}

if "models_loaded" not in st.session_state:
    st.session_state.models_loaded = False


# ============================================================
# HELPER: Render confidence badge
# ============================================================
def confidence_badge(verdict: str, confidence: float) -> str:
    if verdict == "HIGH_CONFIDENCE":
        return f'<span class="badge-high">✅ High ({confidence})</span>'
    elif verdict == "MEDIUM_CONFIDENCE":
        return f'<span class="badge-medium">⚠️ Medium ({confidence})</span>'
    elif verdict == "NOT_FOUND":
        return f'<span class="badge-none">❌ Not Found</span>'
    else:
        return f'<span class="badge-low">🔴 Low ({confidence})</span>'


# ============================================================
# HELPER: Render subject tag
# ============================================================
def subject_tag(subject: str) -> str:
    css_class = f"tag-{subject.lower()}" if subject != "ALL" else "tag-all"
    return f'<span class="{css_class}">{subject}</span>'


def _safe_filename(name: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    normalized = name.replace(" ", "_")
    cleaned = "".join(ch if ch in allowed else "_" for ch in normalized)
    return cleaned or "uploaded.pdf"


def _save_uploaded_pdf(uploaded_file) -> str:
    upload_dir = os.path.join("Textbooks", "uploads")
    os.makedirs(upload_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = _safe_filename(uploaded_file.name)
    saved_name = f"{timestamp}_{safe_name}"
    save_path = os.path.join(upload_dir, saved_name)

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return save_path


def _write_json(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _read_json(path: str, default):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _upsert_document_metadata(extraction_result: dict, chunks: list[dict], cleaned_path: str, chunk_path: str):
    filename = extraction_result["filename"]

    dataset_manifest_path = "data/dataset_manifest.json"
    dataset_manifest = _read_json(dataset_manifest_path, [])
    dataset_manifest = [d for d in dataset_manifest if d.get("filename") != filename]
    dataset_manifest.append({
        "subject": extraction_result["subject"],
        "filename": filename,
        "pdf_path": extraction_result["pdf_path"],
        "total_pages": extraction_result["total_pages"],
        "output_file": cleaned_path
    })
    _write_json(dataset_manifest_path, dataset_manifest)

    chunk_manifest_path = "data/chunk_manifest.json"
    chunk_manifest = _read_json(chunk_manifest_path, [])
    chunk_manifest = [d for d in chunk_manifest if d.get("filename") != filename]
    chunk_manifest.append({
        "subject": extraction_result["subject"],
        "filename": filename,
        "total_chunks": len(chunks),
        "chunk_file": chunk_path
    })
    _write_json(chunk_manifest_path, chunk_manifest)

    master_chunks_path = "data/all_chunks.json"
    all_chunks = _read_json(master_chunks_path, [])
    all_chunks = [c for c in all_chunks if c.get("source_file") != filename]
    all_chunks.extend(chunks)
    _write_json(master_chunks_path, all_chunks)


def process_and_index_pdf(
    pdf_path: str,
    subject_choice: str,
    orchestrator: Orchestrator,
    replace_existing: bool = True
) -> dict:
    from extract_text import process_pdf
    from chunk_text import create_chunks, detect_subject
    from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue
    from agents import COLLECTION_NAME, BGE_QUERY_PREFIX

    base_subject = subject_choice if subject_choice != "AUTO" else "UNKNOWN"
    extraction_result = process_pdf(pdf_path, base_subject)
    pages = extraction_result.get("pages", [])
    filename = extraction_result.get("filename", os.path.basename(pdf_path))

    if not pages:
        raise ValueError("No readable text pages found in this PDF.")

    detected_subject = detect_subject(filename) if subject_choice == "AUTO" else subject_choice
    if detected_subject == "UNKNOWN":
        detected_subject = "ML"

    extraction_result["subject"] = detected_subject

    chunks = create_chunks(pages, detected_subject, filename)
    if not chunks:
        raise ValueError("No valid chunks were created from this PDF.")

    # Make chunk IDs deterministic per source file to prevent collisions.
    doc_hash = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:12]
    for idx, chunk in enumerate(chunks):
        chunk["subject"] = detected_subject
        chunk["chunk_id"] = f"{detected_subject}_{doc_hash}_{idx:05d}"

    safe_name = _safe_filename(filename.replace(".pdf", ""))
    cleaned_path = os.path.join("data", "cleaned", f"{detected_subject}_{safe_name}.json")
    chunk_path = os.path.join("data", "chunks", f"{detected_subject}_{safe_name}_chunks.json")
    _write_json(cleaned_path, extraction_result)
    _write_json(chunk_path, chunks)
    _upsert_document_metadata(extraction_result, chunks, cleaned_path, chunk_path)

    embed_model = orchestrator.retrieval_agent.embed_model
    qdrant_client = orchestrator.retrieval_agent.qdrant_client

    if replace_existing:
        file_filter = Filter(
            must=[FieldCondition(key="source_file", match=MatchValue(value=filename))]
        )
        qdrant_client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=file_filter,
            wait=True
        )

    texts = [BGE_QUERY_PREFIX + c["text"] for c in chunks]
    embeddings = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    points = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        point_id = f"{doc_hash}_{i}"
        points.append(
            PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload={
                    "chunk_id": chunk["chunk_id"],
                    "subject": chunk["subject"],
                    "source_file": chunk["source_file"],
                    "page_range": chunk["page_range"],
                    "word_count": chunk["word_count"],
                    "text": chunk["text"]
                }
            )
        )

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    return {
        "filename": filename,
        "subject": detected_subject,
        "pages": len(pages),
        "chunks": len(chunks)
    }


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🎓 Study Assistant")
    st.markdown("**Multi-Agent RAG System**")
    st.markdown("---")

    # ── Model Load Button ────────────────────────────────────
    if not st.session_state.models_loaded:
        st.warning("⚠️ Models not loaded yet")
        if st.button("🚀 Load Models", use_container_width=True, type="primary"):
            with st.spinner("Loading Gemma 2 9B + BGE embeddings... (~2 min)"):
                try:
                    st.session_state.orchestrator = Orchestrator()
                    st.session_state.models_loaded = True
                    st.success("✅ Models loaded!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error loading models: {e}")
    else:
        st.success("✅ Models Ready")
        st.markdown(f"**LLM:** Gemma 2 9B (fp32)")
        st.markdown(f"**Embeddings:** BGE-large-en-v1.5")
        st.markdown(f"**Vector DB:** Qdrant")

    st.markdown("---")

    # ── Subjects covered ─────────────────────────────────────
    st.markdown("### 📚 Subjects Covered")
    st.markdown('<span class="tag-dbms">DBMS</span> Database Management', unsafe_allow_html=True)
    st.markdown('<span class="tag-ml">ML</span> Machine Learning', unsafe_allow_html=True)
    st.markdown('<span class="tag-os">OS</span> Operating Systems', unsafe_allow_html=True)

    st.markdown("---")

    # ── Chat controls ─────────────────────────────────────────
    st.markdown("### ⚙️ Controls")
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("---")

    # ── Stats ────────────────────────────────────────────────
    st.markdown("### 📊 Session Stats")
    total_queries = len([m for m in st.session_state.chat_history if m["role"] == "user"])
    st.metric("Queries Asked", total_queries)


# ============================================================
# MAIN AREA
# ============================================================
st.markdown("## 🎓 College Study Assistant")
st.markdown("Ask anything from your **DBMS**, **Machine Learning**, or **Operating Systems** textbooks.")
st.markdown("---")

tab_chat, tab_upload = st.tabs(["💬 Ask Questions", "📄 Upload PDF"])

with tab_chat:
    # ── Show chat history ────────────────────────────────────
    chat_container = st.container()

    with chat_container:
        for message in st.session_state.chat_history:
            if message["role"] == "user":
                st.markdown(
                    f'<div class="user-bubble">🧑‍🎓 {message["content"]}</div>',
                    unsafe_allow_html=True
                )
            else:
                # Assistant message with metadata
                meta = message.get("metadata", {})
                verdict = meta.get("verdict", "")
                confidence = meta.get("confidence", 0)
                subject = meta.get("detected_subject", "")
                sources = meta.get("sources", [])
                resp_time = meta.get("response_time_sec", 0)

                # Answer bubble
                st.markdown(
                    f'<div class="assistant-bubble">🤖 {message["content"]}</div>',
                    unsafe_allow_html=True
                )

                # Metadata row
                if verdict:
                    col1, col2, col3 = st.columns([2, 2, 2])
                    with col1:
                        st.markdown(
                            confidence_badge(verdict, confidence),
                            unsafe_allow_html=True
                        )
                    with col2:
                        st.markdown(
                            f"Subject: {subject_tag(subject)}",
                            unsafe_allow_html=True
                        )
                    with col3:
                        st.markdown(f"⏱️ `{resp_time}s`")

                # Sources expander
                if sources:
                    with st.expander(f"📚 View {len(sources)} Sources"):
                        for i, src in enumerate(sources):
                            st.markdown(
                                f'<div class="source-card">'
                                f'<b>[{i+1}]</b> {subject_tag(src["subject"])} '
                                f'| 📄 Pages {src["page_range"]} '
                                f'| Score: <b>{src["score"]}</b><br>'
                                f'<small>{src["source_file"]}</small>'
                                f'</div>',
                                unsafe_allow_html=True
                            )

                st.markdown("<br>", unsafe_allow_html=True)

    # ========================================================
    # CHAT INPUT
    # ========================================================
    st.markdown("---")

    # Show example questions if chat is empty
    if not st.session_state.chat_history:
        st.markdown("### 💡 Try asking:")
        ex_col1, ex_col2, ex_col3 = st.columns(3)
        with ex_col1:
            if st.button("What is normalization in DBMS?", use_container_width=True):
                st.session_state["prefill"] = "What is normalization in DBMS?"
                st.rerun()
        with ex_col2:
            if st.button("Explain deadlock in OS", use_container_width=True):
                st.session_state["prefill"] = "Explain deadlock in OS"
                st.rerun()
        with ex_col3:
            if st.button("What is overfitting in ML?", use_container_width=True):
                st.session_state["prefill"] = "What is overfitting in ML?"
                st.rerun()

    # ── Text input ───────────────────────────────────────────
    prefill_value = st.session_state.pop("prefill", "")
    user_query = st.chat_input("Ask a question from your textbooks...")

    # Handle prefill from example buttons
    if prefill_value and not user_query:
        user_query = prefill_value

    # ── Process query ────────────────────────────────────────
    if user_query:
        if not st.session_state.models_loaded:
            st.warning("⚠️ Please load the models first using the **Load Models** button in the sidebar!")
            st.stop()

        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })

        # Run pipeline
        with st.spinner("🤖 Thinking... Running all 4 agents..."):
            try:
                result = st.session_state.orchestrator.run(user_query)

                # Add assistant response to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "metadata": {
                        "verdict": result["verdict"],
                        "confidence": result["confidence"],
                        "detected_subject": result.get("detected_subject", "ALL"),
                        "sources": result["sources"],
                        "response_time_sec": result["response_time_sec"]
                    }
                })

            except Exception as e:
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"❌ Error processing your query: {str(e)}",
                    "metadata": {}
                })

        st.rerun()

with tab_upload:
    st.markdown("### 📄 Add New Textbook PDFs")
    st.markdown(
        "Upload one or more PDFs. The app will extract text, create chunks, generate embeddings, "
        "and push them to Qdrant automatically."
    )

    upload_subject = st.selectbox(
        "Subject for uploaded PDFs",
        options=["AUTO", "DBMS", "ML", "OS"],
        help="AUTO tries filename-based detection. Choose a fixed subject if your filename is generic."
    )
    replace_existing = st.checkbox(
        "Replace old vectors for files with the same filename",
        value=True
    )
    uploaded_pdfs = st.file_uploader(
        "Upload PDF file(s)",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button("⚙️ Process & Index PDFs", type="primary", use_container_width=True):
        if not st.session_state.models_loaded:
            st.warning("⚠️ Load models first from the sidebar, then run indexing.")
            st.stop()

        if not uploaded_pdfs:
            st.warning("⚠️ Please upload at least one PDF.")
            st.stop()

        successes = []
        failures = []

        progress = st.progress(0)
        total_files = len(uploaded_pdfs)

        for idx, uploaded_pdf in enumerate(uploaded_pdfs):
            try:
                saved_pdf_path = _save_uploaded_pdf(uploaded_pdf)
                stats = process_and_index_pdf(
                    pdf_path=saved_pdf_path,
                    subject_choice=upload_subject,
                    orchestrator=st.session_state.orchestrator,
                    replace_existing=replace_existing
                )
                successes.append(stats)
            except Exception as e:
                failures.append({"filename": uploaded_pdf.name, "error": str(e)})
            finally:
                progress.progress((idx + 1) / total_files)

        if successes:
            st.success(f"✅ Indexed {len(successes)} PDF(s) successfully.")
            for item in successes:
                st.markdown(
                    f"- `{item['filename']}` | Subject: `{item['subject']}` | "
                    f"Pages: `{item['pages']}` | Chunks: `{item['chunks']}`"
                )

        if failures:
            st.error(f"❌ Failed to process {len(failures)} PDF(s).")
            for item in failures:
                st.markdown(f"- `{item['filename']}`: {item['error']}")
