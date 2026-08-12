"""
Streamlit App: Corrective RAG System
=====================================
Deployable app that:
    - Loads a saved FAISS vector store from disk (built ahead of time in the notebook,
      so deployment doesn't need to re-process documents every time), OR
    - Lets the user upload new documents in the sidebar and build/save a new vector store.
    - Runs the Corrective RAG pipeline (retrieve -> grade -> rewrite if needed -> generate)
      for every question and displays the answer together with its sources.

Run locally with:
    streamlit run app.py
"""

import os
import tempfile

import streamlit as st

from rag_pipeline import (
    VECTORSTORE_DIR,
    build_vectorstore,
    corrective_rag_answer,
    get_llm,
    load_document,
    load_vectorstore,
    split_documents,
)

st.set_page_config(page_title="Corrective RAG System", page_icon="🔎", layout="wide")
st.title("🔎 Corrective RAG System")
st.caption(
    "Ask questions about your documents. The system checks the quality of the retrieved "
    "context, rewrites the query and retries when the context is weak, and only answers "
    "from verified sources — reducing hallucination."
)

# ---------------------------------------------------------------------------
# Sidebar: settings + knowledge base management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    st.caption("Runs on a free, local Hugging Face model — no API key needed.")
    top_k = st.slider("Chunks to retrieve (k)", min_value=2, max_value=10, value=4)

    st.divider()
    st.subheader("Knowledge base")
    uploaded_files = st.file_uploader(
        "Upload documents (pdf, docx, txt)",
        accept_multiple_files=True,
        type=["pdf", "docx", "txt"],
    )
    build_btn = st.button("Build / Rebuild vector store")


@st.cache_resource(show_spinner="Loading local language model...")
def get_cached_llm():
    """Load the free local LLM once and reuse it across reruns (loading it is slow)."""
    return get_llm()

# ---------------------------------------------------------------------------
# Session state: keep the vector store in memory across reruns
# ---------------------------------------------------------------------------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
    # Try loading a vector store that was already built and saved to disk
    # (e.g. produced by build_index_notebook.ipynb) so deployment starts ready to use.
    if os.path.isdir(VECTORSTORE_DIR):
        try:
            st.session_state.vectorstore = load_vectorstore(VECTORSTORE_DIR)
            st.sidebar.success("Loaded saved vector store from disk.")
        except Exception as e:
            st.sidebar.warning(f"Could not load saved vector store: {e}")

# ---------------------------------------------------------------------------
# Build a new vector store from uploaded files
# ---------------------------------------------------------------------------
if build_btn:
    if not uploaded_files:
        st.sidebar.error("Please upload at least one document first.")
    else:
        with st.spinner("Processing documents and building the vector store..."):
            all_docs = []
            for f in uploaded_files:
                suffix = os.path.splitext(f.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(f.read())
                    tmp_path = tmp.name

                docs = load_document(tmp_path)
                for d in docs:
                    d.metadata["source"] = f.name
                all_docs.extend(docs)
                os.remove(tmp_path)

            chunks = split_documents(all_docs)
            # build_vectorstore() also saves the index to VECTORSTORE_DIR on disk,
            # so the next deployment/restart can load it instantly without re-processing.
            vectorstore = build_vectorstore(chunks, save_path=VECTORSTORE_DIR)
            st.session_state.vectorstore = vectorstore

        st.sidebar.success(f"Vector store built and saved to '{VECTORSTORE_DIR}/' ({len(chunks)} chunks).")

# ---------------------------------------------------------------------------
# Main area: ask a question
# ---------------------------------------------------------------------------
question = st.text_input("Ask a question about your documents:")
ask_btn = st.button("Ask", type="primary")

if ask_btn:
    if st.session_state.vectorstore is None:
        st.error("No knowledge base loaded. Upload documents and click 'Build / Rebuild vector store' first.")
    elif not question.strip():
        st.error("Please type a question.")
    else:
        llm = get_cached_llm()
        with st.spinner("Retrieving, grading, and generating the answer..."):
            result = corrective_rag_answer(st.session_state.vectorstore, llm, question, k=top_k)

        st.subheader("Answer")
        st.write(result["answer"])

        if result["sources"]:
            st.subheader("Sources")
            for i, s in enumerate(result["sources"], start=1):
                page_label = f" (page {s['page']})" if s.get("page") is not None else ""
                with st.expander(f"Source {i}: {s['source']}{page_label}"):
                    st.write(s["snippet"] + "...")
        else:
            st.info("No verified source was used to answer this question.")

        with st.expander("Debug: Corrective RAG trace (retrieval / grading / rewrite steps)"):
            st.json(result["trace"])
