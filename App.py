import os
import tempfile

import streamlit as st

from Rag_chatbot import (
    load_cv_text,
    chunk_text,
    build_index as _build_index,
    answer_question,
    CHAT_MODEL,
    EMBED_MODEL_NAME,
)
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="CV Chatbot", page_icon="📄", layout="centered")


@st.cache_resource(show_spinner=False)
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)


@st.cache_data(show_spinner=False)
def get_cached_chunks(file_bytes: bytes, suffix: str) -> list[str]:
    """Cached by file content hash, so re-uploading the same CV skips re-parsing."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        text = load_cv_text(tmp_path)
        return chunk_text(text)
    finally:
        os.unlink(tmp_path)


def build_index_fast(file_bytes: bytes, suffix: str):
    chunks = get_cached_chunks(file_bytes, suffix)
    embedder = get_embedder()
    rag = _build_index_with_embedder(chunks, embedder)
    return rag, chunks


def _build_index_with_embedder(chunks, embedder):
    import numpy as np
    import faiss
    from Rag_chatbot import RagIndex

    embeddings = embedder.encode(chunks, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype="float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return RagIndex(chunks=chunks, index=index, embedder=embedder)

# Session state
if "rag" not in st.session_state:
    st.session_state.rag = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "cv_name" not in st.session_state:
    st.session_state.cv_name = None

# Sidebar: upload + status
with st.sidebar:
    st.header("📄 Upload your CV")
    uploaded_file = st.file_uploader("PDF or TXT", type=["pdf", "txt"])

    if uploaded_file is not None and uploaded_file.name != st.session_state.cv_name:
        with st.spinner("Reading CV and building index..."):
            import time
            t0 = time.time()
            suffix = os.path.splitext(uploaded_file.name)[1]
            rag, chunks = build_index_fast(uploaded_file.getvalue(), suffix)
            elapsed = time.time() - t0
            st.session_state.rag = rag
            st.session_state.cv_name = uploaded_file.name
            st.session_state.messages = []  # reset chat for new CV
            st.success(f"Indexed {len(chunks)} chunks from {uploaded_file.name} in {elapsed:.1f}s")

    st.divider()
    st.caption(f"Model: `{CHAT_MODEL}` via OpenRouter")
    if st.session_state.rag is not None:
        st.caption(f"Loaded CV: **{st.session_state.cv_name}**")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# Main: chat interface
st.title("💬 CV Chatbot")
st.caption("Ask anything about the uploaded CV. Answers are grounded only in its content.")

API_KEY = os.getenv("OPENROUTER_API_KEY", "")

if st.session_state.rag is None:
    st.info("Upload a CV (PDF or TXT) from the sidebar to start chatting.")
    st.stop()

if not API_KEY:
    st.warning("OPENROUTER_API_KEY environment variable is not set. Set it and restart the app.")
    st.stop()

# Replay history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# New question
question = st.chat_input("Ask a question about the CV...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = answer_question(st.session_state.rag, question, api_key=API_KEY)
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
