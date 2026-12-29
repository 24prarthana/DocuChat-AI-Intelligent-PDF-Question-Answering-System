import streamlit as st
from rag_engine import build_index, answer_question

st.set_page_config(page_title="DocuChat AI", page_icon="📚", layout="wide")
st.title("📚 DocuChat AI")
st.caption("Retrieval-Augmented Generation (RAG) over your PDF documents")
st.warning("Use public, synthetic or de-identified documents. Do not upload confidential or patient records.")

with st.sidebar:
    st.header("Settings")
    st.write("Configure an LLM API in `.env` for generated answers.")
    st.caption("Without an API key, the app returns retrieved excerpts rather than generated answers.")

files = st.file_uploader("Upload PDF documents", type=["pdf"], accept_multiple_files=True)
if st.button("Build knowledge base", type="primary", disabled=not files):
    with st.spinner("Extracting, chunking and embedding documents..."):
        try:
            count = build_index(files)
            st.session_state["indexed"] = True
            st.success(f"Indexed {count} text chunks from {len(files)} document(s).")
        except Exception as e:
            st.error(f"Indexing failed: {e}")

question = st.text_input("Ask a question about your documents", placeholder="What are the main findings?")
if st.button("Ask", disabled=not st.session_state.get("indexed", False)):
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Retrieving relevant passages and generating an answer..."):
            answer, sources = answer_question(question)
            st.session_state["answer"] = answer
            st.session_state["sources"] = sources

if "answer" in st.session_state:
    st.subheader("Answer")
    st.write(st.session_state["answer"])
    st.subheader("Retrieved sources")
    for i, src in enumerate(st.session_state.get("sources", []), 1):
        with st.expander(f"[{i}] {src['source']} — page {src['page']} (similarity distance: {src['distance']:.3f})"):
            st.write(src["text"])
