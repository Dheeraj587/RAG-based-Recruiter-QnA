import streamlit as st
from rag_assesment.pipeline import ask
from rag_assesment.config import RESUMES, JDS



st.set_page_config(page_title="Advanced JD Resume RAG", page_icon="🔎")
st.title("Advanced RAG — JD/Resume Q&A")
st.caption("FAISS dense · BM25 · hybrid search · RRF · metadata filtering")
with st.sidebar:
    mode = st.selectbox("Retrieval mode", ["hybrid", "dense", "keyword"])
    k = st.slider("Top-K", 1, 15, 5)
    threshold = st.slider("Similarity threshold (cosine)", 0.0, 1.0, 0.25, 0.05)
    dtype = st.selectbox("Document type", ["all", "resume", "job_description"])
    source = st.text_input("Exact source filename (optional)")
    st.caption(f"Resumes: {RESUMES}\n\nJob descriptions: {JDS}")
q = st.text_area("Ask about candidates or job requirements", placeholder="Which candidates have Python and RAG experience?")
if st.button("Search and answer", type="primary", disabled=not q.strip()):
    with st.spinner("Searching..."):
        try:
            response, hits = ask(q, mode=mode, top_k=k, threshold=threshold, document_type=dtype, source=source)
            st.subheader("Answer"); st.write(response)
            st.subheader(f"Retrieved chunks: {len(hits)}")
            for n, hit in enumerate(hits, 1):
                with st.expander(f"{n}. {hit['metadata']['source']} | cosine {hit['score']:.3f}"):
                    st.write(hit["text"]); st.json(hit["metadata"])
        except FileNotFoundError: st.error("Index not found. Run python build_index.py first.")
        except Exception as e: st.exception(e)
