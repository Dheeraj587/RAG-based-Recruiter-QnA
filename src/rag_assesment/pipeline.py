
from functools import lru_cache

from rag_assesment.config import (
    RESUMES,
    JDS,
    STORE,
    EMBEDDING_MODEL,
    GROQ_API_KEY,
    GROQ_MODEL
)

from rag_assesment.ingestion import load_documents
from rag_assesment.retriever import Retriever
from rag_assesment.generator import answer_question


# --------------------------------------------------
# 1. Create and cache Retriever
# --------------------------------------------------

@lru_cache(maxsize=1)
def get_retriever():
    """
    Initialize the Retriever only once.

    This avoids loading the SentenceTransformer model
    repeatedly for every user question.
    """
    return Retriever(EMBEDDING_MODEL, STORE)


# --------------------------------------------------
# 2. Build FAISS and BM25 indexes
# --------------------------------------------------

def build_index(chunking="fixed"):
    """
    Load resumes and job descriptions,
    split documents into chunks,
    generate embeddings,
    and build FAISS and BM25 indexes.
    """

    docs = load_documents(RESUMES, JDS)

    # Build index using the selected chunking strategy
    retriever = get_retriever()

    total_chunks = retriever.build(docs, chunking)

    return total_chunks


# --------------------------------------------------
# 3. Ask questions using RAG
# --------------------------------------------------

def ask(query, **options):
    """
    Retrieve relevant document chunks and
    generate an answer using Groq.
    """

    # Get cached retriever
    retriever = get_retriever()

    # Retrieve relevant chunks
    results = retriever.search(query, **options)

    # Generate answer using Groq
    answer = answer_question(
        query,
        results,
        GROQ_API_KEY,
        GROQ_MODEL
    )

    return answer, results
