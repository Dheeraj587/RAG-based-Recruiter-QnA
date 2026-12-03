from src.rag_assesment.config import (
    ROOT,
    RESUMES,
    JDS,
    EMBEDDING_MODEL,
    GOOGLE_MODEL,
    GOOGLE_API_KEY,
)

print("Project root:", ROOT)
print("Resumes folder:", RESUMES)
print("Job descriptions folder:", JDS)
print("Embedding model:", EMBEDDING_MODEL)
print("LLM model:", GOOGLE_MODEL)
print("Gemini API key loaded:", bool(GOOGLE_API_KEY))