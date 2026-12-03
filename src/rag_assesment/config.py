
from pathlib import Path
import os
from dotenv import load_dotenv

# Project root: advanced-rag-jd-resume
ROOT = Path(__file__).resolve().parents[2]

# Load .env from the project root
load_dotenv(ROOT / ".env")

RESUMES = ROOT / "data" / "resumes"
JDS = ROOT / "data" / "job_descriptions"
STORE = ROOT / "storage"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

GROQ_API_KEY = os.getenv("GROQ_API_KEY","")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-20b"
)
