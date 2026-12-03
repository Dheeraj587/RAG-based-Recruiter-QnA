from pathlib import Path
from pypdf import PdfReader
from docx import Document

def read_document(path: Path) -> str:
    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".pdf":
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(path)).pages)
    if path.suffix.lower() == ".docx":
        return "\n".join(p.text for p in Document(str(path)).paragraphs)
    return ""

def load_documents(resumes: Path, jds: Path) -> list[dict]:
    records = []
    for folder, kind in [(resumes, "resume"), (jds, "job_description")]:
        folder.mkdir(parents=True, exist_ok=True)
        for path in folder.rglob("*"):
            if path.is_file() and path.suffix.lower() in {".txt", ".pdf", ".docx"}:
                text = read_document(path).strip()
                if text:
                    records.append({"text": text, "metadata": {
                        "source": path.name, "document_type": kind,
                        "candidate": path.stem if kind == "resume" else "",
                        "job_title": path.stem if kind == "job_description" else ""
                    }})
    return records
