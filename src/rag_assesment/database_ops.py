
from sqlalchemy import select
from sqlalchemy.orm import Session

from rag_assesment.database import SessionLocal
from rag_assesment.models import (
    Candidate,
    JobDescription,
    Document,
    Chunk,
)


def save_resume(
    file_name: str,
    candidate_name: str,
    chunks: list[str],
    skills: list[str] | None = None,
    email: str | None = None,
):
    """Save candidate, resume document, and chunks in one transaction."""

    with SessionLocal.begin() as session:
        candidate = Candidate(
            name=candidate_name,
            email=email,
            skills=skills or [],
        )
        session.add(candidate)
        session.flush()  # Generate candidate_id before creating document

        document = Document(
            file_name=file_name,
            document_type="resume",
            candidate_id=candidate.candidate_id,
        )
        session.add(document)
        session.flush()  # Generate document_id

        chunk_objects = [
            Chunk(
                document_id=document.document_id,
                chunk_index=index,
                text=chunk_text,
                chunk_metadata={
                    "source": file_name,
                    "chunking_method": "fixed",
                },
            )
            for index, chunk_text in enumerate(chunks)
        ]

        session.add_all(chunk_objects)

        # Return IDs before the transaction closes
        return {
            "candidate_id": candidate.candidate_id,
            "document_id": document.document_id,
            "chunk_ids": [chunk.chunk_id for chunk in chunk_objects],
        }


def save_job_description(
    file_name: str,
    title: str,
    company: str,
    description: str,
    chunks: list[str],
    required_skills: list[str] | None = None,
):
    """Save job description, document, and chunks."""

    with SessionLocal.begin() as session:
        job = JobDescription(
            title=title,
            company=company,
            description=description,
            required_skills=required_skills or [],
        )
        session.add(job)
        session.flush()

        document = Document(
            file_name=file_name,
            document_type="job_description",
            job_id=job.job_id,
        )
        session.add(document)
        session.flush()

        chunk_objects = [
            Chunk(
                document_id=document.document_id,
                chunk_index=index,
                text=chunk_text,
                chunk_metadata={
                    "source": file_name,
                    "chunking_method": "fixed",
                },
            )
            for index, chunk_text in enumerate(chunks)
        ]

        session.add_all(chunk_objects)

        return {
            "job_id": job.job_id,
            "document_id": document.document_id,
            "chunk_ids": [chunk.chunk_id for chunk in chunk_objects],
        }


def get_chunks_by_document_type(
    document_type: str,
) -> list[dict]:
    """Retrieve chunks for resumes or job descriptions."""

    with SessionLocal() as session:
        statement = (
            select(Chunk, Document)
            .join(Document, Chunk.document_id == Document.document_id)
            .where(Document.document_type == document_type)
        )

        results = session.execute(statement).all()

        return [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "document_id": document.document_id,
                "file_name": document.file_name,
                "document_type": document.document_type,
                "metadata": chunk.chunk_metadata,
            }
            for chunk, document in results
        ]
