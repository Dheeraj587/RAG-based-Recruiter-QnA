from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase,sessionmaker

# project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# SQLITE database file
DATABASE_DIR =PROJECT_ROOT / 'data'
DATABASE_DIR.mkdir(parents=True,exist_ok=True)

DATABASE_URL = f"sqlite:///{DATABASE_DIR / 'rag.db'}"

# for SQlite this allows connections from different threads
engine =create_engine(
    DATABASE_URL,
    connect_args={'check_same_thread':False},
    echo=False,
)

SessionLocal =sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)

class Base(DeclarativeBase):
    pass

def create_tables():
    """create all tables defined in models.py"""
    from rag_assesment import models

    Base.metadata.create_all(bind=engine)
    