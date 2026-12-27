
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import declarative_base, sessionmaker
from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Load local development settings while allowing platform environment variables
# to take precedence. SQLite remains the default for local development.
load_dotenv(BASE_DIR / ".env")
DATABASE_URL = os.getenv("DATABASE_URL") or f"sqlite:///{BASE_DIR / 'twiggy.db'}"

# SQLite-only connection options must not be passed to PostgreSQL drivers.
engine_options = {}
if make_url(DATABASE_URL).get_backend_name() == "sqlite":
    engine_options["connect_args"] = {"check_same_thread": False}

engine = create_engine(DATABASE_URL, **engine_options)

# Database session
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

# Base class for database models
Base = declarative_base()

def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()