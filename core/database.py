"""Neon connection and schema initialization."""

import os
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector


_initialized_databases = set()


def _ensure_schema(conn, database_url):
    if database_url in _initialized_databases:
        return

    # Serialize first use across workers. Existing installations need no DDL rights.
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(734913, 1)")
        ready = conn.execute("""
            SELECT to_regtype('vector') IS NOT NULL
               AND to_regclass('video_chunks') IS NOT NULL
               AND to_regclass('document_parent_chunks') IS NOT NULL
               AND to_regclass('document_chunks') IS NOT NULL
        """).fetchone()[0]
        if not ready:
            try:
                conn.execute(Path(__file__).with_name("schema.sql").read_text())
            except psycopg.errors.InsufficientPrivilege as error:
                raise RuntimeError(
                    "Database setup needs permission to enable pgvector and create "
                    "tables. Use the Neon database owner for initial setup."
                ) from error

    _initialized_databases.add(database_url)


def get_connection():
    from dotenv import load_dotenv
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL missing from .env")

    conn = psycopg.connect(database_url)
    try:
        _ensure_schema(conn, database_url)
        register_vector(conn)
    except Exception:
        conn.close()
        raise

    return conn
