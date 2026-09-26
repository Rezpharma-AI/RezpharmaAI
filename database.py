"""PostgreSQL connection helpers for RezpharmaCDSS.

Supports Railway's complete DATABASE_URL or the individual PG* variables.
Keeps RealDictCursor for existing workspace/router code that expects
dictionary-like database rows.
"""

from __future__ import annotations

import os
from typing import Generator

import psycopg2
from psycopg2.extras import RealDictCursor


def get_database_connect_kwargs() -> dict:
    """Build psycopg2 connection kwargs from Railway PG variables."""
    host = os.getenv("PGHOST", "").strip()
    port = os.getenv("PGPORT", "5432").strip() or "5432"
    user = os.getenv("PGUSER", "postgres").strip() or "postgres"
    password = os.getenv("PGPASSWORD", "")
    database = os.getenv("PGDATABASE", "railway").strip() or "railway"

    if not host:
        raise RuntimeError("PostgreSQL host is not configured (PGHOST missing)")
    if not password:
        raise RuntimeError(
            "PostgreSQL password is not configured (PGPASSWORD missing)"
        )

    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "dbname": database,
        "connect_timeout": 10,
    }


def get_database_dsn():
    """Return either the complete DATABASE_URL or PG connection kwargs.

    A valid PostgreSQL URL is preferred. If Railway has supplied only a
    hostname or another malformed DATABASE_URL, fall back to the PG* vars.
    """
    url = os.getenv("DATABASE_URL", "").strip()
    if "://" in url:
        return url
    return get_database_connect_kwargs()


def connect_db():
    """Open a PostgreSQL connection using the best available configuration."""
    kwargs_or_url = get_database_dsn()
    if isinstance(kwargs_or_url, dict):
        return psycopg2.connect(
            cursor_factory=RealDictCursor,
            **kwargs_or_url,
        )
    return psycopg2.connect(
        kwargs_or_url,
        cursor_factory=RealDictCursor,
    )


def get_db() -> Generator:
    """Yield one PostgreSQL connection using dictionary-like rows."""
    conn = connect_db()
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    """Create the application tables if they do not already exist."""
    conn = connect_db()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS researchers (
                    id SERIAL PRIMARY KEY,
                    email TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT NOW()
                );

                CREATE TABLE IF NOT EXISTS cases (
                    id SERIAL PRIMARY KEY,
                    researcher_id INT REFERENCES researchers(id),
                    title TEXT,
                    payload JSONB,
                    result JSONB,
                    created_at TIMESTAMP DEFAULT NOW()
                );
                """
            )
        conn.commit()
    finally:
        conn.close()
