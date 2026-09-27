from __future__ import annotations

import os
import sqlite3
from typing import Generator

import psycopg2
from psycopg2.extras import RealDictCursor


SQLITE_PATH = os.getenv(
    "SQLITE_PATH",
    "database/rezpharma.db"
)


class SQLiteConnectionWrapper:

    def __init__(self, conn):
        self._conn = conn

    def cursor(self):
        return SQLiteCursorWrapper(
            self._conn.cursor()
        )

    def close(self):
        self._conn.close()

    def commit(self):
        self._conn.commit()


class SQLiteCursorWrapper:

    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._cursor.close()

    def execute(self, *args, **kwargs):
        return self._cursor.execute(*args, **kwargs)

    def fetchone(self):
        return self._cursor.fetchone()

    def fetchall(self):
        return self._cursor.fetchall()

    def __getattr__(self, name):
        return getattr(self._cursor, name)



def postgres_configured():

    return bool(
        os.getenv("DATABASE_URL")
        or os.getenv("PGHOST")
    )



def connect_db():

    if postgres_configured():

        url = os.getenv(
            "DATABASE_URL",
            ""
        ).strip()

        if url.startswith("postgres"):
            return psycopg2.connect(
                url,
                cursor_factory=RealDictCursor
            )

        return psycopg2.connect(
            host=os.getenv("PGHOST"),
            port=os.getenv("PGPORT", "5432"),
            user=os.getenv("PGUSER", "postgres"),
            password=os.getenv("PGPASSWORD"),
            dbname=os.getenv("PGDATABASE", "railway"),
            cursor_factory=RealDictCursor
        )


    conn = sqlite3.connect(
        SQLITE_PATH,
        check_same_thread=False
    )

    conn.row_factory = sqlite3.Row

    return SQLiteConnectionWrapper(conn)



def get_db() -> Generator:

    conn = connect_db()

    try:
        yield conn

    finally:
        conn.close()



def init_db():

    if not postgres_configured():
        return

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
                )
                """
            )

        conn.commit()

    finally:

        conn.close()