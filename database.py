import os, psycopg2
from psycopg2.extras import RealDictCursor
DATABASE_URL = os.getenv("DATABASE_URL", "")

def get_db():
    if not DATABASE_URL: return None
    conn = psycopg2.connect(DATABASE_URL, cursor_factory=RealDictCursor)
    try: yield conn
    finally: conn.close()

def init_db():
    if not DATABASE_URL: return
    conn = psycopg2.connect(DATABASE_URL)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS researchers (
            id SERIAL PRIMARY KEY, email TEXT UNIQUE NOT NULL, 
            password_hash TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS cases (
            id SERIAL PRIMARY KEY, researcher_id INTEGER REFERENCES researchers(id),
            title TEXT, payload JSONB, result JSONB, 
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
    """)
    conn.commit()
    conn.close()
