#!/usr/bin/env python3
"""
RezpharmaCDSS - Cloud API entry point (Railway).

Runs with either:
    python main.py --port $PORT
    uvicorn main:app --host 0.0.0.0 --port $PORT
"""

import os
import argparse

import psycopg2
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

# Railway injects DATABASE_URL when the Postgres service is referenced.
DATABASE_URL = os.getenv("DATABASE_URL", "")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

app = FastAPI(title="RezpharmaCDSS Cloud API", version="2.0.0")


def get_db_connection():
    if not DATABASE_URL:
        raise HTTPException(
            status_code=500,
            detail="DATABASE_URL environment variable is missing."
        )
    # Internal Railway network usually needs no SSL; public proxy needs it.
    try:
        return psycopg2.connect(DATABASE_URL, connect_timeout=10)
    except psycopg2.OperationalError:
        sep = "&" if "?" in DATABASE_URL else "?"
        return psycopg2.connect(DATABASE_URL + sep + "sslmode=require", connect_timeout=10)


class ScreenRequest(BaseModel):
    drugs: List[str]


@app.get("/")
def read_root():
    return {
        "status": "online",
        "service": "RezpharmaCDSS FastAPI Brain",
        "environment": "Railway Cloud",
        "database": "PostgreSQL",
    }


@app.get("/health")
def health():
    try:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM ddi_interactions;")
        n = cur.fetchone()[0]
        cur.close()
        conn.close()
        return {"status": "healthy", "database": "connected", "ddi_rules": n}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.post("/api/v1/screen")
def screen_interactions(req: ScreenRequest):
    if len(req.drugs) < 2:
        raise HTTPException(status_code=400, detail="Provide at least 2 drugs.")

    try:
        conn = get_db_connection()
        cur = conn.cursor()

        lower_drugs = [d.strip().lower() for d in req.drugs]

        query = """
            SELECT p.generic_name, v.generic_name, d.severity, d.mechanism
            FROM ddi_interactions d
            JOIN drugs p ON d.perpetrator_drug_id = p.drug_id
            JOIN drugs v ON d.victim_drug_id = v.drug_id
            WHERE LOWER(p.generic_name) = ANY(%s)
              AND LOWER(v.generic_name) = ANY(%s)
              AND p.drug_id != v.drug_id
        """
        cur.execute(query, (lower_drugs, lower_drugs))
        rows = cur.fetchall()

        alerts = [
            {
                "perpetrator": r[0],
                "victim": r[1],
                "severity": r[2],
                "mechanism": r[3],
            }
            for r in rows
        ]

        cur.close()
        conn.close()

        return {
            "query_drugs": req.drugs,
            "alert_count": len(alerts),
            "alerts": alerts,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


def main():
    parser = argparse.ArgumentParser(description="RezpharmaCDSS API server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    args = parser.parse_args()

    import uvicorn
    print(f"Starting RezpharmaCDSS API on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()