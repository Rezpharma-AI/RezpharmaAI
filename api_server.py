"""RezpharmaCDSS Cloud API v5.0 - corrected production API."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import secrets
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import jwt
import redis
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field, field_validator
from psycopg2.extras import execute_values

from advisor import (
    POLICY_BANNER,
    PRIVACY_STATEMENT,
    CUSUMDriftMonitor,
    DecisionTheoreticAdvisor,
    PolicyGate,
    PolicyViolationError,
    posterior_from_log_lr,
)
from blackboard import Evidence, NormalPosterior, ParticleSet, ProbabilisticBlackboard
from database import connect_db
from redis_client import get_redis

APP_VERSION = "5.0.0"
import sqlite3

DB_PATH = "database/rezpharma.db"
DB_CONFIGURED = True

def get_db():
    return sqlite3.connect(DB_PATH)
REDIS_URL = os.getenv("REDIS_URL", "").strip()
JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
SIM_KEY = os.getenv("SIM_KEY", "").strip()
PSEUDONYM_SALT = os.getenv("PSEUDONYM_SALT", "rezpharma-ephemeral-salt-v5")
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", "900"))
ALGORITHM = "HS256"

app = FastAPI(title="RezpharmaCDSS Cloud API", version=APP_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://www.rezpharmacdss.me",
        "https://rezpharmacdss.me",
        "http://localhost",
        "http://127.0.0.1",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
SESSIONS: Dict[str, dict] = {}
_RATE: Dict[str, List[float]] = {}
ADVISOR = DecisionTheoreticAdvisor(max_alerts=3, drift_monitor=CUSUMDriftMonitor())


class Labs(BaseModel):
    potassium: Optional[float] = None
    baseline_qtc: float = 440.0
    scr_series: List[float] = Field(default_factory=list)
    scr_interval_h: float = 24.0
    albumin: float = 3.8
    bilirubin: float = 0.8
    inr: float = 1.0
    ascites: int = 1
    encephalopathy: int = 1


class Imaging(BaseModel):
    ef_echo: Optional[float] = None
    ef_pocus: Optional[float] = None
    ef_cmr: Optional[float] = None


class TDM(BaseModel):
    drug: str
    dose_mg: float
    level1: Optional[float] = None
    t1_h: float = 1.0
    level2: Optional[float] = None
    t2_h: float = 6.0


class PatientRegimen(BaseModel):
    patient_ref: str = Field(..., max_length=64)
    drugs: List[str] = Field(..., min_length=1, max_length=40)
    age: float = 65.0
    weight_kg: float = 75.0
    sex: str = "male"
    labs: Labs = Field(default_factory=Labs)
    imaging: Imaging = Field(default_factory=Imaging)
    tdm: Optional[TDM] = None
    purpose: str = "research"
    consent_affirmed: bool = False

    @field_validator("sex")
    @classmethod
    def validate_sex(cls, value: str) -> str:
        value = (value or "male").strip().lower()
        if value not in {"male", "female"}:
            return "male"
        return value

    @field_validator("purpose")
    @classmethod
    def validate_purpose(cls, value: str) -> str:
        value = (value or "research").strip().lower()
        if value not in {"research", "clinical_tool"}:
            raise ValueError("purpose must be research or clinical_tool")
        return value


class AuthRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class LegacyScreenRequest(BaseModel):
    patient_id: str = "anonymous"
    drugs: List[str] = Field(..., min_length=1, max_length=40)


class FeedbackRequest(BaseModel):
    p_pred: float = Field(..., ge=0.0, le=1.0)
    outcome: int = Field(..., ge=0, le=1)


class EraseRequest(BaseModel):
    session_id: str


class CaseRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    payload: Dict[str, Any] = Field(default_factory=dict)
    result: Dict[str, Any] = Field(default_factory=dict)


class IngestBatch(BaseModel):
    wipe: bool = False
    secret: str
    create_tables: bool = False
    create_indexes: bool = False
    drugs: List[List[Any]] = Field(default_factory=list)
    ddis: List[List[Any]] = Field(default_factory=list)


class ADRRequest(BaseModel):
    drugs: List[str] = Field(..., min_length=1, max_length=40)
    limit_per_drug: int = Field(default=250, ge=1, le=500)


QT_LIABILITY = {
    "amiodarone": 12,
    "clarithromycin": 8,
    "sotalol": 15,
    "trazodone": 5,
    "haloperidol": 8,
    "fingolimod": 8,
    "tacrolimus": 4,
    "cyclosporine": 2,
    "quetiapine": 6,
    "ondansetron": 4,
}

PK_PRIORS = {
    "vancomycin": {"cl": 5.5, "v": 55.0},
    "gentamicin": {"cl": 5.0, "v": 18.0},
    "warfarin": {"cl": 0.2, "v": 8.0},
    "tacrolimus": {"cl": 25.0, "v": 300.0},
}

SYNONYMS = {
    "asa": "Acetylsalicylic acid",
    "aspirin": "Acetylsalicylic acid",
    "coumadin": "Warfarin",
    "cordarone": "Amiodarone",
    "zocor": "Simvastatin",
    "biaxin": "Clarithromycin",
    "depakote": "Valproic Acid",
}


def _norm(name: str) -> str:
    value = str(name or "").strip()
    low = value.lower()
    return SYNONYMS.get(low, value.title())


def _norm_preserve_drugbank(name: str) -> str:
    value = str(name or "").strip()
    if value.upper().startswith("DB") and value[2:].isdigit():
        return value.upper()
    return _norm(value)


def _db_conn():
    from database import connect_db
    return connect_db()


def _redis_conn():
    if not REDIS_URL:
        raise RuntimeError("REDIS_URL is not configured")
    return redis.Redis.from_url(
        REDIS_URL,
        decode_responses=True,
        socket_connect_timeout=5,
    )


def _db_ok() -> bool:
    try:
        conn = _db_conn()
        try:
            cur = conn.cursor()
            cur.execute("SELECT 1")
            cur.fetchone()
            cur.close()
        finally:
            conn.close()
        return True
    except Exception as exc:
        print("DB_HEALTH_ERROR:", repr(exc))
        return False


def _redis_ok() -> bool:
    try:
        return bool(_redis_conn().ping())
    except Exception:
        return False


def init_db() -> None:
    print("SQLite mode: using existing rezpharma.db")

    conn = _db_conn()

    try:
        cur = conn.cursor()

        cur.execute("""
        CREATE TABLE IF NOT EXISTS researchers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        )
        """)

        conn.commit()

    finally:
        conn.close()


@app.on_event("startup")
def startup_event():
    if not JWT_SECRET:
        print("WARNING: JWT_SECRET is not configured; authentication will be unavailable")
    try:
        init_db()
    except Exception as exc:
        print("DB STARTUP ERROR:", repr(exc))
    print(f"RezpharmaCDSS API {APP_VERSION} startup complete")


@app.middleware("http")
async def request_middleware(request: Request, call_next):
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = [t for t in _RATE.get(ip, []) if now - t < 60.0]
    if len(window) >= 120:
        return JSONResponse(
            status_code=429,
            content={"error": "rate-limited", "policy": POLICY_BANNER},
        )
    window.append(now)
    _RATE[ip] = window

    rid = uuid.uuid4().hex[:12]
    t0 = time.time()
    try:
        response = await call_next(request)
    except Exception as exc:
        print(f"[error] rid={rid} path={request.url.path} error={repr(exc)}")
        raise

    response.headers["X-Request-ID"] = rid
    response.headers["X-CDSS-Policy"] = POLICY_BANNER
    ms = int((time.time() - t0) * 1000)
    ip_hash = hashlib.sha256(ip.encode()).hexdigest()[:8]
    print(
        f"[access] rid={rid} ip={ip_hash} {request.method} "
        f"{request.url.path} {response.status_code} {ms}ms"
    )
    return response


def _create_token(email: str, user_id: int) -> str:
    if not JWT_SECRET:
        raise HTTPException(503, "JWT_SECRET is not configured")
    payload = {
        "sub": email,
        "id": int(user_id),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=60),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=ALGORITHM)


def _require_user(authorization: Optional[str]) -> dict:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing Bearer token")
    if not JWT_SECRET:
        raise HTTPException(503, "JWT_SECRET is not configured")

    token = authorization.split(" ", 1)[1].strip()
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(401, "Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(401, "Invalid token")


    clean = [str(n).strip() for n in names if str(n).strip()]
    if not clean:
        return [], []

    # FIX: Resolve synonyms BEFORE querying the database
    resolved_names = [_norm_preserve_drugbank(n) for n in clean]

    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            lows = [n.lower() for n in resolved_names]
            ids = [n.upper() if n.upper().startswith("DB") and n[2:].isdigit() else n for n in resolved_names]
            p0 = ','.join(['?'] * len(lows))
            p1 = ','.join(['?'] * len(ids))
            cur.execute(
                f"""
                SELECT drug_id, generic_name
                FROM drugs
                WHERE lower(generic_name) IN ({p0})
                   OR upper(drug_id) IN ({p1})
                ORDER BY generic_name
                """,
                lows + ids,
            )
            rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    by_input = {}
    for row in rows:
        by_input[row["drug_id"].lower()] = row
        by_input[row["generic_name"].lower()] = row

    resolved, unresolved = [], []
    seen = set()
    for original in clean:
        row = by_input.get(original.lower())
        if not row:
            normalized = _norm_preserve_drugbank(original)
            row = by_input.get(normalized.lower())
        if not row:
            unresolved.append(original)
            continue
        if row["drug_id"] not in seen:
            resolved.append({
                "input": original,
                "drug_id": row["drug_id"],
                "generic_name": row["generic_name"],
            })
            seen.add(row["drug_id"])
    return resolved, unresolved


def _m2_joint_map(dose_mg: float, observations: List[Tuple[float, float]], cl_pop: float, v_pop: float) -> dict:
    """Compute the same MAP grid used by M2, retaining both CL and V estimates."""
    best = -math.inf
    best_cl = cl_pop
    best_v = v_pop
    cl_grid: List[Tuple[float, float]] = []
    v_grid: List[Tuple[float, float]] = []

    for i in range(61):
        cl = cl_pop * math.exp(-1.2 + 2.4 * i / 60.0)
        for j in range(41):
            v = v_pop * math.exp(-0.8 + 1.6 * j / 40.0)
            ke = cl / max(v, 1e-9)
            ll = -0.5 * (math.log(cl / cl_pop) / 0.3) ** 2
            ll += -0.5 * (math.log(v / v_pop) / 0.25) ** 2
            for t, concentration in observations:
                if concentration <= 0:
                    continue
                cp = (dose_mg / v) * math.exp(-ke * t)
                ll += -0.5 * ((concentration - cp) / (0.15 * concentration)) ** 2
            cl_grid.append((cl, ll))
            v_grid.append((v, ll))
            if ll > best:
                best = ll
                best_cl = cl
                best_v = v

    cl_weights = [math.exp(ll - best) for _, ll in cl_grid]
    v_weights = [math.exp(ll - best) for _, ll in v_grid]
    cl_particles = ParticleSet(
        samples=tuple(x for x, _ in cl_grid),
        weights=tuple(cl_weights),
    )
    v_particles = ParticleSet(
        samples=tuple(x for x, _ in v_grid),
        weights=tuple(v_weights),
    )
    cl_m = cl_particles.moments()
    v_m = v_particles.moments()
    return {
        "map_cl_l_h": best_cl,
        "map_v_l": best_v,
        "cl_posterior": {"mu": cl_m.mu, "sigma": cl_m.sigma},
        "v_posterior": {"mu": v_m.mu, "sigma": v_m.sigma},
        "half_life_h": math.log(2.0) * best_v / max(best_cl, 1e-9),
    }


def _screen_ddis(names: List[str]) -> Optional[List[dict]]:
    if not DB_CONFIGURED:
        return None

    clean = [str(n).strip() for n in names if str(n).strip()]
    if not clean:
        return []

    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                low = [n.lower() for n in clean]
                ids_list = [n.upper() if n.upper().startswith("DB") and n[2:].isdigit() else n for n in clean]
                p0 = ','.join(['?'] * len(low))
                p1 = ','.join(['?'] * len(ids_list))
                cur.execute(
                    f"""
                    SELECT drug_id, generic_name
                    FROM drugs
                    WHERE lower(generic_name) IN ({p0})
                       OR drug_id IN ({p1})
                    """,
                    low + ids_list,
                )
                rows = cur.fetchall()
                ids = [r["drug_id"] for r in rows]
                name_by_id = {r["drug_id"]: r["generic_name"] for r in rows}

                hits: List[dict] = []
                if len(ids) >= 2:
                    p0 = ','.join(['?'] * len(ids))
                    p1 = ','.join(['?'] * len(ids))
                    cur.execute(
                        f"""
                        SELECT perpetrator_drug_id, victim_drug_id, mechanism, severity, log_lr
                        FROM ddi_interactions
                        WHERE perpetrator_drug_id IN ({p0})
                          AND victim_drug_id IN ({p1})
                        LIMIT 50
                        """,
                        ids + ids,
                    )
                    for row in cur.fetchall():
                        p = row["perpetrator_drug_id"]
                        v = row["victim_drug_id"]
                        sev = (row["severity"] or "moderate").capitalize()
                        hits.append(
                            {
                                "perpetrator": name_by_id.get(p, p),
                                "victim": name_by_id.get(v, v),
                                "mechanism": row["mechanism"] or "",
                                "severity": sev,
                                "log_lr": float(row["log_lr"] or 0.0),
                            }
                        )
                return hits
        finally:
            conn.close()
    except Exception as exc:
        print("M1_SCREEN_ERROR:", repr(exc))
        return None


def _cockcroft(age: float, wt: float, scr: float, female: bool) -> float:
    scr = max(float(scr), 0.1)
    value = ((140.0 - age) * wt) / (72.0 * scr)
    return value * 0.85 if female else value


def _kinetic_gfr(series: List[float], dt_h: float, age: float, wt: float, female: bool) -> float:
    if len(series) < 2:
        return 0.0
    c1, c2 = series[0] * 10.0, series[-1] * 10.0
    dt_min = max(dt_h, 0.5) * 60.0
    v = 0.6 * wt
    scr_mid = (series[0] + series[-1]) / 2.0
    cl_ss = _cockcroft(age, wt, scr_mid, female) / 1000.0
    g = cl_ss * (scr_mid * 10.0)
    dcdt = (c2 - c1) / dt_min
    cl = (g - v * dcdt) / max((c1 + c2) / 2.0, 0.01)
    return min(max(cl * 1000.0, 5.0), 200.0)


def _sd(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def _bocpd_lite(series: List[float]) -> float:
    if len(series) < 3:
        return 0.0
    best = 0.0
    for t in range(1, len(series)):
        before, after = series[:t], series[t:]
        s1, s2 = _sd(before) or 0.05, _sd(after) or 0.05
        denom = math.sqrt(s1 * s1 / len(before) + s2 * s2 / len(after))
        z = abs(sum(after) / len(after) - sum(before) / len(before)) / denom
        best = max(best, 1.0 / (1.0 + math.exp(-(z - 2.0))))
    return best


def _child_pugh(alb: float, bili: float, inr: float, asc: int, enc: int) -> Tuple[int, str]:
    score = (
        (1 if alb > 3.5 else (2 if alb >= 2.8 else 3))
        + (1 if bili < 2.0 else (2 if bili <= 3.0 else 3))
        + (1 if inr < 1.7 else (2 if inr <= 2.3 else 3))
        + int(asc)
        + int(enc)
    )
    return score, "A" if score <= 6 else ("B" if score <= 9 else "C")


def _fuse_ef(meas: List[Tuple[float, float]]) -> Optional[dict]:
    if not meas:
        return None
    num = sum(ef / (sd * sd) for ef, sd in meas)
    den = sum(1.0 / (sd * sd) for _ef, sd in meas)
    mu = num / den
    sigma = math.sqrt(1.0 / den)
    return {
        "mu": mu,
        "sd": sigma,
        "lo": mu - 1.96 * sigma - 2.5,
        "hi": mu + 1.96 * sigma + 2.5,
    }


def _m2_map_particles(dose, observations, cl_pop, v_pop):
    grid, best = [], -math.inf
    for i in range(61):
        cl = cl_pop * math.exp(-1.2 + 2.4 * i / 60.0)
        for j in range(41):
            v = v_pop * math.exp(-0.8 + 1.6 * j / 40.0)
            ke = cl / v
            ll = -0.5 * (math.log(cl / cl_pop) / 0.3) ** 2
            ll += -0.5 * (math.log(v / v_pop) / 0.25) ** 2
            for t, concentration in observations:
                cp = (dose / v) * math.exp(-ke * t)
                ll += -0.5 * ((concentration - cp) / (0.15 * concentration)) ** 2
            grid.append((cl, ll))
            best = max(best, ll)
    return ParticleSet(
        samples=tuple(item[0] for item in grid),
        weights=tuple(math.exp(item[1] - best) for item in grid),
    )


def _sweep_sessions():
    cutoff = time.time() - SESSION_TTL
    for sid in [k for k, v in SESSIONS.items() if v.get("created", 0) < cutoff]:
        SESSIONS.pop(sid, None)


def _put_session(payload: dict) -> str:
    _sweep_sessions()
    sid = uuid.uuid4().hex[:12]
    payload["created"] = time.time()
    SESSIONS[sid] = payload
    return sid


def _drug_search(q: str, limit: int) -> List[dict]:
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            ql = q.lower()
            contains = "%" + ql + "%"
            prefix = ql + "%"
            id_contains = "%" + q.upper() + "%"
            cur.execute(
                """
                SELECT drug_id, generic_name
                FROM drugs
                WHERE lower(generic_name) LIKE ?
                   OR lower(drug_id) LIKE ?
                ORDER BY
                    CASE
                        WHEN lower(generic_name) = ? THEN 0
                        WHEN lower(generic_name) LIKE ? THEN 1
                        WHEN upper(drug_id) LIKE ? THEN 2
                        ELSE 3
                    END,
                    generic_name
                LIMIT ?
                """,
                (contains, contains, ql, prefix, id_contains, limit),
            )
            return [
                {
                    "drug_id": row["drug_id"],
                    "generic_name": row["generic_name"],
                }
                for row in cur.fetchall()
            ]
    finally:
        conn.close()


@app.get("/")
def root():
    return {
        "service": "RezpharmaCDSS Cloud API",
        "version": APP_VERSION,
        "policy": POLICY_BANNER,
        "modules": ["M1_DDI", "M2_PKPD", "M3_LABS", "M4_IMAGING", "BLACKBOARD", "ADVISOR"],
    }


@app.get("/health")
def health():
    db = _db_ok()
    rd = _redis_ok()
    payload = {
        "status": "ok" if db and rd else "degraded",
        "version": APP_VERSION,
        "kb": "sqlite" if db else "offline",
        "redis": "ok" if rd else "offline",
        "drugs_table": db,
    }
    return JSONResponse(status_code=200 if db and rd else 503, content=payload)


@app.get("/policy")
def policy():
    return {
        "clinical_policy": POLICY_BANNER,
        "privacy": PRIVACY_STATEMENT,
        "alert_budget": ADVISOR.max_alerts,
    }


@app.get("/api/v1/drugs/search")
def drug_search(q: str = "", limit: int = 8):
    q = (q or "").strip()
    try:
        limit = max(1, min(int(limit or 8), 20))
    except (TypeError, ValueError):
        limit = 8

    if len(q) < 2:
        return []
    if not os.path.exists(DB_PATH):
        raise HTTPException(503, "Drug knowledge base unavailable")

    try:
        return _drug_search(q, limit)
    except Exception as exc:
        print("DRUG_SEARCH_ERROR:", repr(exc))
        raise HTTPException(503, "Drug knowledge base unavailable")


@app.post("/api/v1/auth/register")
def register(req: AuthRequest):
    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                email = str(req.email).lower()
                cur.execute("SELECT id FROM researchers WHERE email=?", (email,))
                if cur.fetchone():
                    raise HTTPException(400, "Email already registered")
                cur.execute(
                    "INSERT INTO researchers(email, password_hash) VALUES(?,?)",
                    (email, pwd_context.hash(req.password)),
                )
                user_id = cur.lastrowid
            conn.commit()
        finally:
            conn.close()
        return {"access_token": _create_token(email, user_id)}
    except HTTPException:
        raise
    except Exception as exc:
        print("AUTH_REGISTER_ERROR:", repr(exc))
        raise HTTPException(503, "Authentication database unavailable")


@app.post("/api/v1/auth/login")
def login(req: AuthRequest):
    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                email = str(req.email).lower()
                cur.execute("SELECT id, password_hash FROM researchers WHERE email=?", (email,))
                row = cur.fetchone()
        finally:
            conn.close()

        if not row or not pwd_context.verify(req.password, row["password_hash"]):
            raise HTTPException(401, "Invalid credentials")
        return {"access_token": _create_token(email, row["id"])}
    except HTTPException:
        raise
    except Exception as exc:
        print("AUTH_LOGIN_ERROR:", repr(exc))
        raise HTTPException(503, "Authentication database unavailable")


@app.get("/api/v1/auth/me")
def me(authorization: Optional[str] = Header(default=None)):
    return _require_user(authorization)


@app.post("/api/v1/m1/analyze")
def m1_analyze(req: LegacyScreenRequest):
    names = [_norm_preserve_drugbank(d) for d in req.drugs]
    hits = _screen_ddis(names)
    live = hits is not None
    hits = hits or []
    if not hits:
        hits = [{
            "perpetrator": "Regimen",
            "victim": " + ".join(names),
            "mechanism": "No clinically significant interaction detected or knowledge base unavailable.",
            "severity": "None",
            "log_lr": 0.0,
        }]
    return {
        "interactions": hits,
        "interactions_found": len(hits) if hits and hits[0].get("severity") != "None" else 0,
        "drugs_analyzed": len(names),
        "live": live,
        "source": "railway_postgres" if live else "fallback",
        "policy": POLICY_BANNER,
    }


def _analyze(req: PatientRegimen) -> dict:
    gate = PolicyGate(purpose=req.purpose, consent_affirmed=req.consent_affirmed)
    try:
        gate.enforce()
    except PolicyViolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    bb = ProbabilisticBlackboard(
        patient_ref=req.patient_ref,
        purpose=req.purpose,
        salt=PSEUDONYM_SALT,
    )
    log: List[str] = []
    raw_alerts: List[dict] = []
    drugs = [_norm_preserve_drugbank(d) for d in req.drugs]
    female = req.sex == "female"

    hits = _screen_ddis(drugs) or []
    dedup: Dict[Tuple[str, str], dict] = {}
    for hit in hits:
        severity = str(hit.get("severity", "moderate")).lower()
        if severity == "none":
            continue

        key = tuple(sorted((str(hit["perpetrator"]), str(hit["victim"]))))
        severity_rank = {
            "contraindicated": 4,
            "severe": 3,
            "moderate": 2,
            "mild": 1,
        }.get(severity, 2)
        if key not in dedup or severity_rank > dedup[key]["rank"]:
            lr = float(hit.get("log_lr") or (3.2 if severity in {"severe", "contraindicated"} else 2.1))
            dedup[key] = {"hit": hit, "rank": severity_rank, "lr": lr}

    for key, item in dedup.items():
        hit = item["hit"]
        lr = item["lr"]
        severity = str(hit["severity"]).lower()
        pid = f"m1:{key[0][:8]}+{key[1][:8]}"
        bb.add_log_lr(f"ddi:{key[0]}+{key[1]}", lr, pid, "M1_DDI")
        p_harm = posterior_from_log_lr(lr)
        log.append(f"M1 · {key[0]} + {key[1]} → LogLR +{lr:.1f} ({severity})")
        raw_alerts.append({
            "harm_proposition": f"DDI: {key[0]} + {key[1]}",
            "mechanism": hit.get("mechanism", ""),
            "p_harm": p_harm,
            "severity": severity,
            "net_benefit": p_harm * 20.0,
            "attention_cost": 1.0,
            "provenance_refs": [pid],
            "recommended_action": "Review the interacting regimen.",
        })

    k_val = req.labs.potassium if req.labs.potassium is not None else 4.2
    bb.add_evidence(
        Evidence("m3:k", "M3_LABS", NormalPosterior(k_val, 0.15), "serum potassium covariate")
    )

    cp_score, cp_cls = _child_pugh(
        req.labs.albumin,
        req.labs.bilirubin,
        req.labs.inr,
        req.labs.ascites,
        req.labs.encephalopathy,
    )
    log.append(f"M3 · Child-Pugh {cp_cls} (score {cp_score})")
    if cp_cls != "A":
        p_harm = posterior_from_log_lr(2.2 if cp_cls == "C" else 1.4)
        raw_alerts.append({
            "harm_proposition": f"Hepatic impairment (Child-Pugh {cp_cls})",
            "mechanism": f"Score {cp_score} → weighted dose adjustment",
            "p_harm": p_harm,
            "severity": "severe" if cp_cls == "C" else "moderate",
            "net_benefit": p_harm * 18.0,
            "attention_cost": 1.0,
            "provenance_refs": ["m3:childpugh"],
            "recommended_action": "Review hepatic function and dose requirements.",
        })

    egfr_post: Optional[NormalPosterior] = None
    if len(req.labs.scr_series) >= 2:
        kegfr = _kinetic_gfr(
            req.labs.scr_series,
            req.labs.scr_interval_h,
            req.age,
            req.weight_kg,
            female,
        )
        p_change = _bocpd_lite(req.labs.scr_series)
        egfr_post = NormalPosterior(kegfr, 15.0)
        bb.add_evidence(Evidence("m3:kegfr", "M3_LABS", egfr_post, "kinetic GFR posterior"))
        log.append(f"M3 · keGFR = {kegfr:.0f} mL/min · BOCPD P(change) = {p_change:.2f}")
        if kegfr < 45:
            p_harm = posterior_from_log_lr(1.8)
            raw_alerts.append({
                "harm_proposition": "Kinetic AKI / falling GFR",
                "mechanism": f"keGFR {kegfr:.0f} mL/min",
                "p_harm": p_harm,
                "severity": "severe",
                "net_benefit": p_harm * 22.0,
                "attention_cost": 1.0,
                "provenance_refs": ["m3:kegfr"],
                "recommended_action": "Review renal trajectory and dose adjustment.",
            })

    measurements = [
        (m, sd)
        for m, sd in (
            (req.imaging.ef_echo, 5.0),
            (req.imaging.ef_pocus, 8.0),
            (req.imaging.ef_cmr, 3.0),
        )
        if m is not None
    ]
    ef = _fuse_ef(measurements)
    if ef:
        bb.add_evidence(
            Evidence(
                "m4:ef",
                "M4_IMAGING",
                NormalPosterior(ef["mu"], ef["sd"]),
                "precision-weighted LVEF fusion",
            )
        )
        log.append(f"M4 · fused LVEF = {ef['mu']:.1f}% ± {ef['sd']:.1f}")
        if ef["mu"] < 40:
            p_harm = posterior_from_log_lr(1.5)
            raw_alerts.append({
                "harm_proposition": "Reduced LVEF (fused imaging)",
                "mechanism": f"EF {ef['mu']:.0f}% with precision-weighted fusion",
                "p_harm": p_harm,
                "severity": "moderate",
                "net_benefit": p_harm * 16.0,
                "attention_cost": 1.0,
                "provenance_refs": ["m4:ef"],
                "recommended_action": "Review cardiac function context.",
            })

    fused_gfr = None
    if req.tdm and req.tdm.level1 is not None:
        tdm_name = req.tdm.drug.lower()
        pk_key = next((key for key in PK_PRIORS if key in tdm_name), None)
        priors = PK_PRIORS.get(pk_key, {"cl": 5.0, "v": 50.0})
        observations = [(req.tdm.t1_h, req.tdm.level1)]
        if req.tdm.level2 is not None:
            observations.append((req.tdm.t2_h, req.tdm.level2))

        particles = _m2_map_particles(
            req.tdm.dose_mg,
            observations,
            priors["cl"],
            priors["v"],
        )
        bb.add_evidence(Evidence("m2:cl", "M2_PKPD", particles, "TDM MAP particle posterior"))
        moments = particles.moments()
        log.append(f"M2 · MAP posterior CL = {moments.mu:.1f} L/h ± {moments.sigma:.1f}")

        if egfr_post is not None:
            fused = ProbabilisticBlackboard.fuse_gls(
                [
                    (egfr_post.mu, egfr_post.sigma),
                    (moments.mu * (1000.0 / 60.0), 20.0),
                ],
                rho=0.6,
            )
            bb.add_evidence(
                Evidence("fusion:gls_gfr", "BLACKBOARD", fused, "GLS covariance-aware GFR fusion")
            )
            fused_gfr = {
                "mu": round(fused.mu, 1),
                "sigma": round(fused.sigma, 1),
            }
            log.append(
                f"Fusion · GLS GFR = {fused.mu:.0f} ± {fused.sigma:.0f} mL/min"
            )
            egfr_post = fused

    k_post = bb.posterior("m3:k") or NormalPosterior(k_val, 0.15)
    liab = sum(
        QT_LIABILITY.get(d.lower(), 0)
        for d in drugs
        if not (d.upper().startswith("DB") and d[2:].isdigit())
    )
    if liab > 0:
        potassium_penalty = (
            22.0
            if k_post.mu < 3.5
            else 8.0
            if k_post.mu < 3.8
            else 5.0
            if k_post.mu > 5.2
            else 0.0
        )
        effective_qtc = req.labs.baseline_qtc + liab + potassium_penalty
        p_tox = 1.0 / (1.0 + math.exp(-(effective_qtc - 500.0) / 12.0))
        log.append(
            f"M4·M1 · QTc {req.labs.baseline_qtc:.0f}+{liab}+{potassium_penalty:.0f} "
            f"= {effective_qtc:.0f} ms → P(tox) = {p_tox * 100:.1f}%"
        )
        if p_tox > 0.05:
            raw_alerts.append({
                "harm_proposition": "QT prolongation / Torsades",
                "mechanism": f"eff QTc {effective_qtc:.0f} ms · K+ {k_post.mu:.1f}",
                "p_harm": p_tox,
                "severity": "severe" if p_tox > 0.2 else "moderate",
                "net_benefit": p_tox * 25.0,
                "attention_cost": 1.0,
                "provenance_refs": ["m3:k", "m1:qt"],
                "recommended_action": "Review QT-prolonging regimen and electrolytes.",
            })

    try:
        recommendations = ADVISOR.process_alerts(raw_alerts, gate)
    except PolicyViolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    snapshot = bb.snapshot()
    session_id = _put_session(
        {
            "pseudonym": bb.pseudonym,
            "recommendations": recommendations,
        }
    )
    return {
        "session_id": session_id,
        "reasoning_log": log,
        "fused_gfr": fused_gfr,
        "blackboard": snapshot,
        "recommendations": recommendations,
        "policy": POLICY_BANNER,
    }


@app.post("/api/v1/analyze")
def analyze(req: PatientRegimen):
    _sweep_sessions()
    return _analyze(req)


@app.post("/api/v1/modules/m2/pkpd")
def module_m2(payload: TDM):
    """Standalone Bayesian PK/PD engine; uses the same M2 model as the integrated analysis."""
    if payload.level1 is None:
        raise HTTPException(400, "level1 is required for standalone M2 analysis")
    if payload.level1 <= 0:
        raise HTTPException(400, "level1 must be greater than zero")
    if payload.level2 is not None and payload.level2 <= 0:
        raise HTTPException(400, "level2 must be greater than zero when provided")

    observations = [(payload.t1_h, payload.level1)]
    if payload.level2 is not None:
        observations.append((payload.t2_h, payload.level2))

    drug_name = payload.drug.strip()
    lookup = _norm_preserve_drugbank(drug_name).lower()
    pk_key = next((key for key in PK_PRIORS if key in lookup), None)
    resolved_name = _norm_preserve_drugbank(drug_name)

    # Prefer a live PostgreSQL generic name when a DrugBank ID is supplied.
    if drug_name.upper().startswith("DB") and drug_name[2:].isdigit() and DB_CONFIGURED:
        try:
            resolved, _ = _resolve_drug_rows([drug_name])
            if resolved:
                resolved_name = resolved[0]["generic_name"]
                pk_key = next((key for key in PK_PRIORS if key in resolved_name.lower()), pk_key)
        except Exception as exc:
            print("M2_DRUG_RESOLVE_ERROR:", repr(exc))

    priors = PK_PRIORS.get(pk_key, {"cl": 5.0, "v": 50.0})
    estimate = _m2_joint_map(payload.dose_mg, observations, priors["cl"], priors["v"])
    return {
        "module": "M2_PKPD",
        "live": True,
        "drug_input": drug_name,
        "drug_resolved": resolved_name,
        "prior": {"cl_l_h": priors["cl"], "v_l": priors["v"]},
        "observations": [
            {"time_h": t, "concentration": c} for t, c in observations
        ],
        "posterior": estimate,
        "provenance": "M2 Bayesian MAP grid over clearance and volume with configured population priors",
        "policy": POLICY_BANNER,
    }


@app.post("/api/v1/modules/adr/analyze", response_model=dict, summary="Module Adr", description="Standalone ADR/side-effect association engine backed by SQLite.")
def module_adr(req: ADRRequest):
    """Standalone ADR/side-effect association engine. SQLite backend."""
    try:
        # 1. Resolve synonyms manually inline to avoid NameError
        clean_names = []
        for n in req.drugs:
            val = str(n or "").strip()
            low = val.lower()
            resolved = SYNONYMS.get(low, val.title())
            clean_names.append(resolved)
            
        if not clean_names:
            return {"module": "ADR", "associations": [], "live": True, "policy": POLICY_BANNER}

        # 2. Query DB for actual DrugBank IDs
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                lows = [n.lower() for n in clean_names]
                ids = [n.upper() if n.upper().startswith("DB") and n[2:].isdigit() else n for n in clean_names]
                
                p0 = ','.join(['?'] * len(lows))
                p1 = ','.join(['?'] * len(ids))
                
                cur.execute(
                    f"""
                    SELECT drug_id, generic_name
                    FROM drugs
                    WHERE lower(generic_name) IN ({p0})
                       OR upper(drug_id) IN ({p1})
                    """,
                    lows + ids,
                )
                rows = cur.fetchall()
                
                if not rows:
                     return {
                        "module": "ADR", 
                        "drugs_analyzed": req.drugs,
                        "resolved_drugs": [],
                        "associations": [], 
                        "associations_found": 0, 
                        "live": True,
                        "policy": POLICY_BANNER
                    }
                
                drug_ids = [r["drug_id"] for r in rows]
                resolved_names = list(set([r["generic_name"] for r in rows]))
                
                # 3. Query ADRs using the resolved IDs
                p_adr = ','.join(['?'] * len(drug_ids))
                adr_query = f"""
                    SELECT 
                        d.generic_name, 
                        se.name AS side_effect
                    FROM drug_side_effects dse
                    JOIN drugs d ON d.drug_id = dse.drug_id
                    JOIN side_effects se ON se.side_effect_id = dse.side_effect_id
                    WHERE dse.drug_id IN ({p_adr})
                    LIMIT ?
                """
                
                limit = req.limit_per_drug * len(drug_ids)
                cur.execute(adr_query, drug_ids + [limit])
                adr_rows = cur.fetchall()
                
        finally:
            conn.close()
            
        associations = [
            {"drug": row[0], "side_effect": row[1]} 
            for row in adr_rows
        ]
            
        return {
            "module": "ADR",
            "drugs_analyzed": req.drugs,
            "resolved_drugs": resolved_names,
            "associations": associations,
            "associations_found": len(associations),
            "live": True,
            "policy": POLICY_BANNER
        }

    except Exception as exc:
        import traceback
        err = traceback.format_exc()
        print("ADR_ANALYZE_ERROR:", err)
        # Keep exposing the error just in case!
        return {"status": "error", "message": str(exc), "trace": err}


@app.get("/api/v1/kb/stats")
def kb_stats():
    """Live knowledge-base counts for the public dashboard."""
    if not DB_CONFIGURED:
        raise HTTPException(503, "Knowledge base unavailable")
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            counts = {}
            for key, table in (("drugs", "drugs"), ("ddi_interactions", "ddi_interactions"), ("side_effects", "side_effects"), ("drug_side_effects", "drug_side_effects")):
                cur.execute(f"SELECT COUNT(*) AS n FROM {table}")
                counts[key] = int(cur.fetchone()["n"])
            cur.execute("SELECT COUNT(DISTINCT side_effect_id) AS n FROM drug_side_effects")
            counts["linked_side_effects"] = int(cur.fetchone()["n"])
            cur.execute("SELECT COUNT(DISTINCT drug_id) AS n FROM drug_side_effects")
            counts["drugs_with_side_effects"] = int(cur.fetchone()["n"])
        return {"module": "KB_STATS", "live": True, **counts, "policy": POLICY_BANNER}
    finally:
        conn.close()


@app.post("/api/v1/modules/m3/kinetic-gfr")
def module_m3(payload: dict):
    series = [float(x) for x in payload.get("scr_series", [])]
    interval = float(payload.get("interval_h", 24))
    age = float(payload.get("age", 65))
    weight = float(payload.get("weight_kg", 75))
    female = str(payload.get("sex", "male")).lower() == "female"
    kegfr = _kinetic_gfr(series, interval, age, weight, female)
    return {
        "kegfr_ml_min": kegfr,
        "change_point_prob": _bocpd_lite(series),
        "policy": POLICY_BANNER,
    }


@app.post("/api/v1/modules/m4/ef-fusion")
def module_m4(payload: dict):
    measurements = [
        (float(payload[key]), sd)
        for key, sd in (
            ("ef_echo", 5.0),
            ("ef_pocus", 8.0),
            ("ef_cmr", 3.0),
        )
        if payload.get(key) is not None
    ]
    fused = _fuse_ef(measurements)
    if not fused:
        raise HTTPException(400, "At least one EF measurement is required")
    return {"fused_ef": fused, "policy": POLICY_BANNER}


@app.get("/api/v1/advisor/recommendations")
def recommendations(session_id: str):
    _sweep_sessions()
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(404, "Session expired or erased (privacy TTL).")
    return {
        "pseudonym": session["pseudonym"],
        **session["recommendations"],
    }


@app.post("/api/v1/advisor/feedback")
def feedback(req: FeedbackRequest):
    p = min(max(req.p_pred, 0.01), 0.99)
    residual = (req.outcome - p) / math.sqrt(p * (1.0 - p))
    alarm = ADVISOR.drift.update(residual)
    return {
        "cusum": ADVISOR.drift.status(),
        "recalibration_triggered": alarm,
    }


@app.post("/api/v1/privacy/erase")
def erase(req: EraseRequest):
    erased = SESSIONS.pop(req.session_id, None) is not None
    return {"erased": erased, "policy": PRIVACY_STATEMENT}


@app.get("/api/v1/events/stream")
async def event_stream():
    def generate():
        try:
            r = get_redis()
        except Exception as exc:
            yield "data: " + json.dumps({"error": str(exc)}) + "\n\n"
            return

        last_id = "$"
        while True:
            try:
                msgs = r.xread(
                    {"rezpharma:events": last_id},
                    block=5000,
                    count=5,
                )
                if not msgs:
                    yield ": keepalive\n\n"
                    continue

                for _stream, entries in msgs:
                    for mid, fields in entries:
                        last_id = mid
                        payload = fields.get("payload") or json.dumps(fields)
                        yield "data: " + payload + "\n\n"
            except Exception as exc:
                yield "data: " + json.dumps({"error": "redis disconnected"}) + "\n\n"
                print("SSE_ERROR:", repr(exc))
                time.sleep(2)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/v1/sim/tick")
def sim_tick(key: str = "", x_sim_key: Optional[str] = Header(default=None)):
    supplied = x_sim_key or key
    if not SIM_KEY or supplied != SIM_KEY:
        raise HTTPException(403, "invalid sim key")

    try:
        r = _redis_conn()
        import random

        points = ["pt-001", "pt-002", "pt-003"]
        regimens = [
            ["Warfarin", "Amiodarone"],
            ["Vancomycin", "Furosemide"],
            ["Tacrolimus", "Clarithromycin"],
        ]
        now = time.time()
        n = 12

        for i in range(n):
            event = {
                "patient_id": random.choice(points),
                "timestamp": now - (n - i) * 3.0,
                "event_type": "vitals_update",
                "vitals": {
                    "heart_rate": random.randint(60, 110),
                    "potassium": round(random.uniform(3.2, 5.5), 1),
                    "qtc": random.randint(400, 480),
                    "creatinine": round(random.uniform(0.8, 2.5), 1),
                },
                "active_drugs": random.choice(regimens),
            }
            r.xadd(
                "rezpharma:events",
                {"payload": json.dumps(event)},
                maxlen=1000,
                approximate=True,
            )

        return {"ok": True, "pushed": n}
    except Exception as exc:
        print("SIM_TICK_ERROR:", repr(exc))
        raise HTTPException(503, "Redis unavailable")


@app.post("/api/v1/workspace/cases")
def save_case(req: CaseRequest, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cases(researcher_id,title,payload,result)
                    VALUES(?,?,?,?)
                    """,
                    (
                        int(user["id"]),
                        req.title,
                        json.dumps(req.payload),
                        json.dumps(req.result),
                    ),
                )
                case_id = cur.lastrowid
            conn.commit()
        finally:
            conn.close()
        return {"case_id": case_id}
    except Exception as exc:
        print("SAVE_CASE_ERROR:", repr(exc))
        raise HTTPException(503, "Case database unavailable")


@app.get("/api/v1/workspace/cases")
def list_cases(authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id,title,created_at
                    FROM cases
                    WHERE researcher_id=?
                    ORDER BY id DESC
                    """,
                    (int(user["id"]),),
                )
                rows = cur.fetchall()
        finally:
            conn.close()

        return [
            {
                "id": row["id"],
                "title": row["title"],
                "created_at": row["created_at"].isoformat() if row["created_at"] else None,
            }
            for row in rows
        ]
    except Exception as exc:
        print("LIST_CASES_ERROR:", repr(exc))
        raise HTTPException(503, "Case database unavailable")


@app.get("/api/v1/workspace/cases/{case_id}")
def get_case(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id,title,payload,result,created_at
                    FROM cases
                    WHERE id=? AND researcher_id=?
                    """,
                    (case_id, int(user["id"])),
                )
                row = cur.fetchone()
        finally:
            conn.close()

        if not row:
            raise HTTPException(404, "Case not found")

        return {
            "id": row["id"],
            "title": row["title"],
            "payload": row["payload"],
            "result": row["result"],
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print("GET_CASE_ERROR:", repr(exc))
        raise HTTPException(503, "Case database unavailable")


def _export_case(case_id: int, user_id: int) -> Tuple[str, dict]:
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id,title,payload,result
                FROM cases
                WHERE id=? AND researcher_id=?
                """,
                (case_id, user_id),
            )
            row = cur.fetchone()
    finally:
        conn.close()

    if not row:
        raise HTTPException(404, "Case not found")

    return row["title"], {
        "payload": row["payload"],
        "result": row["result"],
    }


@app.get("/api/v1/workspace/cases/{case_id}/export/json")
def export_json(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    title, data = _export_case(case_id, int(user["id"]))
    body = json.dumps(
        {"case_id": case_id, "title": title, **data},
        indent=2,
        default=str,
    )
    return Response(
        content=body,
        media_type="application/json",
        headers={
            "Content-Disposition": f'attachment; filename="case_{case_id}.json"'
        },
    )


@app.get("/api/v1/workspace/cases/{case_id}/export/csv")
def export_csv(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    title, data = _export_case(case_id, int(user["id"]))
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["case_id", "title", "payload_json", "result_json"])
    writer.writerow([
        case_id,
        title,
        json.dumps(data["payload"], default=str),
        json.dumps(data["result"], default=str),
    ])
    return Response(
        content=output.getvalue(),
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="case_{case_id}.csv"'
        },
    )


@app.get("/api/v1/workspace/cases/{case_id}/export/pdf")
def export_pdf(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    title, data = _export_case(case_id, int(user["id"]))

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except Exception:
        raise HTTPException(503, "PDF dependency unavailable")

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    y = height - 50
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawString(50, y, "RezpharmaCDSS Case Report")
    y -= 28
    pdf.setFont("Helvetica", 11)
    pdf.drawString(50, y, f"Case #{case_id}: {title}")
    y -= 25

    for line in json.dumps(data, indent=2, default=str).splitlines():
        if y < 50:
            pdf.showPage()
            y = height - 50
        pdf.setFont("Courier", 8)
        pdf.drawString(50, y, line[:110])
        y -= 10

    pdf.save()
    buffer.seek(0)
    return Response(
        content=buffer.getvalue(),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="case_{case_id}.pdf"'
        },
    )


@app.post("/api/v1/admin/ingest")
def ingest(batch: IngestBatch):
    ingest_secret = os.getenv("INGEST_SECRET", "").strip()
    if not ingest_secret or batch.secret != ingest_secret:
        raise HTTPException(403, "invalid ingest secret")

    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            if batch.wipe:
                cur.execute("TRUNCATE TABLE ddi_interactions")
                cur.execute("TRUNCATE TABLE drugs")

            if batch.create_tables:
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS drugs (
                        drug_id TEXT PRIMARY KEY,
                        generic_name TEXT NOT NULL,
                        qt_liability_mv REAL DEFAULT 0
                    )
                    """
                )
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ddi_interactions (
                        perpetrator_drug_id TEXT NOT NULL,
                        victim_drug_id TEXT NOT NULL,
                        mechanism TEXT,
                        severity TEXT,
                        log_lr REAL DEFAULT 0
                    )
                    """
                )

            if batch.drugs:
                execute_values(
                    cur,
                    """
                    INSERT INTO drugs(drug_id,generic_name,qt_liability_mv)
                    VALUES ?
                    ON CONFLICT (drug_id) DO NOTHING
                    """,
                    batch.drugs,
                )

            if batch.ddis:
                execute_values(
                    cur,
                    """
                    INSERT INTO ddi_interactions(
                        perpetrator_drug_id,victim_drug_id,mechanism,severity,log_lr
                    )
                    VALUES ?
                    """,
                    batch.ddis,
                )

            if batch.create_indexes:
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS ix_ddi_p ON ddi_interactions(perpetrator_drug_id)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS ix_ddi_v ON ddi_interactions(victim_drug_id)"
                )

            cur.execute("SELECT COUNT(*) AS count FROM ddi_interactions")
            ddi_count = cur.fetchone()["count"]

        conn.commit()
        return {"ok": True, "ddi_count": ddi_count}
    finally:
        conn.close()
