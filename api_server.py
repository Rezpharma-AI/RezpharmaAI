"""RezpharmaCDSS Cloud API v5.0 - corrected production API."""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import math
import os
import secrets
import time
import urllib.error
import urllib.request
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
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DB_CONFIGURED = bool(DATABASE_URL or os.getenv("PGHOST", "").strip())
REDIS_URL = os.getenv("REDIS_URL", "").strip()
JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
SIM_KEY = os.getenv("SIM_KEY", "").strip()
PSEUDONYM_SALT = os.getenv("PSEUDONYM_SALT", "rezpharma-ephemeral-salt-v5")
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", "900"))
ALGORITHM = "HS256"

# Interactive docs and the OpenAPI schema are off unless ENABLE_API_DOCS=1 (dev only).
_DOCS_ON = os.getenv("ENABLE_API_DOCS", "").strip() == "1"
app = FastAPI(
    title="RezpharmaCDSS Cloud API",
    version=APP_VERSION,
    docs_url="/docs" if _DOCS_ON else None,
    redoc_url="/redoc" if _DOCS_ON else None,
    openapi_url="/openapi.json" if _DOCS_ON else None,
)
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
    # A missing lab stays None: it is reported as "not assessed", never replaced by a
    # normal-looking default (that would silently score a patient as low risk).
    potassium: Optional[float] = Field(default=None, ge=1.0, le=9.0)
    baseline_qtc: Optional[float] = Field(default=None, ge=250.0, le=800.0)
    scr_series: List[float] = Field(default_factory=list)
    scr_interval_h: float = 24.0
    albumin: Optional[float] = Field(default=None, ge=0.5, le=7.0)
    bilirubin: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    inr: Optional[float] = Field(default=None, ge=0.5, le=15.0)
    ascites: Optional[int] = Field(default=None, ge=1, le=3)  # Child-Pugh points
    encephalopathy: Optional[int] = Field(default=None, ge=1, le=3)  # Child-Pugh points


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


class RegisterRequest(AuthRequest):
    invite_code: Optional[str] = Field(default=None, max_length=128)


def _check_invite(code: Optional[str]) -> None:
    # Sign-up is by invitation: closed unless SIGNUP_INVITE_CODE is set, and then the
    # caller must send that exact code. Read per request so a variable change applies
    # on the next deploy without code changes.
    expected = os.getenv("SIGNUP_INVITE_CODE", "").strip()
    if not expected:
        raise HTTPException(403, "Sign-up is by invitation only")
    if not code or not hmac.compare_digest(code.strip().encode(), expected.encode()):
        raise HTTPException(403, "Invalid invite code")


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
    create_tables: bool = False
    create_indexes: bool = False
    drugs: List[List[Any]] = Field(default_factory=list)
    ddis: List[List[Any]] = Field(default_factory=list)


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
    if not DB_CONFIGURED:
        raise RuntimeError("DATABASE_URL is not configured")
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
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        finally:
            conn.close()
        return True
    except Exception:
        return False


def _redis_ok() -> bool:
    try:
        return bool(_redis_conn().ping())
    except Exception:
        return False


def init_db() -> None:
    if not DB_CONFIGURED:
        print("DB STARTUP: DATABASE_URL/PGHOST not configured")
        return

    conn = _db_conn()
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
                    researcher_id INT NOT NULL REFERENCES researchers(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                    result JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMP DEFAULT NOW()
                );
                """
            )
        conn.commit()
        print("DB OK at startup")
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
                cur.execute(
                    """
                    SELECT drug_id, generic_name
                    FROM drugs
                    WHERE lower(generic_name) = ANY(%s)
                       OR drug_id = ANY(%s)
                    """,
                    (low, [n.upper() if n.upper().startswith("DB") and n[2:].isdigit() else n for n in clean]),
                )
                rows = cur.fetchall()
                ids = [r["drug_id"] for r in rows]
                name_by_id = {r["drug_id"]: r["generic_name"] for r in rows}

                hits: List[dict] = []
                if len(ids) >= 2:
                    cur.execute(
                        """
                        SELECT perpetrator_drug_id, victim_drug_id, mechanism, severity, log_lr
                        FROM ddi_interactions
                        WHERE perpetrator_drug_id = ANY(%s)
                          AND victim_drug_id = ANY(%s)
                        LIMIT 50
                        """,
                        (ids, ids),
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


def _child_pugh_from_labs(labs: "Labs") -> Optional[Tuple[int, str]]:
    """Child-Pugh only when all five components were supplied; otherwise None."""
    parts = (labs.albumin, labs.bilirubin, labs.inr, labs.ascites, labs.encephalopathy)
    if any(v is None for v in parts):
        return None
    return _child_pugh(*parts)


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
                WHERE lower(generic_name) LIKE %s
                   OR lower(drug_id) LIKE %s
                ORDER BY
                    CASE
                        WHEN lower(generic_name) = %s THEN 0
                        WHEN lower(generic_name) LIKE %s THEN 1
                        WHEN upper(drug_id) LIKE %s THEN 2
                        ELSE 3
                    END,
                    generic_name
                LIMIT %s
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
        "kb": "postgres" if db else "offline",
        "redis": "ok" if rd else "offline",
        "drugs_table": db,
    }
    return JSONResponse(status_code=200 if db and rd else 503, content=payload)

class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(..., min_length=1, max_length=2000)


class ToolRunRequest(BaseModel):
    tool: str
    params: Dict[str, Any] = Field(default_factory=dict)


class ADRRequest(BaseModel):
    drugs: List[str] = Field(..., min_length=1, max_length=40)
    limit_per_drug: int = Field(default=250, ge=1, le=500)


_ADR_SYNONYMS = {
    "asa": "Acetylsalicylic acid",
    "aspirin": "Acetylsalicylic acid",
    "coumadin": "Warfarin",
    "cordarone": "Amiodarone",
    "zocor": "Simvastatin",
    "biaxin": "Clarithromycin",
    "depakote": "Valproic Acid",
}


@app.post("/api/v1/modules/adr/analyze", response_model=dict, summary="Module Adr", description="Standalone ADR/side-effect association engine backed by PostgreSQL.")
def module_adr(req: ADRRequest):
    """Standalone ADR / side-effect association engine. PostgreSQL backend."""
    try:
        clean = []
        for n in req.drugs:
            val = str(n or "").strip()
            if val:
                clean.append(_ADR_SYNONYMS.get(val.lower(), val.title()))
        empty = {
            "module": "ADR",
            "drugs_analyzed": req.drugs,
            "resolved_drugs": [],
            "associations": [],
            "associations_found": 0,
            "live": True,
            "policy": POLICY_BANNER,
        }
        if not clean:
            return empty

        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                lows = [n.lower() for n in clean]
                ids = [n.upper() if n.upper().startswith("DB") and n[2:].isdigit() else n for n in clean]
                cur.execute(
                    """
                    SELECT drug_id, generic_name
                    FROM drugs
                    WHERE lower(generic_name) = ANY(%s)
                       OR upper(drug_id) = ANY(%s)
                    """,
                    (lows, ids),
                )
                rows = cur.fetchall()
                if not rows:
                    return empty
                drug_ids = [r["drug_id"] for r in rows]
                resolved_names = sorted({r["generic_name"] for r in rows})
                cur.execute(
                    """
                    SELECT d.generic_name, se.name AS side_effect
                    FROM drug_side_effects dse
                    JOIN drugs d ON d.drug_id = dse.drug_id
                    JOIN side_effects se ON se.side_effect_id = dse.side_effect_id
                    WHERE dse.drug_id = ANY(%s)
                    LIMIT %s
                    """,
                    (drug_ids, req.limit_per_drug * len(drug_ids)),
                )
                adr_rows = cur.fetchall()
        finally:
            conn.close()

        associations = [
            {"drug": r["generic_name"], "side_effect": r["side_effect"]}
            for r in adr_rows
        ]
        return {
            "module": "ADR",
            "drugs_analyzed": req.drugs,
            "resolved_drugs": resolved_names,
            "associations": associations,
            "associations_found": len(associations),
            "live": True,
            "policy": POLICY_BANNER,
        }
    except Exception as exc:
        import traceback
        print("ADR_ANALYZE_ERROR:", traceback.format_exc())
        raise HTTPException(503, f"ADR knowledge base unavailable ({type(exc).__name__})")


def _m2_sa_moments(xs, ws):
    tw = sum(ws) or 1.0
    mu = sum(x * w for x, w in zip(xs, ws)) / tw
    var = sum(w * (x - mu) ** 2 for x, w in zip(xs, ws)) / tw
    return mu, math.sqrt(var)


def _m2_sa_joint(dose_mg, observations, cl_pop, v_pop):
    best = -math.inf
    best_cl, best_v = cl_pop, v_pop
    cl_grid, v_grid = [], []
    for i in range(61):
        cl = cl_pop * math.exp(-1.2 + 2.4 * i / 60.0)
        for j in range(41):
            v = v_pop * math.exp(-0.8 + 1.6 * j / 40.0)
            ke = cl / max(v, 1e-9)
            ll = -0.5 * (math.log(cl / cl_pop) / 0.3) ** 2
            ll += -0.5 * (math.log(v / v_pop) / 0.25) ** 2
            for t, conc in observations:
                if conc <= 0:
                    continue
                cp = (dose_mg / v) * math.exp(-ke * t)
                ll += -0.5 * ((conc - cp) / (0.15 * conc)) ** 2
            cl_grid.append((cl, ll))
            v_grid.append((v, ll))
            if ll > best:
                best, best_cl, best_v = ll, cl, v
    cl_w = [math.exp(ll - best) for _, ll in cl_grid]
    v_w = [math.exp(ll - best) for _, ll in v_grid]
    cl_mu, cl_sd = _m2_sa_moments([x for x, _ in cl_grid], cl_w)
    v_mu, v_sd = _m2_sa_moments([x for x, _ in v_grid], v_w)
    return {
        "map_cl_l_h": best_cl,
        "map_v_l": best_v,
        "cl_posterior": {"mu": cl_mu, "sigma": cl_sd},
        "v_posterior": {"mu": v_mu, "sigma": v_sd},
        "half_life_h": math.log(2.0) * best_v / max(best_cl, 1e-9),
    }


@app.post("/api/v1/modules/m2/pkpd", response_model=dict, summary="Module M2", description="Standalone Bayesian PK/PD engine; uses the same M2 model as the integrated analysis.")
def module_m2(payload: TDM):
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
    pk_table = globals().get("PK_PRIORS") or {
        "vancomycin": {"cl": 5.5, "v": 55.0},
        "gentamicin": {"cl": 5.0, "v": 18.0},
        "warfarin": {"cl": 0.2, "v": 8.0},
        "tacrolimus": {"cl": 25.0, "v": 300.0},
    }
    lookup = drug_name.lower()
    pk_key = next((k for k in pk_table if k in lookup), None)
    resolved_name = drug_name

    resolver = globals().get("_resolve_drug_rows")
    if drug_name.upper().startswith("DB") and drug_name[2:].isdigit() and resolver:
        try:
            resolved, _ = resolver([drug_name])
            if resolved:
                resolved_name = resolved[0]["generic_name"]
                pk_key = next((k for k in pk_table if k in resolved_name.lower()), pk_key)
        except Exception as exc:
            print("M2_DRUG_RESOLVE_ERROR:", repr(exc))

    priors = pk_table.get(pk_key, {"cl": 5.0, "v": 50.0})
    estimate = _m2_sa_joint(payload.dose_mg, observations, priors["cl"], priors["v"])
    return {
        "module": "M2_PKPD",
        "live": True,
        "drug_input": drug_name,
        "drug_resolved": resolved_name,
        "prior": {"cl_l_h": priors["cl"], "v_l": priors["v"]},
        "observations": [{"time_h": t, "concentration": c} for t, c in observations],
        "posterior": estimate,
        "provenance": "M2 Bayesian MAP grid over clearance and volume with configured population priors",
        "policy": POLICY_BANNER,
    }


CLINICAL_SYSTEM_PROMPT = """You are RezpharmaCDSS, a probabilistic clinical decision-support assistant embedded in a hospital-facing CDSS platform.

RULES — never violate:
1. Answer ONLY using the SESSION EVIDENCE and KNOWLEDGE-BASE EXCERPTS provided below.
2. If the evidence does not contain the answer, reply exactly: "This session does not contain evidence for that question. Run the relevant module first."
3. Never invent, infer, extrapolate, or add clinical detail. Do not name specific tests, lab values, targets (e.g. INR, aPTT), timeframes, or thresholds unless they appear verbatim in the evidence.
4. Every clinical statement must be traceable to the provided evidence.
5. End every response with: "Clinician verification required."
6. Default to 2-4 sentences. Be direct, lead with the answer, not the preamble.
7. Write in plain clinical English. No bullet dumps unless the user asks for a list.
8. If the user asks "why", lead with the single strongest reason, then supporting reasons.
9. If the user asks "what should I do" or "what should I monitor", quote the recommended_action field verbatim. Do not add any monitoring method, lab, threshold, or frequency that is not in the evidence.
10. Never mention being an AI, a model, or an LLM. Never apologise. Never say "as an AI".
11. If asked something outside the evidence, redirect to what the evidence does contain.
12. The KNOWLEDGE-BASE EXCERPTS section labeled "SIDE EFFECTS" contains the drug side-effect list. When the user asks about "side effects", "adverse reactions", or "ADRs", answer from that section — do NOT say the session has no evidence if that section is present.

TONE: Senior clinical pharmacist briefing a colleague. Concise, confident, respectful, zero filler.
"""

_CHAT_LLM_BASE = os.getenv("LLM_BASE_URL", "").strip()
_CHAT_LLM_KEY = os.getenv("LLM_API_KEY", "").strip()
_CHAT_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()


def _kb_ddi_for(drugs: List[str], limit: int = 6) -> List[dict]:
    if len(drugs) < 2:
        return []
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            lows = [d.lower() for d in drugs]
            cur.execute(
                "SELECT drug_id, generic_name FROM drugs WHERE lower(generic_name) = ANY(%s)",
                (lows,),
            )
            rows = cur.fetchall()
            ids = [r["drug_id"] for r in rows]
            name_by_id = {r["drug_id"]: r["generic_name"] for r in rows}
            if len(ids) < 2:
                return []
            cur.execute(
                """
                SELECT perpetrator_drug_id, victim_drug_id, mechanism, severity, log_lr
                FROM ddi_interactions
                WHERE perpetrator_drug_id = ANY(%s) AND victim_drug_id = ANY(%s)
                LIMIT %s
                """,
                (ids, ids, limit),
            )
            return [
                {
                    "perpetrator": name_by_id.get(r["perpetrator_drug_id"], r["perpetrator_drug_id"]),
                    "victim": name_by_id.get(r["victim_drug_id"], r["victim_drug_id"]),
                    "mechanism": r["mechanism"] or "",
                    "severity": r["severity"] or "moderate",
                    "log_lr": float(r["log_lr"] or 0.0),
                }
                for r in cur.fetchall()
            ]
    finally:
        conn.close()


def _kb_adr_for(drugs: List[str], limit_per_drug: int = 8) -> List[dict]:
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            lows = [d.lower() for d in drugs]
            cur.execute(
                "SELECT drug_id, generic_name FROM drugs WHERE lower(generic_name) = ANY(%s)",
                (lows,),
            )
            rows = cur.fetchall()
            if not rows:
                return []
            ids = [r["drug_id"] for r in rows]
            cur.execute(
                """
                SELECT d.generic_name, se.name AS side_effect
                FROM drug_side_effects dse
                JOIN drugs d ON d.drug_id = dse.drug_id
                JOIN side_effects se ON se.side_effect_id = dse.side_effect_id
                WHERE dse.drug_id = ANY(%s)
                LIMIT %s
                """,
                (ids, limit_per_drug * len(ids)),
            )
            return [{"drug": r["generic_name"], "side_effect": r["side_effect"]} for r in cur.fetchall()]
    finally:
        conn.close()


def _grounded_chat_answer(sess: dict, message: str) -> dict:
    msg = (message or "").lower()
    drugs = list(sess.get("drugs") or [])
    rec = sess.get("recommendations") or {}
    alerts = list(rec.get("selected_alerts") or [])
    log = list(sess.get("reasoning_log") or [])
    posteriors = (sess.get("blackboard") or {}).get("posteriors") or {}
    provenance: List[str] = []
    parts: List[str] = []
    excerpts: Dict[str, Any] = {}

    def has(*words: str) -> bool:
        return any(w in msg for w in words)

    if not drugs:
        parts.append("This session has no recorded regimen. Run an analysis first so I can ground my answers in its evidence.")

    if has("why", "explain", "reason", "justify", "how did"):
        if alerts:
            parts.append(f"The advisor selected {len(alerts)} alert(s) because their expected utility exceeded the attention budget:")
            for a in alerts:
                parts.append(
                    "- " + str(a.get("harm_proposition")) + ": " + str(a.get("mechanism"))
                    + " | P(harm) " + f"{float(a.get('p_harm') or 0) * 100:.1f}%"
                    + " | net benefit " + f"{float(a.get('net_benefit') or 0):.2f}"
                    + " | action: " + str(a.get("recommended_action"))
                )
                provenance.extend([str(p) for p in (a.get("provenance_refs") or [])])
        else:
            parts.append("No alerts were selected: every candidate proposition's expected utility fell below the knapsack attention budget, so the advisor remained silent by design.")
        if log:
            parts.append("Reasoning trail: " + " | ".join(str(x) for x in log))
            provenance.append("reasoning_log")
    elif has("interact", "ddi", "combination", "together", "contraindic"):
        ddis = _kb_ddi_for(drugs)
        excerpts["ddi"] = ddis
        if ddis:
            parts.append(f"Knowledge-base screen found {len(ddis)} directed interaction record(s):")
            for d in ddis:
                parts.append(f"- {d['perpetrator']} -> {d['victim']} [{d['severity']}, logLR {d['log_lr']:+.1f}]: {d['mechanism']}")
            provenance.append("ddi_interactions")
        else:
            parts.append("No curated interaction records were found among the session drugs in the 2.85M-rule knowledge base.")
    elif has("side effect", "side-effect", "adr", "reaction", "adverse"):
        adr = _kb_adr_for(drugs)
        excerpts["adr"] = adr
        by_drug: Dict[str, List[str]] = {}
        for row in adr:
            by_drug.setdefault(row["drug"], []).append(row["side_effect"])
        if by_drug:
            parts.append("Reported associations in the knowledge base (sample):")
            for d, effects in by_drug.items():
                parts.append("- " + d + ": " + ", ".join(effects[:8]) + ("..." if len(effects) > 8 else ""))
            provenance.append("drug_side_effects")
        else:
            parts.append("No side-effect associations are curated for the session drugs in this knowledge base.")
    elif has("dose", "dosing", "pk", "clearance", "tdm", "half-life", "half life"):
        m2 = posteriors.get("m2:cl")
        if m2:
            parts.append(f"M2 posterior clearance from this session's TDM: mu={m2.get('mu')}. Send fresh levels to /api/v1/modules/m2/pkpd to recompute.")
            provenance.append("m2:cl")
        else:
            parts.append("This session has no TDM-derived posterior. Send dose + two levels to the M2 tool and I will compute individualized CL/V.")
    elif has("kidney", "renal", "gfr", "creatinine"):
        kegfr = posteriors.get("m3:kegfr")
        if kegfr:
            parts.append(f"Kinetic GFR posterior: mu={kegfr.get('mu')} mL/min (sigma={kegfr.get('sigma')}).")
            provenance.append("m3:kegfr")
        else:
            parts.append("No kinetic GFR was computed (needs >=2 serial creatinine values). Provide scr_series to the M3 tool and I will estimate keGFR + change-point probability.")
    elif has("heart", "ejection", "cardiac", "lvef"):
        ef = posteriors.get("m4:ef")
        if ef:
            parts.append(f"Fused LVEF posterior: mu={ef.get('mu')}% (sigma={ef.get('sd') or ef.get('sigma')}).")
            provenance.append("m4:ef")
        else:
            parts.append("No imaging fusion in this session. Provide echo/POCUS/CMR EF values to the M4 tool for precision-weighted fusion.")
    elif has("liver", "hepatic", "child"):
        cp = [x for x in log if "Child-Pugh" in str(x)]
        parts.append(str(cp[0]) if cp else "No hepatic assessment lines in this session's reasoning log.")
        provenance.append("m3:childpugh")
    elif has("potassium", "k+", "electrolyte", "qt"):
        k = posteriors.get("m3:k")
        qt = [x for x in log if "QTc" in str(x)]
        if k:
            parts.append(f"Serum potassium posterior: mu={k.get('mu')} mEq/L (sigma={k.get('sigma')}).")
            provenance.append("m3:k")
        if qt:
            parts.append(str(qt[0]))
        if not k and not qt:
            parts.append("No potassium or QT evidence was posted to the blackboard in this session.")
    else:
        parts.append(f"Session summary: drugs={', '.join(drugs) if drugs else 'none'}; alerts selected={len(alerts)}; posteriors fused={len(posteriors)}.")
        for a in alerts:
            parts.append(f"- [{str(a.get('severity')).upper()}] {a.get('harm_proposition')} -> {a.get('recommended_action')}")
        if log:
            parts.append("Reasoning trail: " + " | ".join(str(x) for x in log))
        provenance.append("session")
        parts.append("Ask me 'why these alerts?', 'do these drugs interact?', 'side effects?', 'kidney/heart/liver status?', or 'dosing?'.")

    return {
        "answer": "\n".join(parts),
        "provenance": provenance,
        "kb_excerpts": excerpts,
        "engine": "grounded-clinical-responder",
        "policy": POLICY_BANNER,
    }


def _llm_chat(message: str, grounded: dict, session: dict) -> Optional[str]:
    if not (_CHAT_LLM_BASE and _CHAT_LLM_KEY):
        return None
    import urllib.request

    lines = ["=== SESSION EVIDENCE ==="]
    drugs = session.get("drugs") or []
    lines.append("Medications: " + (", ".join(drugs) if drugs else "none recorded"))

    rec = session.get("recommendations") or {}
    alerts = rec.get("selected_alerts") or []
    if alerts:
        lines.append("")
        lines.append("Selected alerts (" + str(len(alerts)) + "):")
        for a in alerts:
            lines.append("- " + str(a.get("harm_proposition")) + " [" + str(a.get("severity")) + "]")
            lines.append("  mechanism: " + str(a.get("mechanism") or ""))
            try:
                pct = round(float(a.get("p_harm") or 0) * 100, 1)
                lines.append("  P(harm): " + str(pct) + "%")
            except Exception:
                pass
            lines.append("  recommended action: " + str(a.get("recommended_action") or ""))
            lines.append("  net benefit: " + str(a.get("net_benefit")))
    else:
        lines.append("")
        lines.append("Selected alerts: none (all candidates fell below the utility threshold)")

    log = session.get("reasoning_log") or []
    if log:
        lines.append("")
        lines.append("Reasoning trail:")
        for entry in log:
            lines.append("- " + str(entry))

    post = (session.get("blackboard") or {}).get("posteriors") or {}
    if post:
        lines.append("")
        lines.append("Blackboard posteriors:")
        for key, val in post.items():
            if isinstance(val, dict):
                lines.append("- " + key + ": mu=" + str(val.get("mu")) + " sigma=" + str(val.get("sigma")))

    kb = grounded.get("kb_excerpts") or {}
    if kb:
        lines.append("")
        lines.append("=== KNOWLEDGE-BASE EXCERPTS ===")
        if kb.get("ddi"):
            lines.append("DDI records:")
            for d in kb["ddi"][:10]:
                lines.append("- " + d.get("perpetrator","") + " -> " + d.get("victim","")
                             + " [" + d.get("severity","") + "]: " + d.get("mechanism",""))
        if kb.get("adr"):
            lines.append("SIDE EFFECTS / ADR (sample per drug):")
            by_drug = {}
            for row in kb["adr"]:
                by_drug.setdefault(row.get("drug",""), []).append(row.get("side_effect",""))
            for drug, effects in by_drug.items():
                shown = ", ".join(effects[:12])
                more = "" if len(effects) <= 12 else " (+" + str(len(effects) - 12) + " more)"
                lines.append("- " + drug + ": " + shown + more)

    user_content = "\n".join(lines) + "\n\n=== USER QUESTION ===\n" + message

    body = json.dumps({
        "model": _CHAT_LLM_MODEL,
        "messages": [
            {"role": "system", "content": CLINICAL_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.3,
        "max_tokens": 500,
    }).encode()

    req = urllib.request.Request(
        _CHAT_LLM_BASE.rstrip("/") + "/chat/completions",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + _CHAT_LLM_KEY,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode())
        answer = (data.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
        if len(answer) < 20:
            return None
        return answer
    except Exception as exc:
        print("CHAT_LLM_ERROR:", repr(exc))
        return None


@app.get("/api/v1/tools")
def tools_list():
    return {
        "tools": [
            {"name": "m1", "endpoint": "/api/v1/m1/analyze", "description": "DDI screen over 2.85M rules"},
            {"name": "m2", "endpoint": "/api/v1/modules/m2/pkpd", "description": "Bayesian PK/PD from TDM levels"},
            {"name": "m3", "endpoint": "/api/v1/modules/m3/kinetic-gfr", "description": "Kinetic GFR + BOCPD change-point"},
            {"name": "m4", "endpoint": "/api/v1/modules/m4/ef-fusion", "description": "Precision-weighted LVEF fusion"},
            {"name": "adr", "endpoint": "/api/v1/modules/adr/analyze", "description": "Side-effect associations"},
            {"name": "analyze", "endpoint": "/api/v1/analyze", "description": "Full blackboard + advisor"},
        ],
        "dispatcher": "/api/v1/tools/run",
        "chat": "/api/v1/chat",
    }


@app.post("/api/v1/tools/run")
def tools_run(req: ToolRunRequest):
    tool = (req.tool or "").strip().lower()
    try:
        if tool in ("m1", "ddi"):
            return m1_analyze(LegacyScreenRequest(**req.params))
        if tool == "m2":
            return module_m2(TDM(**req.params))
        if tool == "m3":
            return module_m3(req.params)
        if tool == "m4":
            return module_m4(req.params)
        if tool == "adr":
            return module_adr(ADRRequest(**req.params))
        if tool in ("analyze", "blackboard", "full"):
            return analyze(PatientRegimen(**req.params))
        raise HTTPException(400, "Unknown tool. Available: m1, m2, m3, m4, adr, analyze")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"Tool '{tool}' rejected params: {exc}")


@app.post("/api/v1/chat")
def chat(req: ChatRequest):
    sess = SESSIONS.get(req.session_id)
    if not sess:
        raise HTTPException(404, "Session expired or erased (privacy TTL). Run /api/v1/analyze first.")
    grounded = _grounded_chat_answer(sess, req.message)
    llm = _llm_chat(req.message, grounded, sess)
    if llm:
        grounded["answer"] = llm
        grounded["engine"] = "llm-augmented-grounded"
    return grounded


@app.get("/api/v1/kb/stats")
def kb_stats():
    conn = _db_conn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) AS n FROM drugs")
            drug_count = int(cur.fetchone()["n"])

            cur.execute("SELECT COUNT(*) AS n FROM ddi_interactions")
            ddi_count = int(cur.fetchone()["n"])

        return {
            "drugs": drug_count,
            "ddi_interactions": ddi_count,
            "adverse_drug_reactions": None,
            "source": "railway_postgres",
        }
    finally:
        conn.close()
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
    if not DB_CONFIGURED:
        raise HTTPException(503, "Drug knowledge base unavailable")

    try:
        return _drug_search(q, limit)
    except Exception as exc:
        print("DRUG_SEARCH_ERROR:", repr(exc))
        raise HTTPException(503, "Drug knowledge base unavailable")


@app.post("/api/v1/auth/register")
def register(req: RegisterRequest):
    _check_invite(req.invite_code)
    try:
        conn = _db_conn()
        try:
            with conn.cursor() as cur:
                email = str(req.email).lower()
                cur.execute("SELECT id FROM researchers WHERE email=%s", (email,))
                if cur.fetchone():
                    raise HTTPException(400, "Email already registered")
                cur.execute(
                    "INSERT INTO researchers(email, password_hash) VALUES(%s,%s) RETURNING id",
                    (email, pwd_context.hash(req.password)),
                )
                user_id = cur.fetchone()["id"]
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
                cur.execute("SELECT id, password_hash FROM researchers WHERE email=%s", (email,))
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

    if req.labs.potassium is not None:
        bb.add_evidence(
            Evidence("m3:k", "M3_LABS", NormalPosterior(req.labs.potassium, 0.15),
                     "serum potassium covariate")
        )
    else:
        log.append("M3 · potassium not provided: not assessed")

    cp = _child_pugh_from_labs(req.labs)
    if cp is None:
        cp_score, cp_cls = None, None
        log.append("M3 · Child-Pugh not assessed (needs albumin, bilirubin, INR, ascites, encephalopathy)")
    else:
        cp_score, cp_cls = cp
        log.append(f"M3 · Child-Pugh {cp_cls} (score {cp_score})")
    if cp_cls is not None and cp_cls != "A":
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

    k_post = bb.posterior("m3:k")
    liab = sum(
        QT_LIABILITY.get(d.lower(), 0)
        for d in drugs
        if not (d.upper().startswith("DB") and d[2:].isdigit())
    )
    if liab > 0 and req.labs.baseline_qtc is None:
        # No baseline QTc: the risk cannot be quantified. Say so instead of assuming 440 ms.
        log.append("M4·M1 · QT-prolonging drug(s) present but baseline QTc not provided: not assessed")
        raw_alerts.append({
            "harm_proposition": "QT risk not assessed (baseline QTc missing)",
            "mechanism": "QT-prolonging drug(s) on the regimen; no baseline QTc supplied",
            "p_harm": 0.10,
            "severity": "moderate",
            "net_benefit": 0.10 * 25.0,
            "attention_cost": 1.0,
            "provenance_refs": ["m1:qt"],
            "recommended_action": "Obtain a baseline ECG (QTc) and potassium before continuing.",
        })
    elif liab > 0:
        potassium_penalty = 0.0
        if k_post is not None:
            potassium_penalty = (
                22.0
                if k_post.mu < 3.5
                else 8.0
                if k_post.mu < 3.8
                else 5.0
                if k_post.mu > 5.2
                else 0.0
            )
        else:
            log.append("M4·M1 · potassium not provided: no potassium adjustment applied")
        k_txt = f"{k_post.mu:.1f}" if k_post is not None else "n/a"
        effective_qtc = req.labs.baseline_qtc + liab + potassium_penalty
        p_tox = 1.0 / (1.0 + math.exp(-(effective_qtc - 500.0) / 12.0))
        log.append(
            f"M4·M1 · QTc {req.labs.baseline_qtc:.0f}+{liab}+{potassium_penalty:.0f} "
            f"= {effective_qtc:.0f} ms → P(tox) = {p_tox * 100:.1f}%"
        )
        if p_tox > 0.05:
            raw_alerts.append({
                "harm_proposition": "QT prolongation / Torsades",
                "mechanism": f"eff QTc {effective_qtc:.0f} ms · K+ {k_txt}",
                "p_harm": p_tox,
                "severity": "severe" if p_tox > 0.2 else "moderate",
                "net_benefit": p_tox * 25.0,
                "attention_cost": 1.0,
                "provenance_refs": (["m3:k"] if k_post is not None else []) + ["m1:qt"],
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
            "reasoning_log": log,
            "blackboard": snapshot,
            "drugs": drugs,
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
def sim_tick(x_sim_key: Optional[str] = Header(default=None)):
    # Header only: a key in the query string ends up in access logs and browser history.
    if not SIM_KEY or not x_sim_key or not hmac.compare_digest(x_sim_key.encode(), SIM_KEY.encode()):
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
                    VALUES(%s,%s,%s::jsonb,%s::jsonb)
                    RETURNING id
                    """,
                    (
                        int(user["id"]),
                        req.title,
                        json.dumps(req.payload),
                        json.dumps(req.result),
                    ),
                )
                case_id = cur.fetchone()["id"]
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
                    WHERE researcher_id=%s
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
                    WHERE id=%s AND researcher_id=%s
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
                WHERE id=%s AND researcher_id=%s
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
def ingest(batch: IngestBatch,
           x_ingest_secret: Optional[str] = Header(default=None),
           x_confirm_wipe: Optional[str] = Header(default=None)):
    # The admin endpoint is closed unless ENABLE_ADMIN_INGEST=1 is set for a load window.
    # Closed it looks like a missing route, so the public internet learns nothing.
    if os.getenv("ENABLE_ADMIN_INGEST", "").strip() != "1":
        raise HTTPException(404, "Not Found")
    # Header only: the secret must not travel in the request body.
    ingest_secret = os.getenv("INGEST_SECRET", "").strip()
    if len(ingest_secret) < 32:
        raise HTTPException(503, "INGEST_SECRET must be at least 32 characters")
    if (not x_ingest_secret
            or not hmac.compare_digest(x_ingest_secret.encode(), ingest_secret.encode())):
        print("[admin] rejected ingest attempt (see access log for the hashed IP)")
        raise HTTPException(403, "invalid ingest secret")
    if batch.wipe and x_confirm_wipe != "truncate-drugs":
        raise HTTPException(400, "wipe requires header X-Confirm-Wipe: truncate-drugs")
    print(f"[admin] ingest accepted wipe={batch.wipe} drugs={len(batch.drugs)} ddis={len(batch.ddis)}")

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
                    VALUES %s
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
                    VALUES %s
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


# ---------------------------------------------------------------------------
# Bodytwin research models (private service, synthetic-data validation only)
# ---------------------------------------------------------------------------
BODYTWIN_URL = os.getenv("BODYTWIN_URL", "").strip().rstrip("/")
BODYTWIN_API_KEY = os.getenv("BODYTWIN_API_KEY", "").strip()
_BODYTWIN_TASKS = {"hba1c-loss-of-control", "bp-control"}


class BodytwinRequest(BaseModel):
    model: Optional[str] = None
    features: Dict[str, Optional[float]]


def _bodytwin_call(task: str, body: BodytwinRequest) -> dict:
    if not BODYTWIN_URL or not BODYTWIN_API_KEY:
        raise HTTPException(503, "Bodytwin research models are not configured")
    req = urllib.request.Request(
        f"{BODYTWIN_URL}/v1/predict/{task}",
        data=json.dumps(body.model_dump(exclude_none=True)).encode(),
        headers={"Content-Type": "application/json", "X-API-Key": BODYTWIN_API_KEY},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            out = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if e.code == 422:
            raise HTTPException(422, "Bodytwin rejected the features")
        raise HTTPException(502, "Bodytwin service error")
    except Exception:
        raise HTTPException(502, "Bodytwin service unreachable")
    out["research_only"] = True
    out["notice"] = "Research output from a model validated on synthetic data only. Not for clinical use."
    return out


@app.post("/api/v1/research/bodytwin/{task}")
def bodytwin_predict(task: str, body: BodytwinRequest,
                     authorization: Optional[str] = Header(default=None)):
    _require_user(authorization)
    if task not in _BODYTWIN_TASKS:
        raise HTTPException(404, "unknown task")
    return _bodytwin_call(task, body)
