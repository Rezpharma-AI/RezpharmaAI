from __future__ import annotations

import csv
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
import psycopg2
import redis
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse
from passlib.context import CryptContext
from pydantic import BaseModel, EmailStr, Field
from database import connect_db

APP_VERSION = "5.0.0"
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
DB_CONFIGURED = bool(DATABASE_URL or os.getenv("PGHOST", "").strip())
REDIS_URL = os.getenv("REDIS_URL", "").strip()
JWT_SECRET = os.getenv("JWT_SECRET", "").strip()
SIM_KEY = os.getenv("SIM_KEY", "").strip()
PSEUDONYM_SALT = os.getenv("PSEUDONYM_SALT", "rezpharma-ephemeral-salt-v5")
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", "900"))
ALGORITHM = "HS256"

POLICY_BANNER = "educational-research-only; no-PHI-retained"
PRIVACY_STATEMENT = "No PHI should be submitted; temporary analysis sessions expire automatically."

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
    low = name.strip().lower()
    return SYNONYMS.get(low, name.strip().title())


def _db_conn():
    if not DB_CONFIGURED:
        raise RuntimeError("DATABASE_URL is not configured")
    return connect_db()


def _redis_conn():
    if not REDIS_URL:
        raise RuntimeError("REDIS_URL is not configured")
    return redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=5)


def _db_ok() -> bool:
    try:
        conn = _db_conn()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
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
        print("DB STARTUP: DATABASE_URL not configured")
        return
    conn = _db_conn()
    cur = conn.cursor()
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
        CREATE TABLE IF NOT EXISTS drugs (
            drug_id TEXT PRIMARY KEY,
            generic_name TEXT NOT NULL,
            qt_liability_mv REAL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS ddi_interactions (
            perpetrator_drug_id TEXT NOT NULL,
            victim_drug_id TEXT NOT NULL,
            mechanism TEXT,
            severity TEXT,
            log_lr REAL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS ix_ddi_p ON ddi_interactions(perpetrator_drug_id);
        CREATE INDEX IF NOT EXISTS ix_ddi_v ON ddi_interactions(victim_drug_id);
        CREATE INDEX IF NOT EXISTS ix_cases_researcher ON cases(researcher_id);
        """
    )
    conn.commit()
    cur.close()
    conn.close()
    print("DB OK at startup")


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
    rid = uuid.uuid4().hex[:12]
    t0 = time.time()
    try:
        response = await call_next(request)
    except Exception as exc:
        print(f"[error] rid={rid} path={request.url.path} error={repr(exc)}")
        raise
    response.headers["X-Request-ID"] = rid
    response.headers["X-CDSS-Policy"] = POLICY_BANNER
    print(f"[access] rid={rid} {request.method} {request.url.path} {response.status_code} {int((time.time()-t0)*1000)}ms")
    return response


def _create_token(email: str, user_id: int) -> str:
    if not JWT_SECRET:
        raise HTTPException(503, "JWT_SECRET is not configured")
    payload = {
        "sub": email,
        "id": user_id,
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
    try:
        conn = _db_conn()
        cur = conn.cursor()
        clean = [n.strip() for n in names if n.strip()]
        low = [n.lower() for n in clean]

        cur.execute(
            """
            SELECT drug_id, generic_name
            FROM drugs
            WHERE lower(generic_name) = ANY(%s)
               OR drug_id = ANY(%s)
            """,
            (low, clean),
        )
        rows = cur.fetchall()
        ids = [r["drug_id"] for r in rows]
        name_by_id = {r["drug_id"]: r["generic_name"] for r in rows}
        hits: List[dict] = []
        if len(ids) >= 2:
            cur.execute(
                """
                SELECT perpetrator_drug_id, victim_drug_id, mechanism, severity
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
                mech = row["mechanism"]
                sev = row["severity"]
                hits.append(
                    {
                        "perpetrator": name_by_id.get(p, p),
                        "victim": name_by_id.get(v, v),
                        "mechanism": mech or "",
                        "severity": (sev or "moderate").capitalize(),
                    }
                )
        cur.close()
        conn.close()
        return hits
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
    c1, c2 = series[0], series[-1]
    dt_min = max(dt_h, 0.5) * 60.0
    v = 0.6 * wt
    scr_mid = (c1 + c2) / 2.0
    cl_ss = _cockcroft(age, wt, scr_mid, female)
    g = cl_ss * scr_mid
    dcdt = (c2 - c1) / dt_min
    cl = (g - v * dcdt) / max(scr_mid, 0.01)
    return min(max(cl, 5.0), 200.0)


def _sd(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = sum(values) / len(values)
    return math.sqrt(sum((x - m) ** 2 for x in values) / (len(values) - 1))


def _bocpd_lite(series: List[float]) -> float:
    if len(series) < 3:
        return 0.0
    best = 0.0
    for t in range(1, len(series)):
        b, a = series[:t], series[t:]
        s1, s2 = _sd(b) or 0.05, _sd(a) or 0.05
        denom = math.sqrt(s1 * s1 / len(b) + s2 * s2 / len(a))
        z = abs(sum(a) / len(a) - sum(b) / len(b)) / denom
        best = max(best, 1.0 / (1.0 + math.exp(-(z - 2.0))))
    return best


def _child_pugh(alb: float, bili: float, inr: float, asc: int, enc: int) -> Tuple[int, str]:
    s = (
        (1 if alb > 3.5 else (2 if alb >= 2.8 else 3))
        + (1 if bili < 2.0 else (2 if bili <= 3.0 else 3))
        + (1 if inr < 1.7 else (2 if inr <= 2.3 else 3))
        + int(asc)
        + int(enc)
    )
    return s, ("A" if s <= 6 else ("B" if s <= 9 else "C"))


def _fuse_ef(meas: List[Tuple[float, float]]) -> Optional[dict]:
    if not meas:
        return None
    num = sum(ef / (s * s) for ef, s in meas)
    den = sum(1.0 / (s * s) for _ef, s in meas)
    mu = num / den
    sd = math.sqrt(1.0 / den)
    return {"mu": mu, "sd": sd, "lo": mu - 1.96 * sd - 2.5, "hi": mu + 1.96 * sd + 2.5}


def _posterior_from_lr(lr: float) -> float:
    return 1.0 - (1.0 / (1.0 + math.exp(lr)))


def _build_recommendations(raw_alerts: List[dict]) -> dict:
    ranked = sorted(raw_alerts, key=lambda a: (a.get("net_benefit", 0), a.get("p_harm", 0)), reverse=True)
    selected = ranked[:3]
    suppressed = ranked[3:]
    for alert in selected:
        alert.setdefault("recommended_action", "Review and document the finding.")
        alert.setdefault("expected_utility_table", {"review": round(alert.get("net_benefit", 0), 3), "ignore": 0.0})
    total = round(sum(float(a.get("net_benefit", 0)) for a in selected), 3)
    return {
        "selected_alerts": selected,
        "suppressed_propositions": [a.get("harm_proposition", "") for a in suppressed],
        "suppressed_count": len(suppressed),
        "knapsack": {"budget_units": 3, "total_net_benefit": total},
    }


def _analyze(req: PatientRegimen) -> dict:
    if req.purpose not in {"research", "clinical_tool"}:
        raise HTTPException(400, "purpose must be research or clinical_tool")
    if req.purpose == "clinical_tool" and not req.consent_affirmed:
        raise HTTPException(403, "consent_affirmed is required for clinical_tool mode")

    drugs = [_norm(d) for d in req.drugs]
    log: List[str] = []
    raw_alerts: List[dict] = []
    blackboard = {"posteriors": {}}

    hits = _screen_ddis(drugs)
    if hits is not None:
        for h in hits:
            sev = h["severity"].lower()
            if sev == "none":
                continue
            lr = 3.2 if sev in {"severe", "contraindicated"} else 2.1
            p = _posterior_from_lr(lr)
            raw_alerts.append(
                {
                    "harm_proposition": f"DDI: {h['perpetrator']} + {h['victim']}",
                    "mechanism": h.get("mechanism", sev),
                    "p_harm": p,
                    "severity": sev,
                    "net_benefit": p * 20.0,
                    "attention_cost": 1.0,
                    "provenance_refs": ["m1:ddi"],
                    "recommended_action": "Review the interacting regimen.",
                }
            )
        log.append(f"M1 · live PostgreSQL screening · {len(hits)} interaction rows returned")
    else:
        log.append("M1 · PostgreSQL unavailable · fallback mode")

    k_val = req.labs.potassium if req.labs.potassium is not None else 4.2
    blackboard["posteriors"]["m3:k"] = {"mu": k_val, "sd": 0.15}
    cp_score, cp_cls = _child_pugh(
        req.labs.albumin, req.labs.bilirubin, req.labs.inr, req.labs.ascites, req.labs.encephalopathy
    )
    log.append(f"M3 · Child-Pugh {cp_cls} (score {cp_score})")
    if cp_cls != "A":
        p = _posterior_from_lr(2.2 if cp_cls == "C" else 1.4)
        raw_alerts.append(
            {
                "harm_proposition": f"Hepatic impairment (Child-Pugh {cp_cls})",
                "mechanism": f"Score {cp_score} → weighted dose adjustment",
                "p_harm": p,
                "severity": "severe" if cp_cls == "C" else "moderate",
                "net_benefit": p * 18.0,
                "attention_cost": 1.0,
                "provenance_refs": ["m3:childpugh"],
                "recommended_action": "Review hepatic function and dose requirements.",
            }
        )

    if len(req.labs.scr_series) >= 2:
        kegfr = _kinetic_gfr(req.labs.scr_series, req.labs.scr_interval_h, req.age, req.weight_kg, req.sex == "female")
        pcp = _bocpd_lite(req.labs.scr_series)
        blackboard["posteriors"]["m3:kegfr"] = {"mu": kegfr, "sd": 15.0}
        log.append(f"M3 · keGFR = {kegfr:.0f} mL/min · BOCPD P(change) = {pcp:.2f}")
        if kegfr < 45:
            p = _posterior_from_lr(1.8)
            raw_alerts.append(
                {
                    "harm_proposition": "Kinetic AKI / falling GFR",
                    "mechanism": f"keGFR {kegfr:.0f} mL/min",
                    "p_harm": p,
                    "severity": "severe",
                    "net_benefit": p * 22.0,
                    "attention_cost": 1.0,
                    "provenance_refs": ["m3:kegfr"],
                    "recommended_action": "Review renal trajectory and dose adjustment.",
                }
            )

    meas = [(m, s) for m, s in ((req.imaging.ef_echo, 5.0), (req.imaging.ef_pocus, 8.0), (req.imaging.ef_cmr, 3.0)) if m is not None]
    ef = _fuse_ef(meas)
    if ef:
        blackboard["posteriors"]["m4:ef"] = {"mu": ef["mu"], "sd": ef["sd"]}
        log.append(f"M4 · fused LVEF = {ef['mu']:.1f}% ± {ef['sd']:.1f}")
        if ef["mu"] < 40:
            p = _posterior_from_lr(1.5)
            raw_alerts.append(
                {
                    "harm_proposition": "Reduced LVEF (fused imaging)",
                    "mechanism": f"EF {ef['mu']:.0f}%",
                    "p_harm": p,
                    "severity": "moderate",
                    "net_benefit": p * 16.0,
                    "attention_cost": 1.0,
                    "provenance_refs": ["m4:ef"],
                    "recommended_action": "Review cardiac function context.",
                }
            )

    liab = sum(QT_LIABILITY.get(d.lower(), 0) for d in drugs)
    if liab > 0:
        pot = 22.0 if k_val < 3.5 else (8.0 if k_val < 3.8 else (5.0 if k_val > 5.2 else 0.0))
        eff = req.labs.baseline_qtc + liab + pot
        p_tox = 1.0 / (1.0 + math.exp(-(eff - 500.0) / 12.0))
        log.append(f"M4·M1 · QTc {req.labs.baseline_qtc:.0f}+{liab}+{pot:.0f} = {eff:.0f} ms → P(tox) = {p_tox*100:.1f}%")
        if p_tox > 0.05:
            raw_alerts.append(
                {
                    "harm_proposition": "QT prolongation / Torsades",
                    "mechanism": f"eff QTc {eff:.0f} ms · K+ {k_val:.1f}",
                    "p_harm": p_tox,
                    "severity": "severe" if p_tox > 0.2 else "moderate",
                    "net_benefit": p_tox * 25.0,
                    "attention_cost": 1.0,
                    "provenance_refs": ["m3:k", "m1:qt"],
                    "recommended_action": "Review QT-prolonging regimen and electrolytes.",
                }
            )

    recommendations = _build_recommendations(raw_alerts)
    return {
        "session_id": _put_session({"pseudonym": secrets.token_hex(8), "recommendations": recommendations}),
        "reasoning_log": log,
        "fused_gfr": blackboard["posteriors"].get("m3:kegfr"),
        "blackboard": blackboard,
        "recommendations": recommendations,
        "policy": POLICY_BANNER,
    }


def _put_session(payload: dict) -> str:
    sid = uuid.uuid4().hex[:12]
    payload["created"] = time.time()
    SESSIONS[sid] = payload
    return sid


def _sweep_sessions():
    cutoff = time.time() - SESSION_TTL
    for sid in [k for k, v in SESSIONS.items() if v.get("created", 0) < cutoff]:
        SESSIONS.pop(sid, None)


@app.get("/")
def root():
    return {"service": "RezpharmaCDSS Cloud API", "version": APP_VERSION, "policy": POLICY_BANNER}


@app.get("/health")
def health():
    db = _db_ok()
    rd = _redis_ok()
    payload = {
        "status": "ok" if db and rd else "degraded",
        "version": APP_VERSION,
        "kb": "postgres" if db else "offline",
        "redis": "ok" if rd else "offline",
    }
    return JSONResponse(status_code=200 if db and rd else 503, content=payload)


@app.get("/policy")
def policy():
    return {"clinical_policy": POLICY_BANNER, "privacy": PRIVACY_STATEMENT}


@app.post("/api/v1/auth/register")
def register(req: AuthRequest):
    try:
        conn = _db_conn()
        cur = conn.cursor()
        email = str(req.email).lower()
        cur.execute("SELECT id FROM researchers WHERE email=%s", (email,))
        if cur.fetchone():
            raise HTTPException(400, "Email already registered")
        cur.execute(
            "INSERT INTO researchers(email, password_hash) VALUES(%s,%s) RETURNING id",
            (email, pwd_context.hash(req.password)),
        )
        user_id = cur.fetchone()[0]
        conn.commit()
        cur.close()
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
        cur = conn.cursor()
        email = str(req.email).lower()
        cur.execute("SELECT id, password_hash FROM researchers WHERE email=%s", (email,))
        row = cur.fetchone()
        cur.close()
        conn.close()
        if not row or not pwd_context.verify(req.password, row[1]):
            raise HTTPException(401, "Invalid credentials")
        return {"access_token": _create_token(email, row[0])}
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
    names = []
    for d in req.drugs:
        value = str(d).strip()
        if value.upper().startswith("DB") and value[2:].isdigit():
            names.append(value.upper())
        else:
            names.append(_norm(value))
    hits = _screen_ddis(names)
    live = hits is not None
    hits = hits or []
    if not hits:
        hits = [{
            "perpetrator": "Regimen",
            "victim": " + ".join(names),
            "mechanism": "No clinically significant interaction detected or knowledge base unavailable.",
            "severity": "None",
        }]
    return {
        "interactions": hits,
        "interactions_found": len(hits),
        "drugs_analyzed": len(names),
        "live": live,
        "source": "railway_postgres" if live else "fallback",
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
    wt = float(payload.get("weight_kg", 75))
    female = str(payload.get("sex", "male")).lower() == "female"
    kegfr = _kinetic_gfr(series, interval, age, wt, female)
    return {"kegfr_ml_min": kegfr, "change_point_prob": _bocpd_lite(series), "policy": POLICY_BANNER}


@app.post("/api/v1/modules/m4/ef-fusion")
def module_m4(payload: dict):
    meas = [(float(payload[k]), s) for k, s in (("ef_echo", 5.0), ("ef_pocus", 8.0), ("ef_cmr", 3.0)) if payload.get(k) is not None]
    fused = _fuse_ef(meas)
    if not fused:
        raise HTTPException(400, "At least one EF measurement is required")
    return {"fused_ef": fused, "policy": POLICY_BANNER}


@app.get("/api/v1/advisor/recommendations")
def recommendations(session_id: str):
    _sweep_sessions()
    sess = SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(404, "Session expired or erased")
    return {"pseudonym": sess["pseudonym"], **sess["recommendations"]}


@app.post("/api/v1/advisor/feedback")
def feedback(req: FeedbackRequest):
    p = min(max(req.p_pred, 0.01), 0.99)
    resid = (req.outcome - p) / math.sqrt(p * (1.0 - p))
    return {"cusum_residual": resid, "recalibration_triggered": False}


@app.post("/api/v1/privacy/erase")
def erase(req: EraseRequest):
    erased = SESSIONS.pop(req.session_id, None) is not None
    return {"erased": erased, "policy": PRIVACY_STATEMENT}


@app.get("/api/v1/events/stream")
async def event_stream():
    def generate():
        try:
            r = _redis_conn()
        except Exception as exc:
            yield f"data: {json.dumps({'error': str(exc)})}\n\n"
            return
        last_id = "$"
        while True:
            try:
                messages = r.xread({"rezpharma:events": last_id}, block=5000, count=5)
                if not messages:
                    yield ": keepalive\n\n"
                    continue
                for _stream, entries in messages:
                    for message_id, fields in entries:
                        last_id = message_id
                        payload = fields.get("payload") or json.dumps(fields)
                        yield "data: " + payload + "\n\n"
            except Exception as exc:
                yield "data: " + json.dumps({"error": "redis disconnected"}) + "\n\n"
                print("SSE_ERROR:", repr(exc))
                time.sleep(2)

    return StreamingResponse(generate(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"})


@app.get("/api/v1/sim/tick")
def sim_tick(key: str = "", x_sim_key: Optional[str] = Header(default=None)):
    supplied = x_sim_key or key
    if not SIM_KEY or supplied != SIM_KEY:
        raise HTTPException(403, "invalid sim key")
    try:
        r = _redis_conn()
        pts = ["pt-001", "pt-002", "pt-003"]
        regs = [["Warfarin", "Amiodarone"], ["Vancomycin", "Furosemide"], ["Tacrolimus", "Clarithromycin"]]
        now = time.time()
        import random
        n = 12
        for i in range(n):
            ev = {
                "patient_id": random.choice(pts),
                "timestamp": now - (n - i) * 3.0,
                "event_type": "vitals_update",
                "vitals": {
                    "heart_rate": random.randint(60, 110),
                    "potassium": round(random.uniform(3.2, 5.5), 1),
                    "qtc": random.randint(400, 480),
                    "creatinine": round(random.uniform(0.8, 2.5), 1),
                },
                "active_drugs": random.choice(regs),
            }
            r.xadd("rezpharma:events", {"payload": json.dumps(ev)}, maxlen=1000, approximate=True)
        return {"ok": True, "pushed": n}
    except Exception as exc:
        print("SIM_TICK_ERROR:", repr(exc))
        raise HTTPException(503, "Redis unavailable")


@app.post("/api/v1/workspace/cases")
def save_case(req: CaseRequest, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    try:
        conn = _db_conn()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO cases(researcher_id,title,payload,result) VALUES(%s,%s,%s::jsonb,%s::jsonb) RETURNING id",
            (int(user["id"]), req.title, json.dumps(req.payload), json.dumps(req.result)),
        )
        case_id = cur.fetchone()[0]
        conn.commit()
        cur.close()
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
        cur = conn.cursor()
        cur.execute("SELECT id,title,created_at FROM cases WHERE researcher_id=%s ORDER BY id DESC", (int(user["id"]),))
        rows = cur.fetchall()
        cur.close(); conn.close()
        return [{"id": r[0], "title": r[1], "created_at": r[2].isoformat() if r[2] else None} for r in rows]
    except Exception as exc:
        print("LIST_CASES_ERROR:", repr(exc))
        raise HTTPException(503, "Case database unavailable")


@app.get("/api/v1/workspace/cases/{case_id}")
def get_case(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    try:
        conn = _db_conn()
        cur = conn.cursor()
        cur.execute("SELECT id,title,payload,result,created_at FROM cases WHERE id=%s AND researcher_id=%s", (case_id, int(user["id"])))
        row = cur.fetchone()
        cur.close(); conn.close()
        if not row:
            raise HTTPException(404, "Case not found")
        return {"id": row[0], "title": row[1], "payload": row[2], "result": row[3], "created_at": row[4].isoformat() if row[4] else None}
    except HTTPException:
        raise
    except Exception as exc:
        print("GET_CASE_ERROR:", repr(exc))
        raise HTTPException(503, "Case database unavailable")


def _export_case(case_id: int, user_id: int) -> Tuple[str, Any]:
    conn = _db_conn(); cur = conn.cursor()
    cur.execute("SELECT id,title,payload,result FROM cases WHERE id=%s AND researcher_id=%s", (case_id, user_id))
    row = cur.fetchone(); cur.close(); conn.close()
    if not row:
        raise HTTPException(404, "Case not found")
    return row[1], {"payload": row[2], "result": row[3]}


@app.get("/api/v1/workspace/cases/{case_id}/export/json")
def export_json(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    title, data = _export_case(case_id, int(user["id"]))
    body = json.dumps({"case_id": case_id, "title": title, **data}, indent=2, default=str)
    return Response(content=body, media_type="application/json", headers={"Content-Disposition": f'attachment; filename="case_{case_id}.json"'})


@app.get("/api/v1/workspace/cases/{case_id}/export/csv")
def export_csv(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    title, data = _export_case(case_id, int(user["id"]))
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["case_id", "title", "payload_json", "result_json"])
    w.writerow([case_id, title, json.dumps(data["payload"], default=str), json.dumps(data["result"], default=str)])
    return Response(content=out.getvalue(), media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="case_{case_id}.csv"'})


@app.get("/api/v1/workspace/cases/{case_id}/export/pdf")
def export_pdf(case_id: int, authorization: Optional[str] = Header(default=None)):
    user = _require_user(authorization)
    title, data = _export_case(case_id, int(user["id"]))
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
    except Exception:
        raise HTTPException(503, "PDF dependency unavailable")
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4; y = height - 50
    c.setFont("Helvetica-Bold", 16); c.drawString(50, y, "RezpharmaCDSS Case Report"); y -= 28
    c.setFont("Helvetica", 11); c.drawString(50, y, f"Case #{case_id}: {title}"); y -= 25
    for line in json.dumps(data, indent=2, default=str).splitlines():
        if y < 50:
            c.showPage(); y = height - 50
        c.setFont("Courier", 8); c.drawString(50, y, line[:110]); y -= 10
    c.save(); buf.seek(0)
    return Response(content=buf.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f'attachment; filename="case_{case_id}.pdf"'})


@app.post("/api/v1/admin/ingest")
def ingest(batch: IngestBatch):
    ingest_secret = os.getenv("INGEST_SECRET", "").strip()
    if not ingest_secret or batch.secret != ingest_secret:
        raise HTTPException(403, "invalid ingest secret")
    conn = _db_conn(); cur = conn.cursor()
    if batch.wipe:
        cur.execute("TRUNCATE TABLE ddi_interactions"); cur.execute("TRUNCATE TABLE drugs")
    if batch.create_tables:
        cur.execute("CREATE TABLE IF NOT EXISTS drugs (drug_id TEXT PRIMARY KEY, generic_name TEXT NOT NULL, qt_liability_mv REAL DEFAULT 0)")
        cur.execute("CREATE TABLE IF NOT EXISTS ddi_interactions (perpetrator_drug_id TEXT NOT NULL, victim_drug_id TEXT NOT NULL, mechanism TEXT, severity TEXT, log_lr REAL DEFAULT 0)")
    if batch.drugs:
        from psycopg2.extras import execute_values
        execute_values(cur, "INSERT INTO drugs(drug_id,generic_name,qt_liability_mv) VALUES %s ON CONFLICT (drug_id) DO NOTHING", batch.drugs)
    if batch.ddis:
        from psycopg2.extras import execute_values
        execute_values(cur, "INSERT INTO ddi_interactions(perpetrator_drug_id,victim_drug_id,mechanism,severity,log_lr) VALUES %s", batch.ddis)
    if batch.create_indexes:
        cur.execute("CREATE INDEX IF NOT EXISTS ix_ddi_p ON ddi_interactions(perpetrator_drug_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS ix_ddi_v ON ddi_interactions(victim_drug_id)")
    conn.commit()
    cur.execute("SELECT COUNT(*) FROM ddi_interactions")
    n = cur.fetchone()[0]
    cur.close(); conn.close()
    return {"ok": True, "ddi_count": n}
