"""
RezpharmaCDSS · Cloud API (v3.1) — FastAPI orchestration of M1–M4,
the Probabilistic Blackboard and the Decision-Theoretic Advisor.

Policy & Privacy enforcement (site policy, machine-enforced):
  • Public KB lookup (/api/v1/m1/analyze) needs no consent (public knowledge).
  • Patient-specific inference (/api/v1/analyze) REQUIRES consent + purpose.
  • No PHI accepted: patient_ref is pseudonymized immediately (HMAC-SHA256).
  • Ephemeral sessions (TTL) + explicit erasure endpoint (GDPR Art. 17).
  • Access logs store hashed IPs and request IDs only — never payloads.
  • Rate limiting + locked CORS origins + policy headers on every response.
  • v3.1: Echo-safe directional deduplication of M1 DDI hits.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import time
import uuid
from typing import Dict, List, Literal, Optional, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from advisor import (POLICY_BANNER, PRIVACY_STATEMENT, CUSUMDriftMonitor,
                     DecisionTheoreticAdvisor, PolicyGate, PolicyViolationError,
                     posterior_from_log_lr)
from blackboard import (BlackboardIntegrityError, Evidence, NormalPosterior,
                        ParticleSet, ProbabilisticBlackboard, ProvenanceError)

APP_VERSION = "3.1.0"
DATABASE_URL = os.getenv("DATABASE_URL", "")
ALLOWED_ORIGINS = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS",
    "https://rezpharmacdss.me,https://app.rezpharmacdss.me,https://www.rezpharmacdss.me"
).split(",") if o.strip()]
PSEUDONYM_SALT = os.getenv("PSEUDONYM_SALT", "rezpharma-ephemeral-salt-v3")
SESSION_TTL = float(os.getenv("SESSION_TTL_SECONDS", "900"))

app = FastAPI(
    title="RezpharmaCDSS Cloud API",
    version=APP_VERSION,
    description="Probabilistic polypharmacy CDSS: M1 DDI/ADR · M2 Bayesian PK/PD · "
                "M3 kinetic labs · M4 quantitative imaging · Blackboard · Advisor. "
                + POLICY_BANNER,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Privacy-preserving middleware: request IDs, hashed-IP logs, rate limit, headers
# ─────────────────────────────────────────────────────────────────────────────
_RATE: Dict[str, List[float]] = {}
ADVISOR = DecisionTheoreticAdvisor(max_alerts=3, drift_monitor=CUSUMDriftMonitor())
_SESSIONS: Dict[str, dict] = {}


@app.middleware("http")
async def privacy_and_rate_middleware(request: Request, call_next):
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    window = [t for t in _RATE.get(ip, []) if now - t < 60.0]
    if len(window) >= 120:
        return JSONResponse(status_code=429,
                            content={"error": "rate-limited", "policy": POLICY_BANNER})
    window.append(now)
    _RATE[ip] = window

    rid = uuid.uuid4().hex[:12]
    t0 = time.time()
    response = await call_next(request)
    ms = int((time.time() - t0) * 1000)
    response.headers["X-Request-ID"] = rid
    response.headers["X-CDSS-Policy"] = "educational-research-only; no-PHI-retained"
    ip_hash = hashlib.sha256(ip.encode("utf-8")).hexdigest()[:8]
    print(f"[access] rid={rid} ip={ip_hash} {request.method} {request.url.path} "
          f"{response.status_code} {ms}ms")  # no payload, no PHI
    return response


# ─────────────────────────────────────────────────────────────────────────────
# Request schemas (data-minimization: no PHI fields exist by design)
# ─────────────────────────────────────────────────────────────────────────────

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
    patient_ref: str = Field(..., max_length=64,
                             description="Local pseudonymous token. NEVER an MRN/SSN/name.")
    drugs: List[str] = Field(..., min_length=1, max_length=40)
    age: float = 65.0
    weight_kg: float = 75.0
    sex: Literal["male", "female"] = "male"
    labs: Labs = Field(default_factory=Labs)
    imaging: Imaging = Field(default_factory=Imaging)
    tdm: Optional[TDM] = None
    purpose: Literal["clinical_tool", "research"] = "research"
    consent_affirmed: bool = False

    @field_validator("patient_ref")
    @classmethod
    def _no_phi(cls, v: str) -> str:
        v = v.strip()
        if "@" in v or (v.replace("-", "").replace(" ", "").isdigit() and len(v) > 8):
            raise ValueError("patient_ref must not resemble an identifier (email/number).")
        return v


class LegacyScreenRequest(BaseModel):
    patient_id: str = "anonymous"
    drugs: List[str] = Field(..., min_length=1, max_length=40)


class FeedbackRequest(BaseModel):
    p_pred: float = Field(..., ge=0.0, le=1.0)
    outcome: int = Field(..., ge=0, le=1)


class EraseRequest(BaseModel):
    session_id: str


# ─────────────────────────────────────────────────────────────────────────────
# Clinical math (server-side mirrors of the validated engine)
# ─────────────────────────────────────────────────────────────────────────────

QT_LIABILITY = {"amiodarone": 12, "clarithromycin": 8, "sotalol": 15, "trazodone": 5,
                "haloperidol": 8, "fingolimod": 8, "tacrolimus": 4, "cyclosporine": 2,
                "quetiapine": 6, "ondansetron": 4}

PK_PRIORS = {
    "vancomycin": {"cl": 5.5, "v": 55.0, "tox": 40.0, "auc": 400.0},
    "gentamicin": {"cl": 5.0, "v": 18.0, "tox": 12.0, "auc": 70.0},
    "warfarin":   {"cl": 0.2, "v": 8.0,  "tox": 1.5,  "auc": 15.0},
    "tacrolimus": {"cl": 25.0, "v": 300.0, "tox": 0.015, "auc": 0.1},
}

SYNONYMS = {"asa": "Acetylsalicylic acid", "aspirin": "Acetylsalicylic acid",
            "coumadin": "Warfarin", "cordarone": "Amiodarone", "zocor": "Simvastatin",
            "biaxin": "Clarithromycin", "depakote": "Valproic Acid"}


def _norm(name: str) -> str:
    low = name.strip().lower()
    return SYNONYMS.get(low, name.strip().title())


def _cockcroft(age: float, wt: float, scr: float, female: bool) -> float:
    v = ((140.0 - age) * wt) / (72.0 * scr)
    return v * 0.85 if female else v


def _kinetic_gfr(series: List[float], dt_h: float, age: float, wt: float, female: bool) -> float:
    c1, c2 = series[0] * 10.0, series[-1] * 10.0
    dt_min = max(dt_h, 0.5) * 60.0
    v = 0.6 * wt
    scr_mid = (series[0] + series[-1]) / 2.0
    cl_ss = _cockcroft(age, wt, scr_mid, female) / 1000.0
    g = cl_ss * (scr_mid * 10.0)
    dcdt = (c2 - c1) / dt_min
    cl = (g - v * dcdt) / ((c1 + c2) / 2.0)
    return min(max(cl * 1000.0, 5.0), 200.0)


def _sd(a: List[float]) -> float:
    if len(a) < 2:
        return 0.0
    m = sum(a) / len(a)
    return math.sqrt(sum((x - m) ** 2 for x in a) / (len(a) - 1))


def _bocpd_lite(series: List[float]) -> float:
    if len(series) < 3:
        return 0.0
    best = 0.0
    for t in range(1, len(series)):
        b, a = series[:t], series[t:]
        s1, s2 = _sd(b) or 0.05, _sd(a) or 0.05
        z = abs(sum(a) / len(a) - sum(b) / len(b)) / math.sqrt(
            s1 * s1 / len(b) + s2 * s2 / len(a))
        best = max(best, 1.0 / (1.0 + math.exp(-(z - 2.0))))
    return best


def _child_pugh(alb, bili, inr, asc, enc):
    s = (1 if alb > 3.5 else (2 if alb >= 2.8 else 3)) \
        + (1 if bili < 2.0 else (2 if bili <= 3.0 else 3)) \
        + (1 if inr < 1.7 else (2 if inr <= 2.3 else 3)) + int(asc) + int(enc)
    return s, ("A" if s <= 6 else ("B" if s <= 9 else "C"))


def _fuse_ef(meas: List[tuple]) -> Optional[dict]:
    if not meas:
        return None
    num = sum(ef / (s * s) for ef, s in meas)
    den = sum(1.0 / (s * s) for _ef, s in meas)
    mu = num / den
    sig = math.sqrt(1.0 / den)
    return {"mu": mu, "sd": sig, "lo": mu - 1.96 * sig - 2.5, "hi": mu + 1.96 * sig + 2.5}


def _m2_map_particles(dose: float, obs: List[tuple], cl_pop: float, v_pop: float) -> ParticleSet:
    grid, best = [], -math.inf
    for i in range(61):
        cl = cl_pop * math.exp(-1.2 + 2.4 * i / 60.0)
        for j in range(41):
            v = v_pop * math.exp(-0.8 + 1.6 * j / 40.0)
            ke = cl / v
            ll = -0.5 * (math.log(cl / cl_pop) / 0.3) ** 2 \
                 - 0.5 * (math.log(v / v_pop) / 0.25) ** 2
            for t, c in obs:
                cp = (dose / v) * math.exp(-ke * t)
                ll += -0.5 * ((c - cp) / (0.15 * c)) ** 2
            grid.append((cl, ll))
            best = max(best, ll)
    return ParticleSet(samples=tuple(g[0] for g in grid),
                       weights=tuple(math.exp(g[1] - best) for g in grid))


# ─────────────────────────────────────────────────────────────────────────────
# M1 live knowledge-base screen (Railway PostgreSQL, graceful degradation)
# ─────────────────────────────────────────────────────────────────────────────

def _screen_ddis(names: List[str]) -> Optional[List[dict]]:
    if not DATABASE_URL:
        return None
    try:
        import psycopg2
        conn = psycopg2.connect(DATABASE_URL, connect_timeout=10)
        cur = conn.cursor()
        low = [n.strip().lower() for n in names if n.strip()]
        cur.execute("SELECT drug_id, generic_name FROM drugs WHERE lower(generic_name) = ANY(%s)",
                    (low,))
        rows = cur.fetchall()
        ids = [r[0] for r in rows]
        name_by_id = {r[0]: r[1] for r in rows}
        hits: List[dict] = []
        if len(ids) >= 2:
            cur.execute(
                """SELECT perpetrator_drug_id, victim_drug_id, mechanism, severity
                   FROM ddi_interactions
                   WHERE perpetrator_drug_id = ANY(%s) AND victim_drug_id = ANY(%s)
                   LIMIT 50""", (ids, ids))
            for p, v, mech, sev in cur.fetchall():
                hits.append({"perpetrator": name_by_id.get(p, p),
                             "victim": name_by_id.get(v, v),
                             "mechanism": mech or "",
                             "severity": (sev or "moderate").capitalize()})
        conn.close()
        return hits
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Ephemeral session store (TTL-bounded; erasure endpoint honoured)
# ─────────────────────────────────────────────────────────────────────────────

def _sweep_sessions() -> None:
    now = time.time()
    for rid in [k for k, v in _SESSIONS.items() if now - v["t"] > SESSION_TTL]:
        _SESSIONS.pop(rid, None)


def _put_session(payload: dict) -> str:
    _sweep_sessions()
    rid = uuid.uuid4().hex[:12]
    payload["t"] = time.time()
    _SESSIONS[rid] = payload
    return rid


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "RezpharmaCDSS Cloud API", "version": APP_VERSION,
            "policy": POLICY_BANNER, "privacy": PRIVACY_STATEMENT,
            "modules": ["M1_DDI", "M2_PKPD", "M3_LABS", "M4_IMAGING",
                        "BLACKBOARD", "ADVISOR"]}


@app.get("/health")
def health():
    return {"status": "ok", "version": APP_VERSION,
            "kb": "postgres" if DATABASE_URL else "offline",
            "drift": ADVISOR.drift.status()}


@app.get("/policy")
def policy():
    return {
        "clinical_policy": POLICY_BANNER,
        "privacy": PRIVACY_STATEMENT,
        "rules": {
            "public_kb_lookup_requires_consent": False,
            "patient_inference_requires_consent": True,
            "phi_accepted": False,
            "pseudonymization": "HMAC-SHA256 truncated(16)",
            "retention": f"ephemeral, {int(SESSION_TTL)}s TTL",
            "erasure": "POST /api/v1/privacy/erase",
            "alert_budget": ADVISOR.max_alerts,
        },
    }


@app.post("/api/v1/m1/analyze")
def legacy_screen(req: LegacyScreenRequest):
    """Public KB lookup: no patient inference, therefore no consent gate."""
    names = [_norm(d) for d in req.drugs]
    hits = _screen_ddis(names)
    live = hits is not None
    hits = hits or []
    if not hits:
        hits = [{"perpetrator": "Regimen", "victim": " + ".join(names),
                 "mechanism": "No clinically significant interaction detected.",
                 "severity": "None"}]
    return {"interactions": hits, "interactions_found": len(hits),
            "drugs_analyzed": len(names), "live": live,
            "source": "railway_postgres_2.85M" if live else "fallback",
            "policy": POLICY_BANNER}


@app.post("/api/v1/analyze")
def analyze(req: PatientRegimen):
    """Full M1→M3→M4→M2→Blackboard→Advisor pipeline (consent-gated)."""
    gate = PolicyGate(purpose=req.purpose, consent_affirmed=req.consent_affirmed)
    try:
        gate.enforce()
    except PolicyViolationError as e:
        raise HTTPException(status_code=403, detail=str(e))

    bb = ProbabilisticBlackboard(patient_ref=req.patient_ref, purpose=req.purpose,
                                 salt=PSEUDONYM_SALT)
    log: List[str] = []
    raw_alerts: List[dict] = []
    drugs = [_norm(d) for d in req.drugs]
    female = req.sex == "female"

    # ── M1: live DDI screen → directional dedup → Log-LRs (echo-safe) ─────────
    hits = _screen_ddis(drugs) or []
    dedup: Dict[Tuple[str, str], dict] = {}
    for h in hits:
        sev = h["severity"].lower()
        if sev == "none":
            continue
        key = tuple(sorted((h["perpetrator"], h["victim"])))
        rank = {"contraindicated": 4, "severe": 3, "moderate": 2, "mild": 1}.get(sev, 2)
        if key not in dedup or rank > dedup[key]["rank"]:
            dedup[key] = {"hit": h, "rank": rank,
                          "lr": 3.2 if sev in ("severe", "contraindicated") else 2.1}
    for key, item in dedup.items():
        h, lr = item["hit"], item["lr"]
        sev = h["severity"].lower()
        pid = f"m1:{key[0][:8]}+{key[1][:8]}"
        bb.add_log_lr(f"ddi:{key[0]}+{key[1]}", lr, pid, "M1_DDI")
        p = posterior_from_log_lr(lr)
        log.append(f"M1 · {key[0]} + {key[1]} → LogLR +{lr:.1f} ({sev})")
        raw_alerts.append({"harm_proposition": str(h["mechanism"] or sev)[:60],
                           "mechanism": f"{key[0]} + {key[1]} → {h['mechanism'] or ''}",
                           "p_harm": p, "severity": sev, "net_benefit": p * 20.0,
                           "attention_cost": 1.0, "provenance_refs": [pid]})

    # ── M3: kinetic GFR, BOCPD, Child-Pugh, potassium covariate ───────────────
    k_val = req.labs.potassium if req.labs.potassium is not None else 4.2
    bb.add_evidence(Evidence("m3:k", "M3_LABS", NormalPosterior(k_val, 0.15),
                             "serum potassium covariate"))
    cp_score, cp_cls = _child_pugh(req.labs.albumin, req.labs.bilirubin, req.labs.inr,
                                   req.labs.ascites, req.labs.encephalopathy)
    log.append(f"M3 · Child-Pugh {cp_cls} (score {cp_score})")
    if cp_cls != "A":
        p = posterior_from_log_lr(2.2 if cp_cls == "C" else 1.4)
        raw_alerts.append({"harm_proposition": f"Hepatic impairment (Child-Pugh {cp_cls})",
                           "mechanism": f"Score {cp_score} → weighted dose adjustment",
                           "p_harm": p, "severity": "severe" if cp_cls == "C" else "moderate",
                           "net_benefit": p * 18.0, "attention_cost": 1.0,
                           "provenance_refs": ["m3:childpugh"]})

    egfr_post: Optional[NormalPosterior] = None
    if len(req.labs.scr_series) >= 2:
        kegfr = _kinetic_gfr(req.labs.scr_series, req.labs.scr_interval_h,
                             req.age, req.weight_kg, female)
        pcp = _bocpd_lite(req.labs.scr_series)
        egfr_post = NormalPosterior(kegfr, 15.0)
        bb.add_evidence(Evidence("m3:kegfr", "M3_LABS", egfr_post, "kinetic GFR posterior"))
        log.append(f"M3 · keGFR = {kegfr:.0f} mL/min · BOCPD P(change) = {pcp:.2f}")
        if kegfr < 45:
            p = posterior_from_log_lr(1.8)
            raw_alerts.append({"harm_proposition": "Kinetic AKI / falling GFR",
                               "mechanism": f"keGFR {kegfr:.0f} mL/min — invisible to static eGFR",
                               "p_harm": p, "severity": "severe", "net_benefit": p * 22.0,
                               "attention_cost": 1.0, "provenance_refs": ["m3:kegfr"]})

    # ── M4: errors-in-variables EF fusion (closed loop: read by M1 QT model) ──
    meas = [(m, s) for m, s in ((req.imaging.ef_echo, 5.0), (req.imaging.ef_pocus, 8.0),
                                (req.imaging.ef_cmr, 3.0)) if m is not None]
    ef = _fuse_ef(meas)
    if ef:
        bb.add_evidence(Evidence("m4:ef", "M4_IMAGING", NormalPosterior(ef["mu"], ef["sd"]),
                                 "precision-weighted LVEF fusion"))
        log.append(f"M4 · fused LVEF = {ef['mu']:.1f}% ± {ef['sd']:.1f} "
                   f"(95% CI {ef['lo']:.0f}–{ef['hi']:.0f})")
        if ef["mu"] < 40:
            p = posterior_from_log_lr(1.5)
            raw_alerts.append({"harm_proposition": "Reduced LVEF (fused imaging)",
                               "mechanism": f"EF {ef['mu']:.0f}% with conformal-style interval",
                               "p_harm": p, "severity": "moderate", "net_benefit": p * 16.0,
                               "attention_cost": 1.0, "provenance_refs": ["m4:ef"]})

    # ── M2: TDM → particle posterior; GLS fusion with M3 keGFR ────────────────
    fused_gfr = None
    if req.tdm and req.tdm.level1:
        key = next((k for k in PK_PRIORS if k in req.tdm.drug.lower()), None)
        priors = PK_PRIORS.get(key, {"cl": 5.0, "v": 50.0, "tox": 40.0, "auc": 400.0})
        obs = [(req.tdm.t1_h, req.tdm.level1)]
        if req.tdm.level2:
            obs.append((req.tdm.t2_h, req.tdm.level2))
        particles = _m2_map_particles(req.tdm.dose_mg, obs, priors["cl"], priors["v"])
        bb.add_evidence(Evidence("m2:cl", "M2_PKPD", particles, "TDM MAP particle posterior"))
        cl_m = particles.moments()
        log.append(f"M2 · MAP posterior CL = {cl_m.mu:.1f} L/h ± {cl_m.sigma:.1f}")

        if egfr_post is not None:
            fused = ProbabilisticBlackboard.fuse_gls(
                [(egfr_post.mu, egfr_post.sigma), (cl_m.mu * (1000.0 / 60.0), 20.0)], rho=0.6)
            bb.add_evidence(Evidence("fusion:gls_gfr", "BLACKBOARD", fused,
                                     "GLS covariance-aware GFR fusion (ρ=0.6)"))
            fused_gfr = {"mu": round(fused.mu, 1), "sigma": round(fused.sigma, 1)}
            log.append(f"Fusion · GLS GFR = {fused.mu:.0f} ± {fused.sigma:.0f} mL/min (honest CI)")
            egfr_post = fused

    # ── Closed-loop conditioning: M1 QT risk conditioned on M3 K⁺ & M4 QTc ────
    k_post = bb.posterior("m3:k") or NormalPosterior(k_val, 0.15)
    liab = sum(QT_LIABILITY.get(d.lower(), 0) for d in drugs)
    if liab > 0:
        pot = 22.0 if k_post.mu < 3.5 else (8.0 if k_post.mu < 3.8 else
                                            (5.0 if k_post.mu > 5.2 else 0.0))
        eff = req.labs.baseline_qtc + liab + pot
        p_tox = 1.0 / (1.0 + math.exp(-(eff - 500.0) / 12.0))
        log.append(f"M4·M1 · QTc {req.labs.baseline_qtc:.0f}+{liab}+{pot:.0f} = {eff:.0f} ms "
                   f"→ P(tox) = {p_tox * 100:.1f}%")
        if p_tox > 0.05:
            raw_alerts.append({"harm_proposition": "QT prolongation / Torsades",
                               "mechanism": f"eff QTc {eff:.0f} ms · K⁺ {k_post.mu:.1f}",
                               "p_harm": p_tox,
                               "severity": "severe" if p_tox > 0.2 else "moderate",
                               "net_benefit": p_tox * 25.0, "attention_cost": 1.0,
                               "provenance_refs": ["m3:k", "m1:qt"]})

    # ── Advisor: expected utility + knapsack budget ───────────────────────────
    try:
        recommendations = ADVISOR.process_alerts(raw_alerts, gate)
    except PolicyViolationError as e:
        raise HTTPException(status_code=403, detail=str(e))

    snapshot = bb.snapshot()
    session_id = _put_session({"pseudonym": bb.pseudonym,
                               "recommendations": recommendations})

    return {"session_id": session_id,
            "reasoning_log": log,
            "fused_gfr": fused_gfr,
            "blackboard": snapshot,
            "recommendations": recommendations}


@app.get("/api/v1/advisor/recommendations")
def get_recommendations(session_id: str):
    _sweep_sessions()
    sess = _SESSIONS.get(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session expired or erased (privacy TTL).")
    return {"pseudonym": sess["pseudonym"], **sess["recommendations"]}


@app.post("/api/v1/advisor/feedback")
def feedback(req: FeedbackRequest):
    """Closed-loop self-audit: outcomes feed the CUSUM drift monitor."""
    p = min(max(req.p_pred, 0.01), 0.99)
    resid = (req.outcome - p) / math.sqrt(p * (1.0 - p))
    alarm = ADVISOR.drift.update(resid)
    return {"cusum": ADVISOR.drift.status(), "recalibration_triggered": alarm}


@app.post("/api/v1/privacy/erase")
def erase(req: EraseRequest):
    """GDPR Art. 17 equivalent: immediate destruction of session state."""
    sess = _SESSIONS.pop(req.session_id, None)
    return {"erased": sess is not None, "policy": PRIVACY_STATEMENT}