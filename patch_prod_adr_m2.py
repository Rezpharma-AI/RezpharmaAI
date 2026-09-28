import sys

PATH = "api_server.py"
with open(PATH, "r", encoding="utf-8") as f:
    raw = f.read()

had_crlf = "\r\n" in raw
content = raw.replace("\r\n", "\n")

anchor = '@app.get("/api/v1/kb/stats")'
if anchor not in content:
    anchor = '@app.post("/api/v1/modules/m3/kinetic-gfr")'
if anchor not in content:
    print("ERROR: insertion anchor not found")
    sys.exit(1)

chunks = []

if "class ADRRequest" not in content:
    chunks.append('''class ADRRequest(BaseModel):
    drugs: List[str] = Field(..., min_length=1, max_length=40)
    limit_per_drug: int = Field(default=250, ge=1, le=500)


''')
    print("+ ADRRequest model")

if "/api/v1/modules/adr/analyze" not in content:
    chunks.append('''_ADR_SYNONYMS = {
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


''')
    print("+ module_adr endpoint (Postgres)")

if "/api/v1/modules/m2/pkpd" not in content:
    chunks.append('''def _m2_sa_moments(xs, ws):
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


''')
    print("+ module_m2 endpoint (standalone, DB-free)")

if not chunks:
    print("Nothing to do - endpoints already present.")
    sys.exit(0)

block = "".join(chunks)
content = content.replace(anchor, block + anchor, 1)

if had_crlf:
    content = content.replace("\n", "\r\n")
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(content)

print("Patch applied. Run: python -m py_compile api_server.py")