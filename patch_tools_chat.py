import sys

PATH = "api_server.py"
with open(PATH, "r", encoding="utf-8") as f:
    raw = f.read()

had_crlf = "\r\n" in raw
content = raw.replace("\r\n", "\n")

# --- 1. Store reasoning evidence in the session so chat can ground answers ---
old_sess = '''    session_id = _put_session(
        {
            "pseudonym": bb.pseudonym,
            "recommendations": recommendations,
        }
    )'''
new_sess = '''    session_id = _put_session(
        {
            "pseudonym": bb.pseudonym,
            "recommendations": recommendations,
            "reasoning_log": log,
            "blackboard": snapshot,
            "drugs": drugs,
        }
    )'''
if old_sess in content:
    content = content.replace(old_sess, new_sess, 1)
    print("+ session now stores reasoning_log/blackboard/drugs")
else:
    print("ERROR: session anchor not found"); sys.exit(1)

# --- 2. Chat + Tool request models ---
models_anchor = "class ADRRequest(BaseModel):"
models_block = '''class ChatRequest(BaseModel):
    session_id: str
    message: str = Field(..., min_length=1, max_length=2000)


class ToolRunRequest(BaseModel):
    tool: str
    params: Dict[str, Any] = Field(default_factory=dict)


'''
if models_anchor in content and "class ChatRequest" not in content:
    content = content.replace(models_anchor, models_block + models_anchor, 1)
    print("+ ChatRequest / ToolRunRequest models")

# --- 3. Grounded responder + dispatcher endpoints ---
anchor = '@app.get("/api/v1/kb/stats")'
if anchor not in content:
    print("ERROR: endpoint anchor not found"); sys.exit(1)

block = '''_CHAT_LLM_BASE = os.getenv("LLM_BASE_URL", "").strip()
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
        "answer": "\\n".join(parts),
        "provenance": provenance,
        "kb_excerpts": excerpts,
        "engine": "grounded-clinical-responder",
        "policy": POLICY_BANNER,
    }


def _llm_chat(message: str, grounded: dict) -> Optional[str]:
    if not (_CHAT_LLM_BASE and _CHAT_LLM_KEY):
        return None
    import urllib.request
    system = (
        "You are RezpharmaCDSS, a probabilistic clinical decision-support assistant. "
        "Answer ONLY from the provided session evidence and knowledge-base excerpts. "
        "Never give personal medical advice; always state that a qualified clinician must verify. "
        "Cite provenance refs when available."
    )
    body = json.dumps({
        "model": _CHAT_LLM_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(grounded, default=str) + "\\n\\nQuestion: " + message},
        ],
        "temperature": 0.2,
    }).encode()
    req = urllib.request.Request(
        _CHAT_LLM_BASE.rstrip("/") + "/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + _CHAT_LLM_KEY},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data["choices"][0]["message"]["content"]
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
    llm = _llm_chat(req.message, grounded)
    if llm:
        grounded["answer"] = llm
        grounded["engine"] = "llm-augmented-grounded"
    return grounded


'''
content = content.replace(anchor, block + anchor, 1)
print("+ /api/v1/tools, /api/v1/tools/run, /api/v1/chat")

if had_crlf:
    content = content.replace("\n", "\r\n")
with open(PATH, "w", encoding="utf-8", newline="") as f:
    f.write(content)
print("Patch applied. Run: python -m py_compile api_server.py")