import json, csv, io
from fastapi import APIRouter, Depends, HTTPException, Response
from database import get_db
from auth import get_current_user

router = APIRouter(prefix="/api/v1/workspace/cases", tags=["Exports"])

def _fetch(case_id, db, user):
    with db.cursor() as cur:
        cur.execute("SELECT id, title, payload, result, created_at FROM cases WHERE id=%s AND researcher_id=%s", (case_id, user["id"]))
        row = cur.fetchone()
    if not row:
        raise HTTPException(404, "Case not found")
    return row

def _as_obj(v):
    if isinstance(v, (dict, list)):
        return v
    try:
        return json.loads(v or "{}")
    except Exception:
        return {}

@router.get("/{case_id}/export/json")
def export_json(case_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    row = _fetch(case_id, db, user)
    row["payload"] = _as_obj(row["payload"]); row["result"] = _as_obj(row["result"])
    return Response(content=json.dumps(row, indent=2, default=str), media_type="application/json",
                    headers={"Content-Disposition": f"attachment; filename=case_{case_id}.json"})

@router.get("/{case_id}/export/csv")
def export_csv(case_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    row = _fetch(case_id, db, user)
    out = io.StringIO(); w = csv.writer(out)
    w.writerow(["field", "value"])
    w.writerow(["case_id", row["id"]]); w.writerow(["title", row["title"]])
    w.writerow(["created_at", row["created_at"]])
    for pre, obj in (("payload", _as_obj(row["payload"])), ("result", _as_obj(row["result"]))):
        for k, v in obj.items():
            w.writerow([f"{pre}.{k}", json.dumps(v) if isinstance(v, (dict, list)) else v])
    return Response(content=out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=case_{case_id}.csv"})

@router.get("/{case_id}/export/pdf")
def export_pdf(case_id: int, appendix: bool = False, db=Depends(get_db), user=Depends(get_current_user)):
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor
    row = _fetch(case_id, db, user)
    result = _as_obj(row["result"]); payload = _as_obj(row["payload"])
    recs = result.get("recommendations", {}) or {}
    alerts = recs.get("selected_alerts", []) or []
    log = result.get("reasoning_log", []) or []
    knap = recs.get("knapsack", {}) or {}
    drift = recs.get("drift_monitor", {}) or {}
    bb = result.get("blackboard", {}) or {}
    DARK = HexColor("#0f172a"); RED = HexColor("#b91c1c"); AMB = HexColor("#b45309")
    BLUE = HexColor("#3b82f6"); LBLUE = HexColor("#93c5fd")
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=letter); W, H = letter; M = 54

    def hf(label):
        c.setFont("Helvetica", 7.5); c.setGray(0.45)
        c.drawString(M, 36, "RezpharmaCDSS - educational & research use only; not medical advice.")
        c.drawRightString(W - M, 36, f"Case #{row['id']} - {label}")
        c.setGray(0.0)

    # ---- PAGE 1: COVER + EXECUTIVE SUMMARY ----
    c.setFillColor(DARK); c.rect(0, H - 150, W, 150, fill=1, stroke=0)
    c.setFillColor(BLUE); c.rect(0, H - 156, W, 6, fill=1, stroke=0)
    c.setFillColor(HexColor("#ffffff")); c.setFont("Helvetica-Bold", 22)
    c.drawString(M, H - 78, "RezpharmaCDSS")
    c.setFont("Helvetica", 12); c.drawString(M, H - 100, "Clinical Research Report - Probabilistic Decision Support")
    c.setFillColor(LBLUE); c.setFont("Helvetica", 9)
    c.drawString(M, H - 124, f"Case #{row['id']}  |  Generated {str(row['created_at'])[:19]}")
    c.setFillColor(DARK)
    y = H - 200
    c.setFont("Helvetica-Bold", 13); c.drawString(M, y, "1. Case Summary"); y -= 20
    c.setFont("Helvetica", 10)
    c.drawString(M, y, f"Title: {row['title']}"); y -= 16
    c.drawString(M, y, f"Regimen: {payload.get('drugs', '')}"); y -= 16
    c.drawString(M, y, f"Alerts selected: {len(alerts)}   |   Suppressed: {recs.get('suppressed_count', 0)}   |   Knapsack budget: {knap.get('budget_units', '-')}"); y -= 16
    c.drawString(M, y, f"Total net benefit: {knap.get('total_net_benefit', '-')}   |   Drift monitor: {drift.get('action', '-')}"); y -= 16
    c.drawString(M, y, f"Blackboard pseudonym: {bb.get('pseudonym', '-')} (no PHI retained)"); y -= 30
    c.setFont("Helvetica-Bold", 13); c.drawString(M, y, "2. Executive Findings"); y -= 18
    if not alerts:
        c.setFont("Helvetica", 9.5); c.drawString(M, y, "No actionable alerts were selected for this regimen."); y -= 14
    for a in alerts:
        sev = (a.get("severity") or "").upper()
        c.setFillColor(RED if sev == "SEVERE" else AMB); c.setFont("Helvetica-Bold", 9.5)
        c.drawString(M, y, f"[{sev}]")
        c.setFillColor(DARK); c.setFont("Helvetica", 9.5)
        c.drawString(M + 56, y, (a.get("harm_proposition") or "")[:86]); y -= 13
        c.setFont("Helvetica-Oblique", 8.5); c.setGray(0.35)
        c.drawString(M + 56, y, f"Action: {a.get('recommended_action', '-')}  |  P(harm)={a.get('p_harm', '-')}  |  Net benefit={a.get('net_benefit', '-')}")
        c.setGray(0.0); y -= 18
    hf("Page 1 - Cover & Summary"); c.showPage()

    # ---- PAGE 2: ALERT DETAIL ----
    y = H - 60
    c.setFont("Helvetica-Bold", 13); c.drawString(M, y, "3. Alert Detail & Expected Utility"); y -= 20
    for a in alerts:
        if y < 130:
            hf("Alert detail"); c.showPage(); y = H - 60
            c.setFont("Helvetica-Bold", 13); c.drawString(M, y, "3. Alert Detail & Expected Utility (cont.)"); y -= 20
        sev = (a.get("severity") or "").upper()
        c.setFillColor(HexColor("#fef2f2") if sev == "SEVERE" else HexColor("#fffbeb"))
        c.rect(M, y - 62, W - 2 * M, 70, fill=1, stroke=0)
        c.setFillColor(RED if sev == "SEVERE" else AMB); c.rect(M, y - 62, 4, 70, fill=1, stroke=0)
        c.setFillColor(DARK); c.setFont("Helvetica-Bold", 10)
        c.drawString(M + 10, y, (a.get("harm_proposition") or "")[:78]); c.drawRightString(W - M - 8, y, sev)
        y -= 14
        c.setFont("Helvetica", 8.5); c.setGray(0.3)
        c.drawString(M + 10, y, (a.get("mechanism") or "")[:100]); y -= 12; c.setGray(0.0)
        eu = a.get("expected_utility_table", {}) or {}
        c.setFont("Helvetica", 8.5)
        c.drawString(M + 10, y, "Expected utility: " + "  |  ".join(f"{k}: {v}" for k, v in eu.items())[:108]); y -= 12
        c.drawString(M + 10, y, f"Recommended: {a.get('recommended_action', '-')}   |   Provenance: {', '.join(a.get('provenance_refs', []))}"); y -= 26
    hf("Page 2 - Alert detail"); c.showPage()

    # ---- PAGE 3: REASONING LOG + POLICY ----
    y = H - 60
    c.setFont("Helvetica-Bold", 13); c.drawString(M, y, "4. Reasoning Log (Provenance Trail)"); y -= 18
    c.setFont("Courier", 8.5)
    for line in log:
        if y < 70:
            hf("Reasoning log"); c.showPage(); y = H - 60; c.setFont("Courier", 8.5)
        c.drawString(M + 6, y, line[:105]); y -= 12
    y -= 16
    c.setFont("Helvetica-Bold", 13); c.drawString(M, y, "5. Policy"); y -= 16
    c.setFont("Helvetica", 8.5)
    pol = recs.get("policy_banner", "") or ""
    for i in range(0, len(pol), 95):
        if y < 60:
            hf("Policy"); c.showPage(); y = H - 60; c.setFont("Helvetica", 8.5)
        c.drawString(M, y, pol[i:i + 95]); y -= 11
    hf("Page 3 - Reasoning & policy"); c.showPage()

    # ---- OPTIONAL APPENDIX ----
    if appendix:
        y = H - 60
        c.setFont("Helvetica-Bold", 12); c.drawString(M, y, "Appendix A. Machine-readable Blackboard state"); y -= 14
        c.setFont("Courier", 7)
        for line in json.dumps(result, indent=2, default=str).splitlines():
            if y < 50:
                hf("Appendix"); c.showPage(); y = H - 60; c.setFont("Courier", 7)
            c.drawString(M, y, line[:118]); y -= 9
        hf("Appendix")
    c.save(); buf.seek(0)
    return Response(content=buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=case_{case_id}.pdf"})
