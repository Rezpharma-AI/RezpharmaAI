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
def export_pdf(case_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    row = _fetch(case_id, db, user)
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=letter); W, H = letter; y = H - 60
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "RezpharmaCDSS - Clinical Research Report"); y -= 24
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Case #{row['id']} - {row['title']}"); y -= 14
    c.drawString(50, y, f"Generated: {row['created_at']}"); y -= 14
    c.drawString(50, y, "Policy: educational & research use only; not medical advice."); y -= 24
    def section(title, obj):
        nonlocal y
        c.setFont("Helvetica-Bold", 12); c.drawString(50, y, title); y -= 14
        c.setFont("Courier", 8)
        for line in json.dumps(obj, indent=2, default=str).splitlines():
            if y < 60:
                c.showPage(); y = H - 60; c.setFont("Courier", 8)
            c.drawString(60, y, line[:110]); y -= 10
        y -= 12
    section("INPUT PAYLOAD", _as_obj(row["payload"]))
    section("SYSTEM RESULT", _as_obj(row["result"]))
    c.save(); buf.seek(0)
    return Response(content=buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=case_{case_id}.pdf"})
