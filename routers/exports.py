import json
import csv
import io
from fastapi import APIRouter, Depends, HTTPException, Response
from database import get_db
from auth import get_current_user
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors

router = APIRouter(prefix="/api/v1/workspace/cases", tags=["Exports"])

@router.get("/{case_id}/export/json")
def export_json(case_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    with db.cursor() as cur:
        cur.execute("SELECT title, payload, result, created_at FROM cases WHERE id = %s AND researcher_id = %s", (case_id, user['id']))
        row = cur.fetchone()
        if not row: raise HTTPException(404, "Case not found")
        return Response(content=json.dumps(row, indent=2, default=str), media_type="application/json")

@router.get("/{case_id}/export/csv")
def export_csv(case_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    with db.cursor() as cur:
        cur.execute("SELECT title, payload, result, created_at FROM cases WHERE id = %s AND researcher_id = %s", (case_id, user['id']))
        row = cur.fetchone()
        if not row: raise HTTPException(404, "Case not found")
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Field", "Value"])
    writer.writerow(["Case ID", case_id])
    writer.writerow(["Title", row['title']])
    writer.writerow(["Created At", row['created_at']])
    writer.writerow(["Payload", json.dumps(row['payload'])])
    writer.writerow(["Result", json.dumps(row['result'])])
    
    return Response(content=output.getvalue(), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=case_{case_id}.csv"})

@router.get("/{case_id}/export/pdf")
def export_pdf(case_id: int, db=Depends(get_db), user=Depends(get_current_user)):
    with db.cursor() as cur:
        cur.execute("SELECT title, payload, result, created_at FROM cases WHERE id = %s AND researcher_id = %s", (case_id, user['id']))
        row = cur.fetchone()
        if not row: raise HTTPException(404, "Case not found")

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, 750, f"RezpharmaCDSS Clinical Report: Case #{case_id}")
    
    c.setFont("Helvetica", 10)
    y = 720
    c.drawString(50, y, f"Title: {row['title']}")
    y -= 20
    c.drawString(50, y, f"Date: {row['created_at']}")
    y -= 30
    
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Clinical Payload:")
    y -= 15
    c.setFont("Helvetica", 10)
    payload_text = json.dumps(row['payload'], indent=2)
    for line in payload_text.split('\n'):
        c.drawString(60, y, line)
        y -= 12
        
    y -= 20
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "System Result & Alerts:")
    y -= 15
    c.setFont("Helvetica", 10)
    result_text = json.dumps(row['result'], indent=2)
    for line in result_text.split('\n'):
        if y < 50: # New page if needed
            c.showPage()
            c.setFont("Helvetica", 10)
            y = 750
        c.drawString(60, y, line)
        y -= 12

    c.save()
    buffer.seek(0)
    return Response(content=buffer.getvalue(), media_type="application/pdf", headers={"Content-Disposition": f"attachment; filename=case_{case_id}.pdf"})