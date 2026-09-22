import json
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from database import get_db
from auth import get_current_user

router = APIRouter(prefix="/api/v1/workspace", tags=["Workspace"])

class CaseSave(BaseModel):
    title: str
    payload: dict
    result: dict

@router.post("/cases")
def save_case(data: CaseSave, db=Depends(get_db), user=Depends(get_current_user)):
    if not db: raise HTTPException(500, "DB not configured")
    with db.cursor() as cur:
        cur.execute("INSERT INTO cases (researcher_id, title, payload, result) VALUES (%s, %s, %s, %s) RETURNING id",
                    (user['id'], data.title, json.dumps(data.payload), json.dumps(data.result)))
        new_id = cur.fetchone()['id']
        db.commit()
        return {"case_id": new_id, "status": "saved"}

@router.get("/cases")
def list_cases(db=Depends(get_db), user=Depends(get_current_user)):
    if not db: raise HTTPException(500, "DB not configured")
    with db.cursor() as cur:
        cur.execute("SELECT id, title, created_at FROM cases WHERE researcher_id = %s ORDER BY created_at DESC LIMIT 50", (user['id'],))
        return cur.fetchall()
