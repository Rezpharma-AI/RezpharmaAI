from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from database import get_db
from auth import hash_password, verify_password, create_access_token
router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])

class UserAuth(BaseModel):
    email: EmailStr
    password: str

@router.post("/register")
def register(user: UserAuth, db=Depends(get_db)):
    if not db: raise HTTPException(500, "DB not configured")
    with db.cursor() as cur:
        try:
            cur.execute("INSERT INTO researchers (email, password_hash) VALUES (%s, %s) RETURNING id",
                        (user.email, hash_password(user.password)))
            new_id = cur.fetchone()['id']
            db.commit()
            return {"access_token": create_access_token({"sub": user.email, "id": new_id})}
        except Exception:
            raise HTTPException(400, "Email already registered")

@router.post("/login")
def login(user: UserAuth, db=Depends(get_db)):
    if not db: raise HTTPException(500, "DB not configured")
    with db.cursor() as cur:
        cur.execute("SELECT * FROM researchers WHERE email = %s", (user.email,))
        row = cur.fetchone()
        if not row or not verify_password(user.password, row['password_hash']):
            raise HTTPException(401, "Incorrect email or password")
        return {"access_token": create_access_token({"sub": user.email, "id": row['id']})}
