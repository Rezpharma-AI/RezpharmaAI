from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
import core_math
router = APIRouter(prefix="/api/v1/modules", tags=["Modules"])

class M3Request(BaseModel):
    scr_series: List[float]
    interval_h: float = 24.0
    age: float = 65.0
    weight_kg: float = 75.0
    sex: str = "male"
class M4Request(BaseModel):
    ef_echo: Optional[float] = None
    ef_pocus: Optional[float] = None
    ef_cmr: Optional[float] = None

@router.post("/m3/kinetic-gfr")
def run_m3(req: M3Request):
    kegfr = core_math.kinetic_gfr(req.scr_series, req.interval_h, req.age, req.weight_kg, req.sex=="female")
    bocpd = core_math.bocpd_lite(req.scr_series)
    return {"kegfr_ml_min": round(kegfr, 1), "change_point_prob": round(bocpd, 3)}

@router.post("/m4/ef-fusion")
def run_m4(req: M4Request):
    meas = [(m, s) for m, s in ((req.ef_echo, 5.0), (req.ef_pocus, 8.0), (req.ef_cmr, 3.0)) if m is not None]
    return {"fused_ef": core_math.fuse_ef(meas)}
