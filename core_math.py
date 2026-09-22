import math
from typing import List, Optional

QT_LIABILITY = {"amiodarone": 12, "clarithromycin": 8, "sotalol": 15, "trazodone": 5,
                "haloperidol": 8, "fingolimod": 8, "tacrolimus": 4, "cyclosporine": 2,
                "quetiapine": 6, "ondansetron": 4}
SYNONYMS = {"asa": "Acetylsalicylic acid", "aspirin": "Acetylsalicylic acid",
            "coumadin": "Warfarin", "cordarone": "Amiodarone", "zocor": "Simvastatin",
            "biaxin": "Clarithromycin", "depakote": "Valproic Acid"}

def norm_name(name: str) -> str:
    low = name.strip().lower()
    return SYNONYMS.get(low, name.strip().title())

def kinetic_gfr(series: List[float], dt_h: float, age: float, wt: float, female: bool) -> float:
    if len(series) < 2: return 0.0
    c1, c2 = series[0] * 10.0, series[-1] * 10.0
    dt_min = max(dt_h, 0.5) * 60.0
    v = 0.6 * wt
    scr_mid = (series[0] + series[-1]) / 2.0
    cl_ss = (((140.0 - age) * wt) / (72.0 * scr_mid)) * (0.85 if female else 1) / 1000.0
    g = cl_ss * (scr_mid * 10.0)
    dcdt = (c2 - c1) / dt_min
    cl = (g - v * dcdt) / ((c1 + c2) / 2.0)
    return min(max(cl * 1000.0, 5.0), 200.0)

def sd(a: List[float]) -> float:
    if len(a) < 2: return 0.0
    m = sum(a) / len(a)
    return math.sqrt(sum((x - m) ** 2 for x in a) / (len(a) - 1))

def bocpd_lite(series: List[float]) -> float:
    if len(series) < 3: return 0.0
    best = 0.0
    for t in range(1, len(series)):
        b, a = series[:t], series[t:]
        s1, s2 = sd(b) or 0.05, sd(a) or 0.05
        z = abs(sum(a)/len(a) - sum(b)/len(b)) / math.sqrt(s1*s1/len(b) + s2*s2/len(a))
        best = max(best, 1.0 / (1.0 + math.exp(-(z - 2.0))))
    return best

def fuse_ef(meas: List[tuple]) -> Optional[dict]:
    if not meas: return None
    num = sum(ef / (s * s) for ef, s in meas)
    den = sum(1.0 / (s * s) for _ef, s in meas)
    mu = num / den
    sig = math.sqrt(1.0 / den)
    return {"mu": mu, "sd": sig, "lo": mu - 1.96 * sig - 2.5, "hi": mu + 1.96 * sig + 2.5}
