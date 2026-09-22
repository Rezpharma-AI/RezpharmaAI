import os, time, json, random
import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
r = redis.from_url(REDIS_URL, decode_responses=True)
try:
    r.config_set("stop-writes-on-bgsave-error", "no")
except Exception:
    pass


PATIENTS = ["pt-001", "pt-002", "pt-003"]
DRUGS = [["Warfarin", "Amiodarone"], ["Vancomycin", "Furosemide"], ["Tacrolimus", "Clarithromycin"]]

print("Ward simulator connected to", REDIS_URL.split("@")[-1])
try:
    while True:
        event = {
            "patient_id": random.choice(PATIENTS),
            "timestamp": time.time(),
            "event_type": "vitals_update",
            "vitals": {"heart_rate": random.randint(60, 110),
                       "potassium": round(random.uniform(3.2, 5.5), 1),
                       "qtc": random.randint(400, 480),
                       "creatinine": round(random.uniform(0.8, 2.5), 1)},
            "active_drugs": random.choice(DRUGS),
        }
        r.xadd("rezpharma:events", {"payload": json.dumps(event)}, maxlen=1000)
        print("pushed", event["patient_id"], "K+", event["vitals"]["potassium"], "QTc", event["vitals"]["qtc"])
        time.sleep(3)
except KeyboardInterrupt:
    print("stopped")
