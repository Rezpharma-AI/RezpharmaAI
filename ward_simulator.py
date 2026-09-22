import os
import time
import json
import random
import redis

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
r = redis.from_url(REDIS_URL, decode_responses=True)

PATIENTS = ["pt-001", "pt-002", "pt-003"]
DRUGS = [["Warfarin", "Amiodarone"], ["Vancomycin", "Furosemide"], ["Tacrolimus", "Clarithromycin"]]

print("🏥 Starting FHIR Ward Simulator... Press Ctrl+C to stop.")

try:
    while True:
        pt = random.choice(PATIENTS)
        drugs = random.choice(DRUGS)
        
        event = {
            "patient_id": pt,
            "timestamp": time.time(),
            "event_type": "vitals_update",
            "vitals": {
                "heart_rate": random.randint(60, 110),
                "potassium": round(random.uniform(3.2, 5.5), 1),
                "qtc": random.randint(400, 480),
                "creatinine": round(random.uniform(0.8, 2.5), 1)
            },
            "active_drugs": drugs
        }
        
        # Push to Redis Stream 'rezpharma:events'
        r.xadd("rezpharma:events", event, maxlen=1000)
        print(f"📡 Pushed event for {pt} (K+: {event['vitals']['potassium']}, QTc: {event['vitals']['qtc']})")
        
        time.sleep(3) # New event every 3 seconds
except KeyboardInterrupt:
    print("\n🛑 Simulator stopped.")