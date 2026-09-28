import re
import sys

PATH = "api_server.py"
with open(PATH, "r", encoding="utf-8") as f:
    content = f.read()

if "CORSMiddleware" in content:
    print("ℹ️ CORS middleware already present.")
    sys.exit(0)

cors_code = """
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://rezpharmacdss.me",
        "https://www.rezpharmacdss.me",
        "http://localhost:8000",
        "http://localhost:8501",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
"""

# Find where the FastAPI app is instantiated
match = re.search(r'app\s*=\s*FastAPI\([^)]*\)', content)
if match:
    insert_pos = match.end()
    content = content[:insert_pos] + "\n" + cors_code + content[insert_pos:]
    with open(PATH, "w", encoding="utf-8", newline="") as f:
        f.write(content)
    print("✅ CORS middleware successfully injected!")
else:
    print("⚠️ Could not find FastAPI app initialization.")