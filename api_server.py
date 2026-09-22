from fastapi import Depends
from routers import exports
from redis_client import get_redis
from fastapi.responses import StreamingResponse
import json
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os
from database import init_db
from routers import modules, workspace, auth_routes
# Keep your existing blackboard, advisor, and analyze logic imports here
# ... (Assume existing imports for Blackboard/Advisor are present) ...

app = FastAPI(title="RezpharmaCDSS Platform v4.0")

# CORS
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
@app.on_event("startup")
def startup_event():
    init_db()  # Creates the researchers and cases tables in Postgres

   # Mount the new v4.0 routers
app.include_router(auth_routes.router)
app.include_router(modules.router)
app.include_router(workspace.router)
@app.on_event("startup")
def startup():
    init_db() # Creates tables if they don't exist

# Mount new routers
app.include_router(auth_routes.router)
app.include_router(modules.router)
app.include_router(workspace.router)
app.include_router(exports.router)

# ... (Keep your existing /health, /policy, and /api/v1/analyze endpoints here) ...
# Ensure /api/v1/analyze now optionally accepts a user token to auto-save the case if requested.

@app.get("/")
def root():
    return {"service": "RezpharmaCDSS Platform", "version": "4.0", "status": "Modular & Stateful"}
@app.get("/api/v1/events/stream")
async def event_stream(redis=Depends(get_redis)):
    """Server-Sent Events endpoint for live dashboard updates."""
    async def generate():
        # Start reading from the latest events in the stream
        last_id = "0-0"
        while True:
            try:
                # Block for up to 5 seconds waiting for new events
                messages = redis.xread({"rezpharma:events": last_id}, block=5000, count=1)
                if messages:
                    for stream, msgs in messages:
                        for msg_id, fields in msgs:
                            last_id = msg_id
                            yield f"data: {json.dumps(fields)}\n\n"
            except redis.exceptions.ConnectionError:
                yield "data: {\"error\": \"Redis disconnected\"}\n\n"
                time.sleep(2)

    return StreamingResponse(generate(), media_type="text/event-stream")

# ─────────────────────────────────────────────────────────────
# Phase 3 add-on: research exports + Redis real-time event bus
# ─────────────────────────────────────────────────────────────
import json as _json
import time as _time
from fastapi.responses import StreamingResponse as _StreamingResponse
from routers import exports as _exports_router
from redis_client import get_redis as _get_redis

app.include_router(_exports_router.router)


@app.get("/api/v1/events/stream")
async def event_stream():
    def generate():
        r = _get_redis()
        last_id = "$"
        while True:
            try:
                msgs = r.xread({"rezpharma:events": last_id}, block=5000, count=5)
                if not msgs:
                    yield ": keepalive\n\n"
                    continue
                for _stream, entries in msgs:
                    for mid, fields in entries:
                        last_id = mid
                        yield "data: " + fields.get("payload", _json.dumps(fields)) + "\n\n"
            except Exception:
                yield 'data: {"error": "redis disconnected"}\n\n'
                _time.sleep(2)
    return _StreamingResponse(generate(), media_type="text/event-stream")
