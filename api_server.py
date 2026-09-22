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

# ... (Keep your existing /health, /policy, and /api/v1/analyze endpoints here) ...
# Ensure /api/v1/analyze now optionally accepts a user token to auto-save the case if requested.

@app.get("/")
def root():
    return {"service": "RezpharmaCDSS Platform", "version": "4.0", "status": "Modular & Stateful"}