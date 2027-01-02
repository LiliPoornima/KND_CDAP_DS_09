"""FastAPI server for the FinSight AI React UI.

Exposes all existing Streamlit/backend module functions over REST without modifying
any backend code, trained models, datasets, or outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

API_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = API_DIR.parent
PROJECT_ROOT = FRONTEND_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api.db import init_db
from frontend.api.routes_banking import router as banking_router
from frontend.api.routes_component02 import router as component02_router
from frontend.api.routes_component02_assessment import router as component02_assessment_router
from frontend.api.routes_component02_experiment04 import router as component02_experiment04_router
from backend.src.financial_inclusion.experiment_05.api import router as component02_experiment05_router
from frontend.api.routes_credit_risk import router as credit_risk_router
from frontend.api.routes_financial_capability import router as financial_capability_router
from frontend.api.routes_financial_inclusion import router as financial_inclusion_router
from frontend.api.routes_integrated import router as integrated_router

app = FastAPI(
    title="FinSight AI Decision-Support API",
    version="1.0.0",
    description="Frontend-for-React REST bridge over existing FinSight AI backend modules.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(banking_router)
app.include_router(component02_router)
app.include_router(component02_assessment_router)
app.include_router(component02_experiment04_router)
app.include_router(component02_experiment05_router)
app.include_router(credit_risk_router)
app.include_router(financial_inclusion_router)
app.include_router(financial_capability_router)
app.include_router(integrated_router)


@app.on_event("startup")
def _startup_db() -> None:
    init_db()

ASSETS_DIR = FRONTEND_DIR / "assets"
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "FinSight AI Frontend API"}


@app.get("/api/market-risk/status")
def market_risk_status() -> dict[str, str]:
    return {
        "component": "Component 03 · Market Risk Analysis",
        "status": "not_implemented",
        "message": (
            "A Market Risk assessment frontend is not implemented in this project yet. "
            "The navigation destination remains available, and no backend or model logic was altered."
        ),
    }


DIST_DIR = FRONTEND_DIR / "web" / "dist"
if DIST_DIR.is_dir():
    app.mount("/app-assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="web_assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("frontend.api.server:app", host="127.0.0.1", port=8000, reload=True)
