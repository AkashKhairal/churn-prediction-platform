"""
FastAPI Application — Customer Churn Prediction API.

Entry point for the prediction service.
"""

import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from api.routes import load_artifacts, router
from src.utils import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts on startup."""
    logger.info("Starting Churn Prediction API...")
    success = load_artifacts()
    if success:
        logger.info("API ready — model loaded ✓")
    else:
        logger.warning("API started without model. Run training pipeline first.")
    yield
    logger.info("Shutting down API...")


app = FastAPI(
    title="Customer Churn Prediction API",
    description=(
        "Production-grade ML API for predicting telecom customer churn. "
        "Features SHAP-based explainability, batch predictions, and model metadata."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount frontend as static files
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")

# Include API routes
app.include_router(router, prefix="/api", tags=["predictions"])


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Customer Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "dashboard": "/app",
        "health": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
