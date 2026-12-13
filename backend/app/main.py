"""FastAPI application entry point for the AI Visual Defect Inspection System."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import UPLOADS_DIR
from app.database.db import init_db
from app.routes.inspection import router as inspection_router
from app.services.model import model_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize SQLite tables and load trained ResNet-18 models on startup."""
    init_db()
    model_service.load_all_models()
    yield


app = FastAPI(
    title="AI Visual Defect Inspection System",
    description="AI-powered industrial quality inspection API for metal fasteners",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve stored inspection images for Results and History views
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")

# Mount inspection API routes
app.include_router(inspection_router, prefix="/api")


@app.get("/")
def home():
    return {
        "message": "AI Visual Defect Inspection System is running!",
        "model_mode": model_service.mode,
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model_service.loaded else "degraded",
        "model": model_service.get_status(),
    }
