from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os

from app.config import settings
from app.database import init_db
from app.services.sample_generator import generate_sample_datasets

from app.api.upload import router as upload_router
from app.api.datasets import router as datasets_router
from app.api.cleaning import router as cleaning_router
from app.api.eda import router as eda_router
from app.api.hypothesis import router as hypothesis_router
from app.api.feature_engineering import router as feature_engineering_router
from app.api.ml import router as ml_router
from app.api.ai import router as ai_router
from app.api.reports import router as reports_router

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    generate_sample_datasets()
    yield

app = FastAPI(
    title="DataSense AI API",
    description="Intelligent Data Science Platform Backend",
    version=settings.VERSION,
    lifespan=lifespan
)

# CORS — allow Netlify frontend (datanaza.netlify.app + previews) + local dev
allowed_origins = [
    "http://localhost:3000",
    "http://localhost:5173",
    "https://datanaza.netlify.app",
]
frontend_url = os.getenv("FRONTEND_URL", "").strip()
if frontend_url and frontend_url != "*":
    for url in frontend_url.split(","):
        cleaned = url.strip().rstrip("/")
        if cleaned and cleaned not in allowed_origins:
            allowed_origins.append(cleaned)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.netlify\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount API Routers
app.include_router(upload_router,              prefix="/api/upload")
app.include_router(datasets_router,            prefix="/api/datasets")
app.include_router(cleaning_router,            prefix="/api/datasets")
app.include_router(eda_router,                 prefix="/api/eda")
app.include_router(hypothesis_router,          prefix="/api/hypothesis")
app.include_router(feature_engineering_router, prefix="/api/features")
app.include_router(ml_router,                  prefix="/api/ml")
app.include_router(ai_router,                  prefix="/api/ai")
app.include_router(reports_router,             prefix="/api/reports")

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "app": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "gemini_configured": bool(settings.GEMINI_API_KEY and settings.GEMINI_API_KEY != "YOUR_GEMINI_API_KEY")
    }

@app.get("/")
def root():
    return {"message": "DataSense AI Backend is running. See /docs for API reference."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
