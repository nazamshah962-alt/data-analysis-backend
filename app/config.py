import os
from pathlib import Path
from pydantic import BaseModel

# Use /app/storage if a Render persistent disk is mounted and writable;
# otherwise fall back to local storage inside the project directory (works on Render Free tier).
BASE_DIR = Path(__file__).resolve().parent.parent
RENDER_DISK = Path("/app/storage")

if os.getenv("RENDER", "") != "" and RENDER_DISK.exists() and os.access(RENDER_DISK, os.W_OK):
    STORAGE_DIR = RENDER_DISK
    DATA_DIR = RENDER_DISK / "data"
else:
    STORAGE_DIR = BASE_DIR / "storage"
    DATA_DIR = BASE_DIR / "data"

os.makedirs(STORAGE_DIR / "datasets", exist_ok=True)
os.makedirs(STORAGE_DIR / "models", exist_ok=True)
os.makedirs(STORAGE_DIR / "reports", exist_ok=True)
os.makedirs(DATA_DIR / "samples", exist_ok=True)

class Settings:
    PROJECT_NAME: str = "DataSense AI"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api"

    # Storage settings
    STORAGE_PATH: Path = STORAGE_DIR
    DATA_PATH: Path = DATA_DIR
    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
    MAX_PREVIEW_ROWS: int = int(os.getenv("MAX_PREVIEW_ROWS", "100"))

    # Gemini AI settings
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Server settings
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    DEBUG: bool = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")

    # CORS / Frontend URL (set to Netlify URL in production)
    FRONTEND_URL: str = os.getenv("FRONTEND_URL", "*")

settings = Settings()
