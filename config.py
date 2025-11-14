import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"sqlite:///{(BASE_DIR / 'storage' / 'ai_service.db').as_posix()}",
)

STORAGE_DIR = BASE_DIR / "storage"
DATASETS_DIR = STORAGE_DIR / "datasets"
MODELS_DIR = STORAGE_DIR / "models"
LOGS_DIR = STORAGE_DIR / "logs"

for folder in (DATASETS_DIR, MODELS_DIR, LOGS_DIR):
    folder.mkdir(parents=True, exist_ok=True)