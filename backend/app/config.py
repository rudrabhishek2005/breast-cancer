"""
Application configuration for HyperBench AI.
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings

# Silence joblib physical core warning on Windows
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    APP_NAME: str = "HyperBench AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # Paths
    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models"
    UPLOAD_DIR: Path = BASE_DIR / "data" / "uploads"
    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'hyperbench.db'}"
    
    # ML Defaults
    RANDOM_SEED: int = 42
    DEFAULT_CV_FOLDS: int = 5
    DEFAULT_OPTUNA_TRIALS: int = 25
    TEST_SPLIT_RATIO: float = 0.20
    
    # CORS
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost:8000",
        "*"
    ]

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()

# Ensure directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
