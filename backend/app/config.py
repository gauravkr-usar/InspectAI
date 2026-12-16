from pathlib import Path
from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    app_name: str = "InspectAI"
    app_version: str = "1.0.0"
    database_url: str = f"sqlite:///{(BASE_DIR / 'data' / 'inspectai.db').as_posix()}"
    mlflow_tracking_uri: str = f"sqlite:///{(BASE_DIR / 'data' / 'mlflow.db').as_posix()}"
    mlflow_experiment_name: str = "InspectAI-Defect-Inspection"
    model_dir: Path = BASE_DIR / "models"
    artifacts_dir: Path = BASE_DIR / "data" / "artifacts"
    dataset_dir: Path = BASE_DIR / "data" / "dataset"

    # Decision thresholds (can be calibrated at runtime)
    review_threshold: float = 0.35
    reject_threshold: float = 0.65
    image_size: int = 224

    class Config:
        env_prefix = "INSPECTAI_"
        env_file = ".env"


settings = Settings()
settings.model_dir.mkdir(parents=True, exist_ok=True)
settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
settings.dataset_dir.mkdir(parents=True, exist_ok=True)
(BASE_DIR / "data").mkdir(parents=True, exist_ok=True)
