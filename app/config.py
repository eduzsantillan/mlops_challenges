from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    api_key: str = "secret"
    rate_limit_per_minute: int = 60
    model_path: str = "models/hypertension_model.joblib"
    model_meta_path: str = "models/metadata.json"
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
