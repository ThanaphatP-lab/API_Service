from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_REPOSITORY = "dots-studio/dots.mocr"

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOTS_MOCR_", env_file=".env", extra="ignore")
    base_url: str = "http://localhost:8095/v1"
    served_model: str = "dots-mocr"
    api_key: str = "EMPTY"
    max_upload_bytes: int = Field(default=10 * 1024**2, ge=1, le=20 * 1024**2)
    max_pixels: int = Field(default=40_000_000, ge=1, le=40_000_000)
    max_dimension: int = Field(default=12000, ge=1, le=12000)
    max_response_bytes: int = Field(default=8 * 1024**2, ge=1024, le=16 * 1024**2)
    request_timeout_seconds: float = Field(default=180, gt=0, le=600)
    model_revision: str = "main"
    max_tokens: int = Field(default=24000, ge=1, le=32768)
