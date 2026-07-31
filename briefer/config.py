from __future__ import annotations

from pydantic_settings import BaseSettings
from dotenv import load_dotenv


load_dotenv()


class Settings(BaseSettings):
    """Application configuration loaded from .env."""

    anthropic_api_key: str
    openai_api_key: str
    tavily_api_key: str | None = None  # optional — used for real web search in Ch.7
    default_model: str = "claude-sonnet-4-6"
    cheap_model: str = "claude-haiku-4-5"

    class Config:
        env_file = ".env"
        case_sensitive = False


settings = Settings()