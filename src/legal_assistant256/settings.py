# src/legal_assistant/settings.py
from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="LEGAL_", extra="ignore")

    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: SecretStr = SecretStr("ollama")  # ignored by Ollama
    llm_model: str  # required
    llm_timeout_s: float = 60.0
    llm_reasoning_effort: str | None = None  # "low" for gpt-oss; None for providers that reject it
    embedding_base_url: str | None = None
    embedding_api_key: SecretStr | None = None
    embedding_model: str = "bge-m3"
    embedding_timeout_s: float = 120.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
