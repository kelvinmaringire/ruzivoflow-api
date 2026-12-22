"""Settings for the AI assistant, read from the environment / ``.env``.

The only place that reads the assistant's environment variables. Every field
can be overridden by the upper-case variable of the same name, for example
``GEMINI_MODEL`` or ``AI_TEMPERATURE``.
"""
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    # Optional so Django still starts without it; get_llm() reports it missing.
    gemini_api_key: SecretStr | None = None

    gemini_model: str = "gemini-2.5-flash"
    gemini_fast_model: str = "gemini-3.5-flash-lite"

    ai_temperature: float = 0.2
    ai_timeout: float = 30  # seconds, per attempt
    ai_max_retries: int = 3

    # LangSmith tracing (observability/tracing.py). A service key also needs the
    # workspace id; the AWS region needs its own endpoint.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "ruzivoflow"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    langsmith_workspace_id: str | None = None

    # USD per million tokens, {"model": [input, output]}; merged over cost.PRICES.
    ai_model_prices: dict[str, tuple[float, float]] = {}


@lru_cache
def get_settings() -> Settings:
    return Settings()
