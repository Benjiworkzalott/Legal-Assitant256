# src/legal_assistant/llm.py
from openai import OpenAI

from .settings import Settings


def make_client(settings: Settings) -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=settings.llm_timeout_s,
    )
