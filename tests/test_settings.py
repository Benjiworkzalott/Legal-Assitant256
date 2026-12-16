import pytest
from pydantic import ValidationError

from legal_assistant256.settings import Settings


def test_loads_from_env(monkeypatch):
    monkeypatch.setenv("LEGAL_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("LEGAL_LLM_BASE_URL", "https://example.test/v1")
    s = Settings(_env_file=None)  # ignore your real .env
    assert s.llm_model == "gpt-oss:20b"
    assert s.llm_base_url == "https://example.test/v1"


def test_model_is_required(monkeypatch):
    monkeypatch.delenv("LEGAL_LLM_MODEL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_not_leaked_in_repr(monkeypatch):
    monkeypatch.setenv("LEGAL_LLM_MODEL", "m")
    monkeypatch.setenv("LEGAL_LLM_API_KEY", "sk-secret")
    assert "sk-secret" not in repr(Settings(_env_file=None))
