import pytest
from pydantic import ValidationError

from legal_assistant256.settings import Settings


def test_loads_from_env(monkeypatch):
    monkeypatch.setenv("LEGAL_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("LEGAL_LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LEGAL_EMBEDDING_MODEL", "bge-m3:latest")
    monkeypatch.setenv("LEGAL_EMBEDDING_BASE_URL", "https://embeddings.test")
    monkeypatch.setenv("LEGAL_EMBEDDING_API_KEY", "embedding-secret")
    s = Settings(_env_file=None)  # ignore your real .env
    assert s.llm_model == "gpt-oss:20b"
    assert s.llm_base_url == "https://example.test/v1"
    assert s.embedding_model == "bge-m3:latest"
    assert s.embedding_base_url == "https://embeddings.test"
    assert s.embedding_api_key.get_secret_value() == "embedding-secret"


def test_embedding_defaults_to_ollama_model(monkeypatch):
    monkeypatch.setenv("LEGAL_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.delenv("LEGAL_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("LEGAL_EMBEDDING_BASE_URL", raising=False)
    settings = Settings(_env_file=None)

    assert settings.embedding_model == "bge-m3"
    assert settings.embedding_base_url is None


def test_model_is_required(monkeypatch):
    monkeypatch.delenv("LEGAL_LLM_MODEL", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_not_leaked_in_repr(monkeypatch):
    monkeypatch.setenv("LEGAL_LLM_MODEL", "m")
    monkeypatch.setenv("LEGAL_LLM_API_KEY", "sk-secret")
    monkeypatch.setenv("LEGAL_EMBEDDING_API_KEY", "embedding-secret")
    representation = repr(Settings(_env_file=None))
    assert "sk-secret" not in representation
    assert "embedding-secret" not in representation
