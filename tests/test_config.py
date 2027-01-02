"""Unit tests for centralized config loading (env -> st.secrets -> .env)."""

from pathlib import Path

from src.modelhub.config import (
    get_config_status,
    get_config_value,
    get_gemini_api_key,
    get_gemini_model,
)


def test_dotenv_fallback_when_env_missing(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        'GEMINI_API_KEY="demo-dotenv-key"\n'
        "GEMINI_MODEL=gemini-2.5-flash\n",
        encoding="utf-8",
    )

    val, source = get_config_value("GEMINI_API_KEY", env_path=env_file)
    assert val == "demo-dotenv-key"
    assert source == "dotenv"
    assert get_gemini_api_key(env_path=env_file) == "demo-dotenv-key"
    assert get_gemini_model(env_path=env_file) == "gemini-2.5-flash"

    status = get_config_status(env_path=env_file)
    assert status["gemini_configured"] is True
    assert status["gemini_key_source"] == "dotenv"
    assert "demo-dotenv-key" not in str(status)


def test_env_var_takes_precedence_over_dotenv(tmp_path: Path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")

    val, source = get_config_value("GEMINI_API_KEY", env_path=env_file)
    assert val == "from-env"
    assert source == "env"


def test_missing_key_reports_safe_status(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    status = get_config_status(env_path=tmp_path / "missing.env")
    assert status["gemini_configured"] is False
    assert status["gemini_key_source"] == "missing"
