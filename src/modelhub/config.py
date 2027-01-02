"""
src/modelhub/config.py
----------------------
Centralized configuration loader for ModelHub (no extra dependencies).

Precedence order (highest -> lowest):
  1. Process environment variables (`os.getenv`)
  2. Streamlit secrets (`st.secrets`, when running inside Streamlit)
  3. Local `.env` file at the repository root (gitignored)

Never logs or returns secret values in status helpers.
"""

import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def _parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse KEY=VALUE pairs from a local .env file using stdlib only."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                values[key] = val
    except OSError:
        return values
    return values


def _get_from_streamlit_secrets(key: str) -> str:
    """Safely read a key from st.secrets if Streamlit is active."""
    try:
        import streamlit as st

        val = st.secrets.get(key)
        return str(val).strip() if val is not None else ""
    except Exception:
        return ""


def get_config_value(
    key: str,
    default: str = "",
    env_path: Path = DEFAULT_ENV_FILE,
) -> tuple[str, str]:
    """
    Resolve a configuration value and report its source without logging it.

    Returns:
        (value, source) where source is one of:
        "env", "streamlit_secrets", "dotenv", or "default".
    """
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val, "env"

    secret_val = _get_from_streamlit_secrets(key)
    if secret_val:
        return secret_val, "streamlit_secrets"

    dotenv_val = _parse_env_file(env_path).get(key, "").strip()
    if dotenv_val:
        return dotenv_val, "dotenv"

    return default, "default"


def get_gemini_api_key(env_path: Path = DEFAULT_ENV_FILE) -> str:
    """Return the resolved GEMINI_API_KEY (or empty string if missing)."""
    val, _ = get_config_value("GEMINI_API_KEY", default="", env_path=env_path)
    return val


def get_gemini_model(env_path: Path = DEFAULT_ENV_FILE) -> str:
    """Return the configured Gemini model name."""
    val, _ = get_config_value("GEMINI_MODEL", default=DEFAULT_GEMINI_MODEL, env_path=env_path)
    return val or DEFAULT_GEMINI_MODEL


def get_config_status(env_path: Path = DEFAULT_ENV_FILE) -> dict[str, Any]:
    """Return a safe, secret-free configuration status summary."""
    key_val, key_source = get_config_value("GEMINI_API_KEY", default="", env_path=env_path)
    model_val, model_source = get_config_value(
        "GEMINI_MODEL", default=DEFAULT_GEMINI_MODEL, env_path=env_path
    )
    return {
        "gemini_configured": bool(key_val),
        "gemini_key_source": key_source if key_val else "missing",
        "gemini_model": model_val or DEFAULT_GEMINI_MODEL,
        "gemini_model_source": model_source,
    }
