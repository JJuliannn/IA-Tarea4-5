"""Configuración central compartida por todos los módulos (las 3 personas la usan)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:  # python-dotenv es opcional
    pass

ROOT_DIR = Path(__file__).resolve().parents[1]
LANGFUSE_ENABLED = bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def _env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if value is None:
        raise RuntimeError(f"Falta la variable de entorno {name} (ver .env.example)")
    return value


@dataclass(frozen=True)
class Models:
    # Modelos de Google Gemini disponibles en el plan GRATUITO (nov-2026). Los Pro no tienen cuota gratis.
    orchestrator: str = _env("MODEL_ORCHESTRATOR", "gemini-3.8-flash")    # el más fuerte gratuito
    medium: str = _env("MODEL_MEDIUM", "gemini-3.5-flash-lite")           # RAG, Web, Transaccional
    cheap: str = _env("MODEL_CHEAP", "gemini-3.1-flash-lite")             # Resumidor


MODELS = Models()


def dsn(role: str = "app") -> str:
    """Cadena de conexión para el rol pedido: 'admin' (seed), 'mcp' (MCP Server) o 'app'."""
    user = _env({"admin": "DB_ADMIN_USER", "mcp": "DB_MCP_USER", "app": "DB_APP_USER"}[role],
                {"admin": "admin", "mcp": "mcp_reader", "app": "app_user"}[role])
    pwd = _env({"admin": "DB_ADMIN_PASSWORD", "mcp": "DB_MCP_PASSWORD", "app": "DB_APP_PASSWORD"}[role],
               {"admin": "admin_pwd", "mcp": "mcp_reader_pwd", "app": "app_user_pwd"}[role])
    return (
        f"host={_env('DB_HOST', '127.0.0.1')} port={_env('DB_PORT', '5433')} "
        f"dbname={_env('DB_NAME', 'fintrack')} user={user} password={pwd} connect_timeout=5"
    )
