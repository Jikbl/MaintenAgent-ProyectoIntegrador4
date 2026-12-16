"""Configuración central de MaintenAgent.

Responsabilidades:
  1. Cargar variables de entorno desde .env (sin secretos en el código).
  2. Activar trazas automáticas en LangSmith cuando LANGSMITH_TRACING=true.
  3. Proveer un rate limiter compartido para respetar la cuota gratuita de Gemini.
  4. Exponer la fábrica crear_llm() usada por todos los nodos del agente.
"""
import os

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

DATOS = "datos"
load_dotenv()


def env_str(nombre: str, default: str = "") -> str:
    return os.getenv(nombre, default).strip()


def env_bool(nombre: str, default: bool = False) -> bool:
    valor = env_str(nombre, "true" if default else "false").lower()
    return valor in ("1", "true", "si", "sí", "yes", "on")


# --- Modelo LLM y Embeddings ---
API_KEY = env_str("LLM_API_KEY")
CHAT_MODEL = env_str("CHAT_MODEL", "gemini-3.5-flash-lite")
EMBEDDING_MODEL = env_str("EMBEDDING_MODEL", "models/gemini-embedding-001")

# --- Observabilidad (LangSmith) ---
TRAZAS = env_bool("LANGSMITH_TRACING", False) and bool(env_str("LANGSMITH_API_KEY"))
if not TRAZAS:
    os.environ["LANGSMITH_TRACING"] = "false"
os.environ.setdefault("LANGSMITH_PROJECT", "maintenagent-u4")
PROYECTO_TRAZAS = os.environ["LANGSMITH_PROJECT"]

# --- Servicios externos y seguridad ---
JIRA_MCP_URL = env_str("JIRA_MCP_URL", "https://mcp.atlassian.com/v1/mcp")
JIRA_PROYECTO_PERMITIDO = env_str("JIRA_PROYECTO_PERMITIDO", "MANT").upper()
JIRA_CLOUD_ID = env_str("JIRA_CLOUD_ID", "")
JIRA_MODO_SIMULADO = env_bool("JIRA_MODO_SIMULADO", False)

SLACK_BOT_TOKEN = env_str("SLACK_BOT_TOKEN", "")
SLACK_APP_TOKEN = env_str("SLACK_APP_TOKEN", "")
SLACK_CHANNEL_ID = env_str("SLACK_CHANNEL_ID", "")
SLACK_MODO_SIMULADO = env_bool("SLACK_MODO_SIMULADO", False)

PUERTO = int(env_str("PUERTO", "8000") or "8000")
ADMIN_TOKEN = env_str("ADMIN_TOKEN", "")

# --- Rate limiter global (cuida la cuota gratuita de Gemini: ~12 req/min) ---
LIMITE_LLM = InMemoryRateLimiter(
    requests_per_second=12 / 60,
    check_every_n_seconds=0.1,
    max_bucket_size=2,
)


def crear_llm() -> ChatGoogleGenerativeAI:
    """Crea el cliente de Gemini con reintentos y límite de velocidad compartido."""
    llave = env_str("LLM_API_KEY") or API_KEY
    if not llave:
        raise RuntimeError(
            "Falta LLM_API_KEY en el archivo .env. Copia .env.example como .env y coloca tu llave de Gemini."
        )
    return ChatGoogleGenerativeAI(
        model=env_str("CHAT_MODEL", CHAT_MODEL),
        google_api_key=llave,
        max_retries=3,
        rate_limiter=LIMITE_LLM,
    )


def crear_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Crea el cliente de embeddings de Gemini para similitud semántica determinista."""
    llave = env_str("LLM_API_KEY") or API_KEY
    if not llave:
        raise RuntimeError("Falta LLM_API_KEY en el archivo .env.")
    return GoogleGenerativeAIEmbeddings(
        model=env_str("EMBEDDING_MODEL", EMBEDDING_MODEL),
        google_api_key=llave,
    )
