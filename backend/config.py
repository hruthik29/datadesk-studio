import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent
if load_dotenv:
    load_dotenv(BASE_DIR / ".env")


def _int_env(name, default):
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float_env(name, default):
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # -----------------------------------------------------------------------
    # 1. SERVER BINDING (Docker & Local Uniformity)
    # -----------------------------------------------------------------------
    # PORT: Defaults to 5501 (matches server.mjs proxy fallback & docker-compose)
    port: int = _int_env("PORT", 5501)
    
    # HOST: 0.0.0.0 allows Flask to listen on local loopback AND Docker bridge networks
    host: str = os.getenv("HOST", "0.0.0.0")

    # -----------------------------------------------------------------------
    # 2. DATABASE & SERVICE HOSTS
    # -----------------------------------------------------------------------
    # In Docker Compose: env vars override these (e.g. POSTGRES_HOST=postgresdb)
    # Non-Docker / SSH Proxy: Automatically defaults to 127.0.0.1 (local workstation)
    postgres_host: str = os.getenv("POSTGRES_HOST", "127.0.0.1")
    postgres_port: int = _int_env("POSTGRES_PORT", 5432)
    
    mongo_host: str = os.getenv("MONGO_HOST", "127.0.0.1")
    mongo_port: int = _int_env("MONGO_PORT", 27017)

    # Note: Handles both OLLAMA_HOST (from docker-compose) and OLLAMA_BASE_URL
    ollama_url: str = os.getenv(
        "OLLAMA_HOST", 
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    ).rstrip("/")

    # -----------------------------------------------------------------------
    # 3. EXISTING PATHS & AI CONFIG
    # -----------------------------------------------------------------------
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    document_dir: Path = BASE_DIR / "data" / "documents"
    metadata_layer_dir: Path = BASE_DIR / "data" / "metadata_layers"
    vector_store_path: Path = BASE_DIR / "data" / "vector_store"
    index_state_path: Path = BASE_DIR / "data" / "pipeline" / "metadata" / "rag_index.json"
    cache_path: Path = BASE_DIR / "data" / "pipeline" / "metadata" / "rag_cache.json"
    
    vector_backend: str = os.getenv("DATADESK_VECTOR_BACKEND", "pgvector").lower()
    embedding_model: str = os.getenv(
        "DATADESK_EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    reranker_model: str = os.getenv(
        "DATADESK_RERANKER_MODEL",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    ollama_model: str = os.getenv("DATADESK_OLLAMA_MODEL", "qwen3:8b")
    ollama_fallback_model: str = os.getenv("DATADESK_OLLAMA_FALLBACK_MODEL", "qwen3.5:4b")
    ollama_timeout: float = _float_env("DATADESK_OLLAMA_TIMEOUT", 120.0)
    chunk_size: int = _int_env("DATADESK_CHUNK_SIZE", 1000)
    chunk_overlap: int = _int_env("DATADESK_CHUNK_OVERLAP", 150)
    max_tabular_index_rows: int = _int_env("DATADESK_MAX_TABULAR_INDEX_ROWS", 5000)
    vector_top_k: int = _int_env("DATADESK_VECTOR_TOP_K", 30)
    keyword_top_k: int = _int_env("DATADESK_KEYWORD_TOP_K", 30)
    rerank_top_k: int = _int_env("DATADESK_RERANK_TOP_K", 5)
    relevance_threshold: float = _float_env("DATADESK_RELEVANCE_THRESHOLD", 0.12)
    max_context_chars: int = _int_env("DATADESK_MAX_CONTEXT_CHARS", 16000)
    cache_ttl_seconds: int = _int_env("DATADESK_CACHE_TTL_SECONDS", 600)
    indexing_ttl_seconds: int = _int_env("DATADESK_INDEXING_TTL_SECONDS", 15)
    ai_health_ttl_seconds: int = _int_env("DATADESK_AI_HEALTH_TTL_SECONDS", 20)
    memory_history_length: int = _int_env("DATADESK_MEMORY_HISTORY_LENGTH", 8)
    max_upload_mb: int = _int_env("DATADESK_MAX_UPLOAD_MB", 50)
    query_rate_limit: int = _int_env("DATADESK_QUERY_RATE_LIMIT", 60)
    upload_rate_limit: int = _int_env("DATADESK_UPLOAD_RATE_LIMIT", 20)
    analytics_max_rows: int = _int_env("DATADESK_ANALYTICS_MAX_ROWS", 200)
    analytics_confidence_threshold: float = _float_env(
        "DATADESK_ANALYTICS_CONFIDENCE_THRESHOLD",
        0.75,
    )
    log_level: str = os.getenv("DATADESK_LOG_LEVEL", "INFO").upper()
    enable_reranker: bool = os.getenv("DATADESK_ENABLE_RERANKER", "1").lower() in {
        "1",
        "true",
        "yes",
    }
    enable_analytics_visualizations: bool = os.getenv(
        "DATADESK_ANALYTICS_ENABLE_VISUALIZATIONS",
        "1",
    ).lower() in {"1", "true", "yes"}

    @property
    def supported_extensions(self):
        return {".csv", ".pdf", ".txt", ".md", ".xlsx", ".json"}

    def ensure_directories(self):
        self.document_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_layer_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_path.mkdir(parents=True, exist_ok=True)
        self.index_state_path.parent.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()