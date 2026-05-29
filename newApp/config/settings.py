import os
from dotenv import load_dotenv

load_dotenv()


def _int(x, default):
    try:
        return int(x)
    except Exception:
        return default


def _float(x, default):
    try:
        return float(x)
    except Exception:
        return default


def _str(x, default=""):
    if x is None:
        return default
    return str(x).strip()


def _bool(x, default=False):
    if x is None:
        return default
    return str(x).lower() in {"1", "true", "yes", "y"}


def _resolve_path(p: str, fallback: str) -> str:
    p = _str(p, fallback)
    return os.path.abspath(p)


MYSQL_CONFIG = {
    "host": _str(os.getenv("MYSQL_HOST")),
    "port": _int(os.getenv("MYSQL_PORT"), 3306),
    "user": _str(os.getenv("MYSQL_USER")),
    "password": _str(os.getenv("MYSQL_PASS")),
    "database": _str(os.getenv("MYSQL_DB")),
    "connect_timeout": _int(os.getenv("MYSQL_CONNECT_TIMEOUT"), 10),
    "read_timeout": _int(os.getenv("MYSQL_READ_TIMEOUT"), 30),
    "write_timeout": _int(os.getenv("MYSQL_WRITE_TIMEOUT"), 30),
    "autocommit": _bool(os.getenv("MYSQL_AUTOCOMMIT"), True),
}


PG_CONFIG = {
    "host": _str(os.getenv("PG_HOST")),
    "port": _int(os.getenv("PG_PORT"), 5432),
    "user": _str(os.getenv("PG_USER")),
    "password": _str(os.getenv("PG_PASS")),
    "dbname": _str(os.getenv("PG_DB")),
    "connect_timeout": _int(os.getenv("PG_CONNECT_TIMEOUT"), 10),
    "statement_timeout": _int(os.getenv("PG_STATEMENT_TIMEOUT"), 60000),
    "application_name": _str(os.getenv("PG_APP_NAME"), "rag_pipeline"),
}


SSH_CONFIG = {
    "host": _str(os.getenv("SSH_HOST")),
    "port": _int(os.getenv("SSH_PORT"), 22),
    "user": _str(os.getenv("SSH_USER")),
    "password": _str(os.getenv("SSH_PASS")),
    "enabled": _bool(os.getenv("SSH_ENABLED"), False),
    "remote_bind_host": _str(os.getenv("SSH_REMOTE_BIND_HOST"), "127.0.0.1"),
    "remote_bind_port": _int(os.getenv("SSH_REMOTE_BIND_PORT"), 3306),
    "local_bind_host": _str(os.getenv("SSH_LOCAL_BIND_HOST"), "127.0.0.1"),
    "local_bind_port": _int(os.getenv("SSH_LOCAL_BIND_PORT"), 0),
}


LLM_CONFIG = {
    "provider": _str(os.getenv("LLM_PROVIDER"), "local"),
    "openai_api_key": _str(os.getenv("OPENAI_API_KEY")),
    "openai_model": _str(os.getenv("OPENAI_MODEL"), "gpt-4o-mini"),
    "local_model_path": _resolve_path(
        os.getenv("LOCAL_MODEL_PATH"),
        "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    ),
    "timeout_sec": _int(os.getenv("LLM_TIMEOUT"), 30),
    "max_tokens": _int(os.getenv("LLM_MAX_TOKENS"), 512),
    "temperature": _float(os.getenv("LLM_TEMPERATURE"), 0.2),
}


HF_HOME = _resolve_path(os.getenv("HF_HOME"), "./models/hf")
HF_CACHE = _resolve_path(os.getenv("TRANSFORMERS_CACHE"), os.path.join(HF_HOME, "hub"))

os.environ["HF_HOME"] = HF_HOME
os.environ["TRANSFORMERS_CACHE"] = HF_CACHE


EMBEDDING_CONFIG = {
    "mode": _str(os.getenv("EMBEDDING_MODE"), "prod"),
    "model": _str(os.getenv("EMBEDDING_MODEL"), "BAAI/bge-m3"),
    "dim": _int(os.getenv("EMBEDDING_DIM"), 1024),
    "batch_size": _int(os.getenv("EMBEDDING_BATCH_SIZE"), 32),
    "normalize": _bool(os.getenv("EMBEDDING_NORMALIZE"), True),
    "hf_home": HF_HOME,
    "hf_cache": HF_CACHE,
    "device": _str(os.getenv("EMBEDDING_DEVICE"), "cpu"),
    "max_length": _int(os.getenv("EMBEDDING_MAX_LENGTH"), 8192),
    "query_instruction": _str(os.getenv("EMBEDDING_QUERY_PREFIX"), ""),
    "doc_instruction": _str(os.getenv("EMBEDDING_DOC_PREFIX"), ""),
}


PIPELINE_CONFIG = {
    "batch_size": _int(os.getenv("ETL_BATCH_SIZE"), 200),
    "max_retries": _int(os.getenv("ETL_MAX_RETRIES"), 3),
    "retry_delay_sec": _int(os.getenv("ETL_RETRY_DELAY"), 2),
    "log_per_row": _bool(os.getenv("ETL_LOG_PER_ROW"), False),
    "anti_empty": _bool(os.getenv("ANTI_EMPTY_GUARANTEE"), True),
    "dynamic_filter": _bool(os.getenv("PIPELINE_DYNAMIC_FILTER"), True),
    "min_results": _int(os.getenv("PIPELINE_MIN_RESULTS"), 10),
    "max_expand": _int(os.getenv("PIPELINE_MAX_EXPAND"), 5),
}


SEARCH_CONFIG = {
    "default_top_k": _int(os.getenv("SEARCH_TOP_K"), 10),
    "max_top_k": _int(os.getenv("SEARCH_MAX_TOP_K"), 50),
    "adaptive_multiplier": _float(os.getenv("SEARCH_ADAPTIVE_MULTIPLIER"), 10.0),
    "max_candidates": _int(os.getenv("SEARCH_MAX_CANDIDATES"), 500),
    "retrieval_mode": _str(os.getenv("RETRIEVAL"), "HYBRID"),
    "topk_k": _int(os.getenv("TOPK_K"), 50),
    "mmr_k": _int(os.getenv("MMR_K"), 50),
    "hybrid_alpha": _float(os.getenv("SEARCH_HYBRID_ALPHA"), 0.7),
    "min_similarity": _float(os.getenv("SEARCH_MIN_SIM"), 0.2),
}