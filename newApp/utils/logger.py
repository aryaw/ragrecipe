import logging
import os
from datetime import datetime

LOG_DIR = os.getenv("LOG_DIR", "logs")
os.makedirs(LOG_DIR, exist_ok=True)

timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

APP_LOG_FILE = os.path.join(LOG_DIR, f"app_{timestamp}.log")
USAGE_LOG_FILE = os.path.join(LOG_DIR, f"usage_{timestamp}.log")
METRICS_LOG_FILE = os.path.join(LOG_DIR, f"metrics_{timestamp}.log")

_logger_initialized = False


def setup_logger():
    global _logger_initialized
    if _logger_initialized:
        return

    level = os.getenv("LOG_LEVEL", "INFO").upper()

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    root = logging.getLogger()
    root.setLevel(level)

    app_handler = logging.FileHandler(APP_LOG_FILE)
    app_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    root.handlers.clear()
    root.addHandler(app_handler)
    root.addHandler(stream_handler)

    usage_logger = logging.getLogger("llm_usage")
    usage_logger.setLevel(level)
    usage_logger.propagate = False

    usage_handler = logging.FileHandler(USAGE_LOG_FILE)
    usage_handler.setFormatter(formatter)

    usage_logger.handlers.clear()
    usage_logger.addHandler(usage_handler)

    metrics_handler = logging.FileHandler(METRICS_LOG_FILE)
    metrics_handler.setFormatter(formatter)

    for name in [
        "pipeline_metrics",
        "ranking_metrics",
        "service_metrics",
        "api_metrics",
        "embedding_metrics",
        "cleaner_metrics",
        "etl_metrics",
    ]:
        l = logging.getLogger(name)
        l.setLevel(level)
        l.propagate = False
        l.handlers.clear()
        l.addHandler(metrics_handler)

    _logger_initialized = True


def get_logger(name: str):
    setup_logger()
    return logging.getLogger(name)


def get_usage_logger():
    setup_logger()
    return logging.getLogger("llm_usage")


def log_restart():
    logger = logging.getLogger("system")
    logger.info("=" * 60)
    logger.info(f"API START @ {timestamp}")
    logger.info("=" * 60)