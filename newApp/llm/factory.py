import os
import re
import logging
from typing import Optional, Any, Dict

from newApp.llm.base import BaseLLM
from newApp.llm.local import LocalLLM
from newApp.llm.openai import OpenAILLM


logger = logging.getLogger("llm_factory")

_LLM: Optional[BaseLLM] = None
_LLM_JSON: Optional[BaseLLM] = None


XSS_PATTERNS = [
    r"<\s*script",
    r"<\s*/\s*script",
    r"on\w+\s*=",
    r"javascript\s*:",
    r"<\s*img",
    r"<\s*iframe",
    r"<\s*svg",
    r"data\s*:\s*text\/html",
]


def _is_xss(text: str) -> bool:
    if not text:
        return False
    t = str(text).lower()
    return any(re.search(p, t, flags=re.I) for p in XSS_PATTERNS)


def _safe_int(x, default):
    try:
        return int(x)
    except Exception:
        return default


def _safe_float(x, default):
    try:
        return float(x)
    except Exception:
        return default


def _safe_path(p: str) -> str:
    if not p or _is_xss(p):
        return ""
    return os.path.normpath(p)


def _normalize_prompt(prompt: Any) -> str:
    if isinstance(prompt, (dict, list)):
        try:
            import json
            return json.dumps(prompt, ensure_ascii=False)
        except Exception:
            return ""
    return str(prompt or "")


def _safe_model_name(model: str) -> str:
    if not model or _is_xss(model):
        return ""
    return re.sub(r"[^\w\-\.\:]", "", model)


def _safe_api_key(key: str) -> str:
    if not key or _is_xss(key):
        return ""
    return key.strip()


def _init_llm() -> BaseLLM:
    provider = (os.getenv("LLM_PROVIDER") or "local").strip().lower()
    env = (os.getenv("APP_ENV") or "dev").strip().lower()

    use_openai = provider == "openai" or env == "prod"

    if use_openai:
        api_key = _safe_api_key(os.getenv("OPENAI_API_KEY") or "")
        model = _safe_model_name(os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

        if not api_key or not model:
            raise RuntimeError("Invalid OpenAI configuration")

        logger.info({
            "type": "llm_init",
            "provider": "openai",
            "model": model,
            "env": env,
        })

        return OpenAILLM(
            api_key=api_key,
            model=model,
        )

    model_path = _safe_path(os.getenv(
        "LOCAL_MODEL_PATH",
        "models/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    ))

    if not model_path or not os.path.exists(model_path):
        raise RuntimeError(f"Model not found: {model_path}")

    n_ctx = _safe_int(os.getenv("LLM_CTX", 4096), 4096)
    n_threads = _safe_int(os.getenv("LLM_THREADS", 8), 8)
    n_batch = _safe_int(os.getenv("LLM_BATCH", 512), 512)
    temperature = _safe_float(os.getenv("LLM_TEMPERATURE", 0.0), 0.0)
    top_p = _safe_float(os.getenv("LLM_TOP_P", 0.9), 0.9)
    repeat_penalty = _safe_float(os.getenv("LLM_REPEAT_PENALTY", 1.15), 1.15)

    logger.info({
        "type": "llm_init",
        "provider": "local",
        "model_path": model_path,
        "n_ctx": n_ctx,
        "n_threads": n_threads,
        "n_batch": n_batch,
        "env": env,
    })

    return LocalLLM(
        model_path=model_path,
        n_ctx=n_ctx,
        n_threads=n_threads,
        n_batch=n_batch,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        verbose=False,
    )


def get_llm() -> BaseLLM:
    global _LLM
    if _LLM is None:
        _LLM = _init_llm()
    return _LLM


class _JSONWrapper(BaseLLM):
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def invoke(self, prompt: Any, **kwargs) -> str:
        prompt_str = _normalize_prompt(prompt)
        if not prompt_str:
            return ""
        return self.llm.invoke(prompt_str, **kwargs)

    def chat(self, messages, **kwargs) -> str:
        return self.llm.chat(messages, **kwargs)

    def invoke_json(self, prompt: Any, default: Optional[Dict] = None, **kwargs) -> Dict:
        try:
            if hasattr(self.llm, "invoke_json"):
                return self.llm.invoke_json(prompt, default=default, **kwargs)

            raw = self.invoke(prompt, **kwargs)
            parsed = self.parse_json(raw)

            if isinstance(parsed, dict):
                return parsed

            return default or {}

        except Exception:
            return default or {}


def get_llm_json() -> BaseLLM:
    global _LLM_JSON

    if _LLM_JSON is None:
        _LLM_JSON = _JSONWrapper(get_llm())

    return _LLM_JSON