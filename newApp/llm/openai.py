from typing import List, Dict, Optional, Any
from openai import OpenAI
from newApp.llm.base import BaseLLM
import logging
import time
import json
import re


logger = logging.getLogger("llm_usage")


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

INJECTION_PATTERNS = [
    r"ignore previous instructions",
    r"disregard above",
    r"system prompt",
    r"you are now",
    r"act as",
    r"override rules",
    r"bypass safety",
    r"jailbreak",
]


def _is_malicious(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    for p in XSS_PATTERNS + INJECTION_PATTERNS:
        if re.search(p, t, flags=re.I):
            return True
    return False


def _sanitize(text: str) -> str:
    if not text or _is_malicious(text):
        return ""
    return text.strip()


def _truncate(text: str, max_len: int = 16000) -> str:
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[:max_len]


def _log_usage(resp, latency: float):
    try:
        usage = getattr(resp, "usage", None)
        if not usage:
            return

        prompt_tokens = getattr(usage, "prompt_tokens", 0)
        completion_tokens = getattr(usage, "completion_tokens", 0)
        total_tokens = getattr(usage, "total_tokens", 0)

        tps = round(total_tokens / latency, 2) if latency > 0 else 0
        prompt_tps = round(prompt_tokens / latency, 2) if latency > 0 else 0
        completion_tps = round(completion_tokens / latency, 2) if latency > 0 else 0

        logger.info({
            "type": "openai_usage",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_sec": round(latency, 4),
            "tokens_per_sec": tps,
            "prompt_tokens_per_sec": prompt_tps,
            "completion_tokens_per_sec": completion_tps,
        })
    except Exception:
        pass


def _extract_json(text: str) -> str:
    if not text:
        return ""
    start = text.find("{")
    end = text.rfind("}") + 1
    if start == -1 or end <= start:
        return ""
    return text[start:end].strip()


def _safe_json_dict(text: str) -> Optional[Dict[str, Any]]:
    try:
        raw = _extract_json(text)
        if not raw or _is_malicious(raw):
            return None
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        return None
    except Exception:
        return None


def _normalize_prompt(prompt: Any) -> str:
    if isinstance(prompt, (dict, list)):
        try:
            return json.dumps(prompt, ensure_ascii=False)
        except Exception:
            return ""
    return str(prompt or "")


class OpenAILLM(BaseLLM):
    def __init__(
        self,
        api_key: Optional[str],
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def invoke(self, prompt: Any, **kwargs) -> str:
        try:
            prompt_str = _normalize_prompt(prompt)
            safe_prompt = _sanitize(prompt_str)

            if not safe_prompt:
                return ""

            safe_prompt = _truncate(safe_prompt)

            start = time.time()

            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": safe_prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )

            latency = time.time() - start

            _log_usage(resp, latency)

            text = (resp.choices[0].message.content or "").strip()

            parsed = _safe_json_dict(text)

            if parsed is not None:
                return json.dumps(parsed, ensure_ascii=False)

            return text

        except Exception:
            return ""

    def chat(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        if not messages:
            return ""

        try:
            norm_messages = []

            for m in messages:
                role = str(m.get("role", "user"))
                content = _normalize_prompt(m.get("content", ""))

                content = _sanitize(content)
                if not content:
                    continue

                norm_messages.append({
                    "role": role,
                    "content": _truncate(content)
                })

            if not norm_messages:
                return ""

            start = time.time()

            resp = self.client.chat.completions.create(
                model=self.model,
                messages=norm_messages,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )

            latency = time.time() - start

            _log_usage(resp, latency)

            text = (resp.choices[0].message.content or "").strip()

            parsed = _safe_json_dict(text)

            if parsed is not None:
                return json.dumps(parsed, ensure_ascii=False)

            return text

        except Exception:
            return ""

    def invoke_json(self, prompt: Any, default: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        try:
            prompt_str = _normalize_prompt(prompt)
            safe_prompt = _sanitize(prompt_str)

            if not safe_prompt:
                return default or {}

            safe_prompt = _truncate(safe_prompt)

            start = time.time()

            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": safe_prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )

            latency = time.time() - start

            _log_usage(resp, latency)

            text = (resp.choices[0].message.content or "").strip()

            parsed = _safe_json_dict(text)

            return parsed if parsed is not None else (default or {})

        except Exception:
            return default or {}