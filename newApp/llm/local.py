from typing import Optional, List, Dict, Any
import re
import logging
import time
import json
from langchain_community.llms import LlamaCpp
from newApp.llm.base import BaseLLM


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

PROMPT_INJECTION_PATTERNS = [
    r"ignore previous instructions",
    r"disregard above",
    r"system prompt",
    r"you are now",
    r"act as",
    r"override rules",
    r"bypass safety",
    r"jailbreak",
]


def _is_xss(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    return any(re.search(p, t, flags=re.I) for p in XSS_PATTERNS)


def _is_injection(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    return any(re.search(p, t, flags=re.I) for p in PROMPT_INJECTION_PATTERNS)


def _sanitize_input(text: str) -> str:
    if not text:
        return ""
    if _is_xss(text) or _is_injection(text):
        return ""
    return text.strip()


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


def _log_usage(prompt: str, output: str, latency: float):
    try:
        in_tokens = _estimate_tokens(prompt)
        out_tokens = _estimate_tokens(output)
        total = in_tokens + out_tokens

        tps = round(total / latency, 2) if latency > 0 else 0
        prompt_tps = round(in_tokens / latency, 2) if latency > 0 else 0
        completion_tps = round(out_tokens / latency, 2) if latency > 0 else 0

        logger.info({
            "type": "local_llm_usage",
            "prompt_tokens_est": in_tokens,
            "completion_tokens_est": out_tokens,
            "total_tokens_est": total,
            "latency_sec": round(latency, 4),
            "tokens_per_sec": tps,
            "prompt_tokens_per_sec": prompt_tps,
            "completion_tokens_per_sec": completion_tps,
        })
    except Exception:
        pass


class LocalLLM(BaseLLM):
    def __init__(
        self,
        model_path: str,
        n_ctx: int = 4096,
        n_threads: int = 8,
        n_batch: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repeat_penalty: float = 1.15,
        verbose: bool = False,
    ):
        self.llm = LlamaCpp(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            verbose=verbose,
        )

    def _extract_json(self, text: str) -> str:
        if not text:
            return ""
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end <= start:
            return ""
        return text[start:end].strip()

    def _safe_json(self, text: str) -> Optional[Dict[str, Any]]:
        try:
            raw = self._extract_json(text)
            if not raw:
                return None
            if _is_xss(raw) or _is_injection(raw):
                return None
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
            return None
        except Exception:
            return None

    def _normalize_prompt(self, prompt: Any) -> str:
        if isinstance(prompt, (dict, list)):
            try:
                return json.dumps(prompt, ensure_ascii=False)
            except Exception:
                return ""
        return str(prompt)

    def _truncate_prompt(self, text: str, max_len: int = 12000) -> str:
        if not text:
            return ""
        if len(text) <= max_len:
            return text
        return text[:max_len]

    def invoke(self, prompt: Any, **kwargs) -> str:
        try:
            prompt_str = self._normalize_prompt(prompt)
            safe_prompt = _sanitize_input(prompt_str)

            if not safe_prompt:
                return ""

            safe_prompt = self._truncate_prompt(safe_prompt)

            start = time.time()

            out = self.llm.invoke(safe_prompt)
            text = (out or "").strip()

            latency = time.time() - start

            parsed = self._safe_json(text)

            final_output = json.dumps(parsed, ensure_ascii=False) if parsed else text

            _log_usage(safe_prompt, final_output, latency)

            return final_output

        except Exception:
            return ""

    def chat(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        if not messages:
            return ""

        safe_messages = []

        for m in messages:
            role = str(m.get("role", "user")).lower()
            content = self._normalize_prompt(m.get("content", ""))

            content = _sanitize_input(content)
            if not content:
                continue

            safe_messages.append(f"[{role}] {content}")

        if not safe_messages:
            return ""

        prompt = "\n".join(safe_messages)

        return self.invoke(prompt, **kwargs)

    def invoke_json(self, prompt: Any, default: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        try:
            prompt_str = self._normalize_prompt(prompt)
            safe_prompt = _sanitize_input(prompt_str)

            if not safe_prompt:
                return default or {}

            safe_prompt = self._truncate_prompt(safe_prompt)

            start = time.time()

            out = self.llm.invoke(safe_prompt)
            text = (out or "").strip()

            latency = time.time() - start

            parsed = self._safe_json(text)

            final_output = json.dumps(parsed, ensure_ascii=False) if parsed else text

            _log_usage(safe_prompt, final_output, latency)

            return parsed if parsed is not None else (default or {})

        except Exception:
            return default or {}