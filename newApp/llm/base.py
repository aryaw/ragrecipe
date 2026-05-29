from typing import List, Dict, Any, Optional
import json


class BaseLLM:
    def invoke(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    def chat(self, messages: List[Dict[str, Any]], **kwargs) -> str:
        raise NotImplementedError

    def parse_json(self, text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None

        try:
            text = str(text).strip()

            start = text.find("{")
            end = text.rfind("}") + 1

            if start == -1 or end <= start:
                return None

            candidate = text[start:end]

            data = json.loads(candidate)

            if isinstance(data, dict):
                return data

            return None

        except Exception:
            return None

    def safe_invoke_json(self, prompt: str, default: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        try:
            raw = self.invoke(prompt, **kwargs)
            parsed = self.parse_json(raw)
            if parsed is not None:
                return parsed
            return default or {}
        except Exception:
            return default or {}

    def __call__(self, prompt: str, **kwargs) -> str:
        return self.invoke(prompt, **kwargs)