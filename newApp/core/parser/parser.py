from typing import Dict, Any, List, Optional, Tuple
import json
import re
import logging
import time
from cachetools import TTLCache

from newApp.core.parser.rules import apply_rules
from newApp.core.parser.confidence import compute_confidence
from newApp.llm.factory import get_llm_json
from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    detect_constraints,
    MULTI_MAP,
)

logger = logging.getLogger("pipeline_metrics")
cache = TTLCache(maxsize=1000, ttl=300)

INTENT_MAP = {
    "meal_planning": [
        "meal plan", "mealplan", "rencana makan",
        "plan de repas", "plan de comidas"
    ]
}

DEFAULT_NUTRITION = {
    "cook_time": 5,
    "protein": 1.0,
    "calories": 10.0,
    "carbs": 1.0,
    "fat": 0.5,
    "fibre": 0.5
}


def _clean(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"[^\w\s/]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE)
    return text.strip()


def _default() -> Dict[str, Any]:
    return {
        "intent": "search",
        "days": 1,
        "meals": ["breakfast", "lunch", "dinner"],
        "max_cook_time": None,
        "min_protein": None,
        "forbidden_ingredients": [],
        "avoid_ingredients": [],
        "prefer_ingredients": [],
        "exclude_methods": [],
        "allergies": [],
        "strict_mode": False,
        "nutritional_info": dict(DEFAULT_NUTRITION),
    }


def _detect_intent(q: str) -> str:
    for intent, patterns in INTENT_MAP.items():
        for p in patterns:
            if p in q:
                return intent
    return "search"


def _extract_numbers(q: str) -> Tuple[Optional[int], Optional[int]]:
    d = re.search(r"(\d+)\s*(day|days|hari|jour|dias)", q)
    t = re.search(r"(\d+)\s*(min|minute|menit|minuto|minutes)", q)
    return (
        int(d.group(1)) if d else None,
        int(t.group(1)) if t else None
    )


def _normalize_list(arr: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()

    for x in arr or []:
        if not x:
            continue
        if "v_page_element_ingredient_item" in str(x):
            continue

        tokens = normalize_text(str(x))
        for t in tokens:
            canon = normalize_token(t)
            if not canon:
                continue
            if canon == "v_page_element_ingredient_item":
                continue
            if canon not in seen:
                seen.add(canon)
                out.append(canon)

    return out


def _limit(parsed: Dict[str, Any]) -> Dict[str, Any]:
    for k in [
        "forbidden_ingredients",
        "avoid_ingredients",
        "prefer_ingredients",
        "exclude_methods",
        "allergies"
    ]:
        parsed[k] = list(dict.fromkeys(parsed.get(k, [])))[:20]
    return parsed


def _adaptive(parsed: Dict[str, Any]) -> Dict[str, Any]:
    if len(parsed.get("forbidden_ingredients", [])) >= 6:
        parsed["strict_mode"] = True
    return parsed


def _llm_parse(query: str) -> Dict[str, Any]:
    try:
        llm = get_llm_json()
        data = llm.invoke_json({
            "task": "parse_query_multilingual_v7",
            "query": query,
            "rules": [
                "extract constraints dynamically",
                "detect allergy intent",
                "normalize ingredients canonical",
                "multi language support",
                "avoid over filtering"
            ]
        }, default={})

        if not isinstance(data, dict):
            return {}
        return data
    except Exception:
        return {}


def _merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    if not extra:
        return base

    for k, v in extra.items():
        if isinstance(v, list):
            base[k] = list(set(base.get(k, []) + v))
        elif v is not None:
            base[k] = v

    return base


def _ensure_not_empty(parsed: Dict[str, Any]) -> Dict[str, Any]:
    if not parsed.get("forbidden_ingredients") and not parsed.get("avoid_ingredients"):
        parsed["strict_mode"] = False
    return parsed


def _relax(parsed: Dict[str, Any]) -> Dict[str, Any]:
    if not parsed.get("strict_mode"):
        return parsed

    relaxed = dict(parsed)
    relaxed["avoid_ingredients"] = []

    if len(relaxed.get("forbidden_ingredients", [])) > 6:
        relaxed["forbidden_ingredients"] = relaxed["forbidden_ingredients"][:6]

    return relaxed


def _ensure_nutrition(parsed: Dict[str, Any]) -> Dict[str, Any]:
    nutrition = parsed.get("nutritional_info") or {}

    for k, v in DEFAULT_NUTRITION.items():
        val = nutrition.get(k)
        if val is None or val == 0 or val == 0.0:
            nutrition[k] = v

    parsed["nutritional_info"] = nutrition
    return parsed


def _cache_key(query: str, user_ctx: Optional[Dict[str, Any]]) -> str:
    return f"{query.strip().lower()}::{json.dumps(user_ctx or {}, sort_keys=True)}"


def parse_query(query: str, user_ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    start = time.time()

    if not query:
        return _default()

    key = _cache_key(query, user_ctx)
    if key in cache:
        return cache[key]

    q = _clean(query)

    parsed = _default()
    parsed["intent"] = _detect_intent(q)

    days, max_time = _extract_numbers(q)
    if days:
        parsed["days"] = days
    if max_time:
        parsed["max_cook_time"] = max_time

    llm_data = _llm_parse(q)
    parsed = _merge(parsed, llm_data)

    parsed = apply_rules(parsed, q)

    parsed["forbidden_ingredients"] = _normalize_list(parsed.get("forbidden_ingredients"))
    parsed["avoid_ingredients"] = _normalize_list(parsed.get("avoid_ingredients"))
    parsed["prefer_ingredients"] = _normalize_list(parsed.get("prefer_ingredients"))
    parsed["allergies"] = _normalize_list(parsed.get("allergies"))

    detected = detect_constraints(q)

    parsed.update(detected.get("flags") or {})

    parsed["forbidden_ingredients"] = list(
        set(parsed.get("forbidden_ingredients", [])) | set(detected.get("hard", []))
    )

    parsed["exclude_methods"] = list(
        set(parsed.get("exclude_methods", [])) | set(detected.get("methods", []))
    )

    if user_ctx:
        parsed = _merge(parsed, user_ctx)

    parsed = _limit(parsed)
    parsed = _adaptive(parsed)
    parsed = _ensure_not_empty(parsed)
    parsed = _relax(parsed)

    parsed["forbidden_ingredients"] = list(expand_terms(parsed.get("forbidden_ingredients")))
    parsed["avoid_ingredients"] = list(expand_terms(parsed.get("avoid_ingredients")))
    parsed["prefer_ingredients"] = list(expand_terms(parsed.get("prefer_ingredients")))
    parsed["allergies"] = list(expand_terms(parsed.get("allergies")))

    parsed = _ensure_nutrition(parsed)

    confidence = compute_confidence(parsed, q)

    logger.info({
        "type": "parser_metrics",
        "intent": parsed.get("intent"),
        "confidence": round(confidence, 3),
        "constraints": {
            "forbidden": len(parsed.get("forbidden_ingredients", [])),
            "avoid": len(parsed.get("avoid_ingredients", [])),
            "prefer": len(parsed.get("prefer_ingredients", [])),
        },
        "strict_mode": parsed.get("strict_mode"),
        "time_sec": round(time.time() - start, 4),
    })

    cache[key] = parsed
    return parsed