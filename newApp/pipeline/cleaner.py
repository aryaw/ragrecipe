import re
import json
import logging
from typing import List, Any, Dict, Optional

from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    match_terms,
    build_constraint_set,
    MULTI_MAP,
    METHOD_SYNONYM,
    STOPWORDS,
    UNITS,
    XSS_PATTERNS,
    NOISE_PATTERNS,
)

logger = logging.getLogger("cleaner_metrics")


def _is_xss(text: Any) -> bool:
    if not text:
        return False
    t = str(text).lower()
    for p in XSS_PATTERNS:
        if re.search(p, t, flags=re.I):
            return True
    return False


def _is_noise(text: str) -> bool:
    if not text:
        return True
    t = text.strip()
    if len(t) < 3:
        return True
    for p in NOISE_PATTERNS:
        if re.match(p, t):
            return True
    return False


def _normalize_fraction(text: str) -> str:
    def repl(m):
        try:
            return str(round(float(m.group(1)) / float(m.group(2)), 3))
        except Exception:
            return m.group(0)
    return re.sub(r"\b(\d+)\s*/\s*(\d+)\b", repl, text)


def _clean(text: Any) -> str:
    if not text:
        return ""
    text = str(text)
    text = re.sub(r"<script.*?>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style.*?>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"[^\w\s/\.]", " ", text, flags=re.UNICODE)
    text = _normalize_fraction(text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def _tokenize(text: str) -> List[str]:
    tokens = []
    for t in text.split():
        if not t:
            continue
        if t in STOPWORDS:
            continue
        if t in UNITS:
            continue
        tokens.append(normalize_token(t))
    return tokens


def _extract_methods(text: str) -> List[str]:
    found = set()
    for k, vocab in METHOD_SYNONYM.items():
        for v in vocab:
            if v in text:
                found.add(k)
                break
    return list(found)


def _parse_qty_unit(text: str):
    tokens = text.split()
    qty = None
    unit = None

    if tokens and re.match(r"^\d+(\.\d+)?$", tokens[0]):
        qty = float(tokens[0])
        tokens = tokens[1:]

    if tokens:
        candidate = tokens[0]
        if candidate in UNITS:
            unit = candidate
            tokens = tokens[1:]

    item = " ".join(tokens).strip()
    return qty, unit, item


def _safe_extract(x: Any) -> str:
    if isinstance(x, dict):
        return str(x.get("item") or x.get("raw") or x.get("text") or "")
    return str(x)


def _normalize_items_from_text(text: str) -> List[str]:
    tokens = normalize_text(text)
    out = []
    seen = set()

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


def parse_ingredients(raw: Any) -> List[Dict[str, Any]]:
    if not raw:
        return []

    result = []
    parts = raw if isinstance(raw, list) else re.split(r",|\n|;|\|", str(raw))

    for p in parts:
        p = _safe_extract(p)

        if not p:
            continue

        if "v_page_element_ingredient_item" in str(p):
            continue

        if _is_xss(p):
            continue

        try:
            if p.strip().startswith("{"):
                parsed = json.loads(p.replace("'", '"'))
                p = parsed.get("item") or parsed.get("raw") or p
        except Exception:
            pass

        t = _clean(p)

        if not t or _is_noise(t):
            continue

        qty, unit, item = _parse_qty_unit(t)

        if not item or _is_noise(item):
            continue

        if item == "v_page_element_ingredient_item":
            continue

        result.append({
            "raw": t,
            "qty": qty,
            "unit": unit,
            "item": item
        })

    return result


def parse_steps(raw: Any) -> List[str]:
    if not raw:
        return []

    arr = raw if isinstance(raw, list) else re.split(r"\n|\.|\d+\.", str(raw))

    steps = []

    for s in arr:
        text = _safe_extract(s)

        if not text:
            continue

        if _is_xss(text):
            continue

        t = _clean(text)

        if not t or _is_noise(t):
            continue

        if "http" in t or "image" in t:
            continue

        if len(t.split()) < 3:
            continue

        steps.append(t)

    return steps


def enrich_ingredients_if_empty(
    ingredients: List[Dict[str, Any]],
    steps: List[str]
) -> List[Dict[str, Any]]:
    if ingredients:
        return ingredients

    combined = " ".join(steps)
    tokens = _normalize_items_from_text(combined)

    enriched = []
    for t in tokens:
        enriched.append({
            "raw": t,
            "qty": None,
            "unit": None,
            "item": t
        })

    return enriched


def build_semantic_text(
    title: Any,
    description: Any,
    ingredients: List[Dict[str, Any]],
    steps: List[str]
) -> str:
    title = _clean(title)
    description = _clean(description)
    ing = " ".join(i.get("item", "") for i in ingredients if i.get("item"))
    stp = " ".join(steps)
    text = f"{title} {description} {ing} {stp}"
    return _clean(text)


def extract_semantic_features(
    ingredients: List[Dict[str, Any]],
    steps: List[str],
    user_ctx: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    combined = " ".join([i.get("item", "") for i in ingredients] + steps)
    combined = _clean(combined)

    tokens = _tokenize(combined)
    canonical_tokens = [normalize_token(t) for t in tokens]

    methods = _extract_methods(combined)

    ctx = user_ctx or {}
    constraints = build_constraint_set(ctx, {})

    flags = {
        "has_forbidden": match_terms(canonical_tokens, constraints.get("hard")),
        "has_avoid": match_terms(canonical_tokens, constraints.get("soft")),
        "high_protein": any(x in canonical_tokens for x in ["chicken", "beef", "egg"]),
        "gluten_free": not match_terms(canonical_tokens, expand_terms(MULTI_MAP.get("gluten", [])))
    }

    return {
        "tokens": canonical_tokens,
        "methods": methods,
        "flags": flags
    }


def ensure_nutrition(recipe: Dict[str, Any]) -> Dict[str, Any]:
    nutrition = recipe.get("nutrition") or {}

    cleaned = {}
    for k, v in nutrition.items():
        if v is None:
            continue
        if isinstance(v, (int, float)) and v == 0:
            continue
        cleaned[k] = v

    if not cleaned:
        recipe["nutrition"] = {}
        return recipe

    recipe["nutrition"] = cleaned
    return recipe


def validate_semantic_quality(
    semantic_text: str,
    title: Any,
    description: Any
) -> bool:
    if not semantic_text:
        return False

    if len(semantic_text.split()) < 5:
        return False

    if not title or len(str(title).strip()) < 3:
        return False

    if not description or len(str(description).strip()) < 3:
        return False

    return True