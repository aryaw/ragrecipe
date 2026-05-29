import re
from typing import Any, Dict, List, Optional

from newApp.config.ingredients import (
    normalize_text,
    expand_terms,
    match_terms,
    build_constraint_set,
)


XSS_PATTERNS = [
    r"<\s*script", r"<\s*/\s*script", r"on\w+\s*=",
    r"javascript\s*:", r"<\s*img", r"<\s*iframe",
    r"<\s*svg", r"data\s*:\s*text\/html",
]


def is_xss(text: Any) -> bool:
    if not text:
        return False
    t = str(text).lower()
    return any(re.search(p, t, flags=re.I) for p in XSS_PATTERNS)


def safe_str(x: Any, default: str = "") -> str:
    if x is None or is_xss(x):
        return default
    return str(x)


def safe_list(x: Any) -> List[Any]:
    if not x:
        return []
    if isinstance(x, list):
        out = []
        for i in x:
            if isinstance(i, dict):
                val = i.get("text") or i.get("name") or i.get("item")
                if val and not is_xss(val):
                    out.append(val)
            elif not is_xss(i):
                out.append(i)
        return out
    if isinstance(x, dict):
        val = x.get("text") or x.get("name") or x.get("item")
        return [val] if val and not is_xss(val) else []
    return [x] if not is_xss(x) else []


def _normalize_fraction(text: str) -> str:
    def repl(m):
        try:
            num = float(m.group(1))
            den = float(m.group(2))
            return str(round(num / den, 3))
        except Exception:
            return m.group(0)
    return re.sub(r"\b(\d+)\s*/\s*(\d+)\b", repl, text)


def _normalize(text: Any) -> str:
    text = safe_str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"[^\w\s/\.]", " ", text)
    text = _normalize_fraction(text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _build_tokens(r: Dict[str, Any]) -> List[str]:
    title = safe_str(r.get("title"))
    desc = safe_str(r.get("description"))

    ing = safe_list(r.get("ingredients"))
    steps = safe_list(r.get("steps"))

    text = " ".join([title, desc] + [str(x) for x in ing] + [str(x) for x in steps])
    text = _normalize(text)

    return normalize_text(text)


def _cook_time_valid(r: Dict[str, Any], parsed: Dict[str, Any]) -> bool:
    max_time = parsed.get("max_cook_time")

    if not isinstance(max_time, int):
        return True

    try:
        cook_time = int(r.get("cook_time") or 0)
    except Exception:
        return True

    if cook_time <= 0:
        return True

    return cook_time <= max_time


def _strict_block(tokens: List[str], parsed: Dict[str, Any], user_ctx: Dict[str, Any]) -> bool:
    constraints = build_constraint_set(user_ctx or {}, parsed or {})

    if match_terms(tokens, constraints.get("hard")):
        return True

    if parsed.get("gluten_free"):
        if match_terms(tokens, expand_terms(["gluten"])):
            return True

    return False


def _soft_penalty(tokens: List[str], parsed: Dict[str, Any], user_ctx: Dict[str, Any]) -> float:
    constraints = build_constraint_set(user_ctx or {}, parsed or {})

    penalty = 0.0

    if match_terms(tokens, constraints.get("soft")):
        penalty += 1.0

    if parsed.get("not_fried"):
        if match_terms(tokens, expand_terms(["fried"])):
            penalty += 1.5

    if parsed.get("low_oil"):
        if match_terms(tokens, expand_terms(["oil"])):
            penalty += 0.5

    return penalty


def is_valid_recipe(
    r: Dict[str, Any],
    parsed: Optional[Dict[str, Any]] = None,
    user_ctx: Optional[Dict[str, Any]] = None
) -> bool:
    if not isinstance(r, dict):
        return False

    title = r.get("title")
    if not title or is_xss(title):
        return False

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    tokens = _build_tokens(r)

    if not tokens or len(tokens) < 5:
        return False

    if not _cook_time_valid(r, parsed):
        return False

    if _strict_block(tokens, parsed, user_ctx):
        return False

    return True


def filter_valid_recipes(
    arr: List[Dict[str, Any]],
    parsed: Optional[Dict[str, Any]] = None,
    user_ctx: Optional[Dict[str, Any]] = None,
    top_k: int = 50
) -> List[Dict[str, Any]]:
    if not arr:
        return []

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    scored = []

    for r in arr:
        if not isinstance(r, dict):
            continue

        tokens = _build_tokens(r)
        if not tokens:
            continue

        if not _cook_time_valid(r, parsed):
            continue

        if _strict_block(tokens, parsed, user_ctx):
            continue

        penalty = _soft_penalty(tokens, parsed, user_ctx)

        r2 = dict(r)
        r2["_penalty"] = penalty
        scored.append(r2)

    if not scored:
        return arr[:max(top_k, 20)]

    scored.sort(key=lambda x: x["_penalty"])

    return scored[:top_k]


def validate_embedding(
    vec: Any,
    expected_dim: int,
    zero_threshold: float = 0.98
) -> Optional[List[float]]:
    if not vec or not isinstance(vec, list):
        return None

    if len(vec) != expected_dim:
        return None

    try:
        out = [float(x) for x in vec]
    except Exception:
        return None

    if any(x is None or x != x or abs(x) > 1e6 for x in out):
        return None

    zero_count = sum(1 for x in out if x == 0.0)
    if zero_count / len(out) >= zero_threshold:
        return None

    return out


def deduplicate_recipes(arr: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []

    for r in arr:
        if not isinstance(r, dict):
            continue

        title = _normalize(r.get("title"))
        key = title

        if not key or key in seen:
            continue

        seen.add(key)
        out.append(r)

    return out


def validate_pipeline_output(
    arr: List[Dict[str, Any]],
    parsed: Optional[Dict[str, Any]] = None,
    user_ctx: Optional[Dict[str, Any]] = None,
    min_results: int = 10
) -> List[Dict[str, Any]]:
    if not arr:
        return []

    arr = deduplicate_recipes(arr)

    filtered = filter_valid_recipes(
        arr,
        parsed,
        user_ctx,
        top_k=max(min_results * 2, 30)
    )

    if len(filtered) >= min_results:
        return filtered

    return arr[:max(min_results, 10)]