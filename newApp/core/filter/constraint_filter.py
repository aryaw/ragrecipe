from typing import List, Dict, Any, Optional

from newApp.config.ingredients import (
    normalize_text,
    match_terms,
    build_constraint_set,
    expand_terms,
    extract_methods,
)


def _safe_list(x):
    if not x:
        return []
    if isinstance(x, list):
        out = []
        for i in x:
            if isinstance(i, dict):
                val = i.get("text") or i.get("name") or i.get("item")
                if val:
                    out.append(str(val))
            else:
                out.append(str(i))
        return out
    if isinstance(x, dict):
        val = x.get("text") or x.get("name") or x.get("item")
        return [str(val)] if val else []
    return [str(x)]


def _build_tokens(r: Dict[str, Any]) -> List[str]:
    title = r.get("title") or ""
    desc = r.get("description") or ""
    ingredients = " ".join(_safe_list(r.get("ingredients")))
    steps = " ".join(_safe_list(r.get("steps")))

    text = f"{title} {desc} {ingredients} {steps}"
    return normalize_text(text)


def _cook_time_ok(r: Dict[str, Any], parsed: Dict[str, Any]) -> bool:
    max_time = parsed.get("max_cook_time")
    if not isinstance(max_time, int):
        return True

    try:
        t = int(r.get("cook_time") or 0)
    except Exception:
        return True

    if t <= 0:
        return True

    return t <= max_time


def _score(r: Dict[str, Any], parsed: Dict[str, Any], user_ctx: Dict[str, Any]) -> float:
    tokens = _build_tokens(r)

    base = float(
        r.get("_score")
        or r.get("score")
        or r.get("similarity")
        or 0.0
    )

    constraints = build_constraint_set(user_ctx, parsed)

    if match_terms(tokens, constraints.get("hard")):
        return -1e9

    penalty = 0.0

    if match_terms(tokens, constraints.get("soft")):
        penalty += 1.0

    if parsed.get("gluten_free"):
        if match_terms(tokens, expand_terms(["gluten"])):
            penalty += 2.0

    if parsed.get("low_sugar"):
        if match_terms(tokens, expand_terms(["sugar"])):
            penalty += 1.5

    if parsed.get("exclude_methods"):
        methods = extract_methods(" ".join(tokens))
        if any(m in methods for m in parsed.get("exclude_methods")):
            penalty += 1.5

    if not _cook_time_ok(r, parsed):
        penalty += 1.0

    prefer = expand_terms(parsed.get("prefer_ingredients") or [])
    boost = 0.0
    if prefer and match_terms(tokens, prefer):
        boost += 1.5

    return base + boost - penalty


def _rank(
    data: List[Dict[str, Any]],
    parsed: Dict[str, Any],
    user_ctx: Dict[str, Any]
) -> List[Dict[str, Any]]:
    out = []

    for r in data:
        if not isinstance(r, dict):
            continue

        s = _score(r, parsed, user_ctx)

        if s <= -1e8:
            continue

        r2 = dict(r)
        r2["_filter_score"] = s
        out.append(r2)

    if not out:
        return data[:30]

    out.sort(key=lambda x: x["_filter_score"], reverse=True)
    return out


def _relax(parsed: Dict[str, Any], level: int) -> Dict[str, Any]:
    p = dict(parsed or {})

    if level == 1:
        p["avoid_ingredients"] = []

    elif level == 2:
        p["exclude_ingredients"] = p.get("exclude_ingredients", [])[:3]

    elif level == 3:
        p["exclude_ingredients"] = []
        p["exclude_methods"] = []

    elif level >= 4:
        p["exclude_ingredients"] = []
        p["avoid_ingredients"] = []
        p["exclude_methods"] = []
        p["gluten_free"] = False
        p["low_sugar"] = False
        p["max_cook_time"] = None

    return p


def filter_recipes(
    recipes: List[Dict[str, Any]],
    parsed: Dict[str, Any],
    user_ctx: Optional[Dict[str, Any]] = None,
    top_k: int = 30
) -> List[Dict[str, Any]]:
    if not recipes:
        return []

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    best: List[Dict[str, Any]] = []

    for lvl in range(5):
        relaxed = _relax(parsed, lvl)

        ranked = _rank(recipes, relaxed, user_ctx)

        if len(ranked) >= top_k:
            best = ranked
            break

        if ranked:
            best = ranked

    if not best:
        return recipes[:max(top_k, 20)]

    seen = set()
    out = []

    for r in best:
        rid = r.get("id")
        if rid and rid not in seen:
            seen.add(rid)
            out.append(r)

    return out[:max(top_k, 20)]