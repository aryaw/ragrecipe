from typing import List, Dict, Any, Optional
import time
import logging

from newApp.llm.factory import get_llm_json
from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    match_terms,
    build_constraint_set,
    detect_categories,
)

logger = logging.getLogger("ranking_metrics")


def _normalize_items(items: List[Any]) -> List[str]:
    out = []
    seen = set()

    for x in items or []:
        if isinstance(x, dict):
            x = x.get("text") or x.get("name") or x.get("item") or ""

        if not x:
            continue

        if "v_page_element_ingredient_item" in str(x):
            continue

        tokens = normalize_text(str(x))

        for t in tokens:
            canon = normalize_token(t)
            if canon and canon not in seen:
                seen.add(canon)
                out.append(canon)

    return out


def _doc_tokens(r: Dict[str, Any]) -> List[str]:
    text = " ".join([
        str(r.get("title") or ""),
        str(r.get("description") or ""),
        " ".join(_normalize_items(r.get("ingredients"))),
        " ".join(_normalize_items(r.get("steps")))
    ])
    return normalize_text(text)


def _build_terms(parsed: Dict[str, Any], user_ctx: Dict[str, Any]) -> Dict[str, set]:
    constraints = build_constraint_set(user_ctx or {}, parsed or {})

    prefer = set(parsed.get("prefer_ingredients") or [])
    prefer |= set(user_ctx.get("prefer_ingredients") or [])

    avoid = set(parsed.get("avoid_ingredients") or [])
    avoid |= set(user_ctx.get("avoid_ingredients") or [])

    return {
        "hard": constraints.get("hard", set()),
        "soft": constraints.get("soft", set()),
        "prefer": expand_terms(list(prefer)),
        "avoid": expand_terms(list(avoid)),
    }


def _has_real_nutrition(r: Dict[str, Any]) -> bool:
    keys = ["cook_time", "protein", "calories", "carbs", "fat", "fibre"]

    for k in keys:
        v = r.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return True

    return False


def _score(r: Dict[str, Any], parsed: Dict[str, Any], terms: Dict[str, set]) -> float:
    if not _has_real_nutrition(r):
        return -1e6

    tokens = _doc_tokens(r)

    base = float(r.get("similarity") or 0.0)
    score = base * 1.5

    if match_terms(tokens, terms["hard"]):
        return -1e6

    penalty = 0.0
    boost = 0.0

    if match_terms(tokens, terms["soft"]):
        penalty += 0.8

    if match_terms(tokens, terms["avoid"]):
        penalty += 0.6

    if match_terms(tokens, terms["prefer"]):
        boost += 2.5

    categories = detect_categories(tokens)

    if "chicken" in categories:
        boost += 0.6
    if "beef" in categories:
        boost += 0.6

    if parsed.get("max_cook_time"):
        try:
            t = r.get("cook_time")
            max_t = int(parsed.get("max_cook_time"))

            if isinstance(t, (int, float)) and t > 0:
                if t <= max_t:
                    boost += 1.3
                elif t <= max_t * 1.5:
                    boost += 0.4
                else:
                    penalty += 0.5
        except Exception:
            pass

    if parsed.get("high_protein"):
        try:
            p = float(r.get("protein") or 0)
            if p > 0:
                boost += min(p / 12.0, 2.5)
        except Exception:
            pass

    if parsed.get("gluten_free"):
        if match_terms(tokens, expand_terms(["gluten"])):
            penalty += 1.8

    return score + boost - penalty


def _llm_adjust(
    recipes: List[Dict[str, Any]],
    parsed: Dict[str, Any],
    user_ctx: Dict[str, Any]
) -> Dict[int, float]:
    if not recipes:
        return {}

    try:
        llm = get_llm_json()

        payload = {
            "task": "rerank_multilingual_v6",
            "constraints": parsed,
            "context": user_ctx,
            "rules": [
                "respect allergies strictly",
                "avoid forbidden ingredients",
                "prefer user preferences",
                "avoid over filtering",
                "preserve diversity"
            ],
            "recipes": []
        }

        for r in recipes:
            rid = r.get("id")
            if rid is None:
                continue

            payload["recipes"].append({
                "id": rid,
                "text": " ".join(_doc_tokens(r))
            })

        data = llm.invoke_json(payload, default={})
        scores = data.get("scores") or []

        out = {}

        for s in scores:
            try:
                rid = int(s.get("id"))
                val = float(s.get("score"))
                out[rid] = val
            except Exception:
                continue

        return out

    except Exception:
        return {}


def _dedup(arr: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []

    for r in arr:
        rid = r.get("id")
        if not rid:
            continue
        if rid in seen:
            continue

        seen.add(rid)
        out.append(r)

    return out


def _clean_recipe(r: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(r, dict):
        return {}

    r.pop("v_page_element_ingredient_item", None)

    ingredients = r.get("ingredients")

    if isinstance(ingredients, list):
        cleaned = []
        for i in ingredients:
            if not i:
                continue
            if "v_page_element_ingredient_item" in str(i):
                continue
            cleaned.append(i)
        r["ingredients"] = cleaned

    return r


def rank(
    recipes: List[Dict[str, Any]],
    parsed: Dict[str, Any],
    user_ctx: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    start = time.time()

    if not recipes:
        return {"results": [], "metrics": {}}

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    terms = _build_terms(parsed, user_ctx)

    scored = []

    for r in recipes:
        if not isinstance(r, dict):
            continue

        r = _clean_recipe(r)

        s = _score(r, parsed, terms)

        if s <= -1e5:
            continue

        r2 = dict(r)
        r2["score"] = round(s, 4)
        scored.append(r2)

    scored = _dedup(scored)

    if not scored:
        return {"results": [], "metrics": {"fallback": True}}

    scored.sort(key=lambda x: x["score"], reverse=True)

    top_slice = scored[:30]
    llm_scores = _llm_adjust(top_slice, parsed, user_ctx)

    for r in scored:
        rid = r.get("id")
        if rid in llm_scores:
            r["score"] += llm_scores[rid]

    scored.sort(key=lambda x: x["score"], reverse=True)

    logger.info({
        "type": "ranking_metrics",
        "input": len(recipes),
        "output": len(scored),
        "top_score": scored[0]["score"],
        "time_sec": round(time.time() - start, 4),
    })

    return {
        "results": scored,
        "metrics": {
            "count": len(scored),
            "top_score": scored[0]["score"]
        }
    }