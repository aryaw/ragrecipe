from typing import List, Dict, Any, Optional
import logging

from newApp.infra.db.pg import search_similar
from newApp.infra.embeddings.embedder import embed_query
from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    match_terms,
    build_constraint_set,
    detect_categories,
)

logger = logging.getLogger("retriever_metrics")


def _normalize_items(items: List[Any]) -> List[str]:
    out = []
    seen = set()
    for x in items or []:
        if isinstance(x, dict):
            x = x.get("text") or x.get("name") or x.get("item") or ""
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
        " ".join(_normalize_items(r.get("ingredients") or [])),
        " ".join(_normalize_items(r.get("steps") or []))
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


def _score_item(r: Dict[str, Any], parsed: Dict[str, Any], terms: Dict[str, set]) -> float:
    tokens = _doc_tokens(r)
    score = float(r.get("similarity") or 0.0) * 1.5

    if match_terms(tokens, terms["hard"]):
        score -= 8.0
    if match_terms(tokens, terms["soft"]):
        score -= 1.0
    if match_terms(tokens, terms["prefer"]):
        score += 2.5
    if match_terms(tokens, terms["avoid"]):
        score -= 0.7

    categories = detect_categories(tokens)
    if "chicken" in categories:
        score += 0.6
    if "beef" in categories:
        score += 0.6

    if parsed.get("max_cook_time"):
        t = int(r.get("cook_time") or 0)
        max_t = int(parsed.get("max_cook_time"))
        if t > 0:
            if t <= max_t:
                score += 1.2
            elif t <= max_t * 1.5:
                score += 0.3
            else:
                score -= 0.5

    if parsed.get("high_protein"):
        p = float(r.get("protein") or 0)
        score += min(p / 12.0, 2.5)

    if parsed.get("gluten_free"):
        if match_terms(tokens, expand_terms(["gluten"])):
            score -= 2.0

    return score


def retrieve(
    query: str,
    parsed: Dict[str, Any],
    top_k: int = 20,
    user_ctx: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    if not query:
        return []

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    vec = embed_query(query, parsed=parsed, user_ctx=user_ctx)
    if not vec:
        return []

    dynamic_k = max(top_k * 6, 120)
    dynamic_k = min(dynamic_k, 800)

    rows = search_similar(vec=vec, parsed=parsed, top_k=dynamic_k, user_ctx=user_ctx) or []
    if not rows:
        rows = search_similar(vec=vec, parsed={}, top_k=min(dynamic_k * 2, 1000), user_ctx=user_ctx) or []

    if not rows:
        return []

    terms = _build_terms(parsed, user_ctx)

    candidates: List[Dict[str, Any]] = []
    for r in rows:
        if not isinstance(r, dict):
            continue
        ingredients = _normalize_items(r.get("ingredients_new") or r.get("ingredients"))
        item = {
            "id": r.get("id"),
            "title": (r.get("title") or "").strip(),
            "description": (r.get("description") or "").strip(),
            "ingredients": ingredients,
            "steps": _normalize_items(r.get("steps") or r.get("steps_new")),
            "cook_time": int(r.get("cook_time") or 0),
            "protein": float(r.get("protein") or 0),
            "calories": float(r.get("calories") or 0),
            "carbs": float(r.get("carbs") or 0),
            "fat": float(r.get("fat") or 0),
            "fibre": float(r.get("fibre") or 0),
            "similarity": float(r.get("similarity") or 0),
        }
        item["_score"] = _score_item(item, parsed, terms)
        candidates.append(item)

    if not candidates:
        return []

    candidates.sort(key=lambda x: x["_score"], reverse=True)

    seen = set()
    results = []
    for c in candidates:
        cid = c.get("id")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        results.append(c)

    return results[:max(top_k, 30)]