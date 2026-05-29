from typing import Dict, Any, List, Optional
import html
import time
import logging

from newApp.core.parser.parser import parse_query
from newApp.core.retrieval.retriever import retrieve
from newApp.core.ranking.ranker import rank
from newApp.core.planner.planner import build_plan
from newApp.core.filter.constraint_filter import filter_recipes
from newApp.llm.factory import get_llm_json
from newApp.config.ingredients import expand_terms

logger = logging.getLogger("pipeline_metrics")


def _sanitize_text(x: Any) -> str:
    return html.escape(str(x or "")).strip()


def _sanitize_list(arr):
    if not arr:
        return []
    if isinstance(arr, list):
        out = []
        for x in arr:
            if isinstance(x, dict):
                val = x.get("text") or x.get("name") or x.get("item")
                if val:
                    out.append(html.escape(str(val)))
            else:
                out.append(html.escape(str(x)))
        return out
    return [html.escape(str(arr))]


def _sanitize(results):
    return [
        {
            **r,
            "title": _sanitize_text(r.get("title")),
            "description": _sanitize_text(r.get("description")),
            "ingredients": _sanitize_list(r.get("ingredients")),
            "steps": _sanitize_list(r.get("steps")),
        }
        for r in results if isinstance(r, dict)
    ]


def _llm_enrich_context(query: str) -> Dict[str, Any]:
    try:
        llm = get_llm_json()

        data = llm.invoke_json({
            "task": "extract_user_context_multilingual_v5",
            "query": query,
            "rules": [
                "extract allergies",
                "extract dietary constraints",
                "extract dislikes",
                "extract preferences",
                "normalize to canonical ingredients",
                "multilingual aware",
                "avoid over filtering"
            ],
            "output_format": {
                "allergies": ["str"],
                "exclude_ingredients": ["str"],
                "avoid_ingredients": ["str"],
                "prefer_ingredients": ["str"],
                "diet": ["str"],
                "health": ["str"]
            }
        }, default={})

        return data if isinstance(data, dict) else {}

    except Exception:
        return {}


def _normalize_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
    if not ctx:
        return {}

    out = dict(ctx)

    for k in [
        "allergies",
        "exclude_ingredients",
        "avoid_ingredients",
        "prefer_ingredients",
    ]:
        if k in out:
            out[k] = list(expand_terms(out.get(k)))

    return out


def _merge_ctx(parsed: Dict[str, Any], llm_ctx: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(parsed or {})

    for k in [
        "allergies",
        "exclude_ingredients",
        "avoid_ingredients",
        "prefer_ingredients",
        "diet",
        "health",
    ]:
        base = set(out.get(k) or [])
        extra = set(llm_ctx.get(k) or [])
        merged = list(base | extra)
        if merged:
            out[k] = merged

    return out


def _adaptive_k(parsed: Dict[str, Any], base_k: int, query: str) -> int:
    k = max(base_k * 5, 60)

    if parsed.get("allergies") or parsed.get("exclude_ingredients"):
        k = int(k * 1.3)

    if parsed.get("gluten_free") or parsed.get("low_sugar"):
        k = int(k * 1.2)

    if parsed.get("high_protein"):
        k = int(k * 1.2)

    if "meal" in (query or "").lower():
        k = int(k * 1.3)

    return int(min(max(k, 50), 500))


def _relax(parsed: Dict[str, Any], level: int) -> Dict[str, Any]:
    p = dict(parsed or {})

    if level == 1:
        p["avoid_ingredients"] = []

    elif level == 2:
        p["forbidden_ingredients"] = p.get("forbidden_ingredients", [])[:2]

    elif level == 3:
        p["forbidden_ingredients"] = []
        p["exclude_methods"] = []

    elif level == 4:
        p["forbidden_ingredients"] = []
        p["avoid_ingredients"] = []
        p["exclude_methods"] = []
        p["gluten_free"] = False
        p["low_sugar"] = False

    return p


def _llm_filter(results: List[Dict[str, Any]], parsed: Dict[str, Any], user_ctx: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not results:
        return []

    try:
        llm = get_llm_json()

        data = llm.invoke_json({
            "task": "constraint_filter_multilingual_v6",
            "constraints": parsed,
            "context": user_ctx,
            "recipes": [
                {
                    "id": r.get("id"),
                    "text": " ".join([
                        str(r.get("title") or ""),
                        str(r.get("description") or "")
                    ])
                }
                for r in results[:50]
            ],
            "output_format": {"valid_ids": ["int"]}
        }, default={})

        valid = set(data.get("valid_ids") or [])

        if not valid:
            return results

        filtered = [r for r in results if r.get("id") in valid]

        return filtered if filtered else results

    except Exception:
        return results


def _ensure(results, candidates, parsed, user_ctx, top_k):
    if results:
        return results

    if candidates:
        return candidates[:max(top_k, 20)]

    try:
        llm = get_llm_json()

        data = llm.invoke_json({
            "task": "generate_recipes_safe_v3",
            "constraints": parsed,
            "context": user_ctx,
            "n": top_k
        }, default={})

        return data.get("recipes", []) or []

    except Exception:
        return []


def run_query_pipeline(
    query: str,
    top_k: int = 10,
    user_ctx: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    start = time.time()

    if not query:
        return {
            "results": [],
            "plan": None,
            "parsed": {},
            "metrics": {"fallback": True}
        }

    base_ctx = _normalize_ctx(user_ctx or {})

    parsed = parse_query(query, user_ctx=base_ctx)
    parsed = _normalize_ctx(parsed)

    llm_ctx = _llm_enrich_context(query)
    llm_ctx = _normalize_ctx(llm_ctx)

    parsed = _merge_ctx(parsed, llm_ctx)
    user_ctx = _merge_ctx(base_ctx, llm_ctx)

    dynamic_k = _adaptive_k(parsed, top_k, query)

    candidates = retrieve(
        query=query,
        parsed=parsed,
        top_k=dynamic_k,
        user_ctx=user_ctx
    )

    if not candidates:
        candidates = retrieve(
            query=query,
            parsed={},
            top_k=dynamic_k,
            user_ctx=user_ctx
        )

    if not candidates:
        return {
            "results": [],
            "plan": None,
            "parsed": parsed,
            "metrics": {"fallback": True}
        }

    ranked = rank(candidates, parsed, user_ctx=user_ctx)
    results = ranked.get("results") if isinstance(ranked, dict) else ranked

    if not results:
        results = candidates

    base_results = results

    for level in range(5):
        relaxed = _relax(parsed, level)

        filtered = filter_recipes(
            base_results,
            parsed=relaxed,
            user_ctx=user_ctx,
            top_k=dynamic_k
        )

        if len(filtered) > 30:
            filtered = _llm_filter(filtered, relaxed, user_ctx)

        if len(filtered) >= top_k:
            results = filtered
            break

        if filtered:
            results = filtered

    results = _ensure(results, candidates, parsed, user_ctx, top_k)

    if not results:
        results = candidates[:max(top_k, 20)]

    results = _sanitize(results)
    results = results[:max(top_k * 2, 20)]

    plan = None
    if parsed.get("intent") == "meal_planning" and results:
        try:
            plan = build_plan(results, parsed, user_ctx=user_ctx)
        except Exception:
            plan = None

    return {
        "results": results,
        "plan": plan,
        "parsed": parsed,
        "metrics": {
            "final_results": len(results),
            "dynamic_k": dynamic_k,
            "time_sec": round(time.time() - start, 4),
        },
    }