from typing import Dict, Any
import time
import logging

from newApp.core.pipeline.query_pipeline import run_query_pipeline
from newApp.core.ranking.ranker import rank
from newApp.core.planner.planner import build_plan
from newApp.core.filter.constraint_filter import filter_recipes
from newApp.llm.factory import get_llm_json
from newApp.config.ingredients import (
    expand_terms,
    normalize_text,
    normalize_token
)

logger = logging.getLogger("service_metrics")


def _merge_list(a, b):
    out = []
    seen = set()
    for x in (a or []) + (b or []):
        if not x:
            continue
        if x == "v_page_element_ingredient_item":
            continue
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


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
        values = out.get(k) or []
        normalized = []
        for i in values:
            tok = normalize_token(i)
            if not tok:
                continue
            if tok == "v_page_element_ingredient_item":
                continue
            normalized.append(tok)

        out[k] = list(expand_terms(normalized))

    return out


def _derive_user_ctx(query: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
    ctx: Dict[str, Any] = {}

    try:
        llm = get_llm_json()
        data = llm.invoke_json({
            "task": "extract_user_context_multilingual_v6",
            "query": query,
            "parsed": parsed,
            "rules": [
                "extract allergies",
                "extract forbidden ingredients",
                "extract avoided ingredients",
                "extract preferences",
                "normalize canonical ingredients",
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

        if isinstance(data, dict):
            ctx = data

    except Exception:
        ctx = {}

    ctx = _normalize_ctx(ctx)

    ctx["exclude_ingredients"] = _merge_list(parsed.get("exclude_ingredients"), ctx.get("exclude_ingredients"))
    ctx["avoid_ingredients"] = _merge_list(parsed.get("avoid_ingredients"), ctx.get("avoid_ingredients"))
    ctx["prefer_ingredients"] = _merge_list(parsed.get("prefer_ingredients"), ctx.get("prefer_ingredients"))
    ctx["allergies"] = _merge_list(parsed.get("allergies"), ctx.get("allergies"))

    return ctx


def _dynamic_top_k(parsed: Dict[str, Any]) -> int:
    k = 20

    if parsed.get("intent") == "meal_planning":
        k = 30

    days = parsed.get("days")
    if isinstance(days, int) and days > 0:
        k += min(days * 3, 25)

    if parsed.get("high_protein") or parsed.get("diet") or parsed.get("health"):
        k += 10

    if parsed.get("allergies") or parsed.get("exclude_ingredients"):
        k += 10

    if k < 15:
        k = 15
    if k > 60:
        k = 60

    return k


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


def _has_real_nutrition(r: Dict[str, Any]) -> bool:
    keys = ["cook_time", "protein", "calories", "carbs", "fat", "fibre"]

    for k in keys:
        v = r.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return True

    return False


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


def search_recipes(query: str) -> Dict[str, Any]:
    start = time.time()

    if not query:
        return {"results": [], "plan": None, "metrics": {}}

    bootstrap = run_query_pipeline(query=query, top_k=10, user_ctx={})
    parsed = bootstrap.get("parsed") or {}

    user_ctx = _derive_user_ctx(query, parsed)
    top_k = _dynamic_top_k(parsed)

    pipeline_output = run_query_pipeline(
        query=query,
        top_k=top_k,
        user_ctx=user_ctx
    )

    parsed = pipeline_output.get("parsed") or parsed
    parsed = _normalize_ctx(parsed)

    candidates = pipeline_output.get("results") or []

    cleaned_candidates = []
    for r in candidates:
        r = _clean_recipe(r)
        if _has_real_nutrition(r):
            cleaned_candidates.append(r)

    candidates = cleaned_candidates

    if not candidates:
        try:
            fallback = run_query_pipeline(
                query=query,
                top_k=top_k * 2,
                user_ctx=user_ctx
            ).get("results", [])

            cleaned = []
            for r in fallback:
                r = _clean_recipe(r)
                if _has_real_nutrition(r):
                    cleaned.append(r)

            candidates = cleaned

        except Exception:
            candidates = []

    if not candidates:
        return {
            "results": [],
            "plan": None,
            "metrics": {
                "final_results": 0,
                "time_sec": round(time.time() - start, 4)
            }
        }

    ranked = rank(candidates, parsed, user_ctx=user_ctx).get("results", candidates)
    results = ranked

    for level in range(5):
        relaxed = _relax(parsed, level)

        filtered = filter_recipes(
            results,
            parsed=relaxed,
            user_ctx=user_ctx,
            top_k=top_k
        )

        if len(filtered) >= top_k:
            results = filtered
            break

        if filtered:
            results = filtered

    final_results = results[:max(top_k, 20)]

    if not final_results:
        final_results = candidates[:max(top_k, 20)]

    plan = None
    if parsed.get("intent") == "meal_planning" and final_results:
        try:
            plan = build_plan(final_results, parsed, user_ctx=user_ctx)
        except Exception:
            plan = None

    metrics = {
        "query": query,
        "input_candidates": len(candidates),
        "final_results": len(final_results),
        "time_sec": round(time.time() - start, 4),
    }

    logger.info(metrics)

    return {
        "results": final_results,
        "plan": plan,
        "metrics": metrics
    }