from typing import List, Dict, Any, Optional

from newApp.llm.factory import get_llm_json
from newApp.config.ingredients import (
    normalize_text,
    expand_terms,
    match_terms,
    build_constraint_set,
)


DEFAULT_MEALS = ["breakfast", "lunch", "dinner", "snacks"]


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


def _tokens(r: dict, user_ctx: Optional[Dict[str, Any]] = None):
    text = " ".join([
        str(r.get("title") or ""),
        " ".join(_safe_list(r.get("ingredients"))),
        " ".join(_safe_list(r.get("steps"))),
        " ".join(_safe_list((user_ctx or {}).get("prefer_ingredients")))
    ])
    return normalize_text(text)


def _estimate_time(r: dict) -> Optional[int]:
    steps = r.get("steps") or []
    n = len(steps)
    if n == 0:
        return None
    if n <= 3:
        return 10
    if n <= 6:
        return 20
    if n <= 10:
        return 35
    return 50


def _normalize_cook_time(r: dict) -> Optional[int]:
    v = r.get("cook_time")
    if isinstance(v, (int, float)) and v > 0:
        return int(v)
    return _estimate_time(r)


def _hard_block(r: dict, parsed: dict, user_ctx: dict) -> bool:
    tokens = _tokens(r, user_ctx)
    constraints = build_constraint_set(user_ctx or {}, parsed or {})

    if match_terms(tokens, constraints.get("hard")):
        return True

    if parsed.get("gluten_free"):
        if match_terms(tokens, expand_terms(["gluten"])):
            return True

    return False


def _merge_terms(parsed: dict, user_ctx: dict, key: str) -> List[str]:
    a = parsed.get(key) or []
    b = (user_ctx or {}).get(key) or []
    out = []
    seen = set()
    for x in a + b:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return list(expand_terms(out))


def _score(r: dict, parsed: dict, user_ctx: Optional[Dict[str, Any]]) -> float:
    tokens = _tokens(r, user_ctx)

    sim = float(r.get("similarity") or 0.0)
    protein = float(r.get("protein") or 0.0)
    cook_time = _normalize_cook_time(r)

    score = sim * 1.3 + protein * 0.06

    if parsed.get("high_protein"):
        score += protein * 0.12

    max_t = parsed.get("max_cook_time")
    if isinstance(max_t, (int, float)) and max_t > 0 and cook_time is not None:
        max_t = int(max_t)
        if cook_time <= max_t:
            score += 0.5
        elif cook_time <= int(max_t * 1.5):
            score += 0.1
        else:
            score -= 0.4

    prefer = _merge_terms(parsed, user_ctx or {}, "prefer_ingredients")
    if prefer and match_terms(tokens, prefer):
        score += 1.5

    avoid = _merge_terms(parsed, user_ctx or {}, "avoid_ingredients")
    if avoid and match_terms(tokens, avoid):
        score -= 0.7

    return score


def _get_meals(parsed: dict) -> List[str]:
    meals = parsed.get("meals")
    if isinstance(meals, list) and meals:
        return meals
    return DEFAULT_MEALS


def _get_days(parsed: dict) -> int:
    days = parsed.get("days")
    if isinstance(days, int) and days > 0:
        return days
    return 1


def _filter_valid(recipes: List[Dict[str, Any]], parsed: dict, user_ctx: dict) -> List[Dict[str, Any]]:
    out = []
    for r in recipes:
        if not _hard_block(r, parsed, user_ctx):
            out.append(r)
    return out


def _serialize_recipes(recipes: List[Dict[str, Any]], user_ctx: dict) -> List[Dict[str, Any]]:
    out = []
    for r in recipes:
        if not isinstance(r, dict):
            continue
        cook_time = _normalize_cook_time(r)
        out.append({
            "id": r.get("id"),
            "title": r.get("title"),
            "text": " ".join(_tokens(r, user_ctx)),
            "protein": r.get("protein"),
            "cook_time": cook_time
        })
    return out


def _build_prompt(recipes: List[Dict[str, Any]], parsed: dict, user_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "task": "meal_planning_multilingual_v7",
        "constraints": parsed,
        "context": user_ctx or {},
        "rules": [
            "strictly respect allergies",
            "exclude forbidden ingredients",
            "use canonical ingredient mapping",
            "multilingual aware",
            "avoid empty plan",
            "ensure diversity",
            "respect cook_time if provided",
            "prefer high protein when requested"
        ],
        "recipes": _serialize_recipes(recipes, user_ctx or {}),
        "output_format": {
            "plan": [
                {
                    "day": "int",
                    "meals": {
                        "breakfast": "recipe_id|null",
                        "lunch": "recipe_id|null",
                        "dinner": "recipe_id|null",
                        "snacks": "recipe_id|null"
                    }
                }
            ]
        }
    }


def _llm_plan(recipes: List[Dict[str, Any]], parsed: dict, user_ctx: dict):
    try:
        llm = get_llm_json()
        payload = _build_prompt(recipes, parsed, user_ctx)
        data = llm.invoke_json(payload, default={})

        plan = data.get("plan")
        if not isinstance(plan, list) or not plan:
            return None

        id_map = {}
        for r in recipes:
            rid = r.get("id")
            if rid is not None:
                id_map[rid] = r

        final = []
        for d in plan:
            meals = {}
            msrc = d.get("meals") or {}
            for k, v in msrc.items():
                meals[k] = id_map.get(v)
            final.append({"day": d.get("day"), "meals": meals})

        return final

    except Exception:
        return None


def _fallback_calendar(recipes: List[Dict[str, Any]], parsed: dict, user_ctx: dict):
    valid = _filter_valid(recipes, parsed, user_ctx)
    if not valid:
        valid = recipes

    ordered = sorted(valid, key=lambda r: _score(r, parsed, user_ctx), reverse=True)

    days = _get_days(parsed)
    meals = _get_meals(parsed)

    out = []
    idx = 0
    n = len(ordered)

    if n == 0:
        return []

    for d in range(1, days + 1):
        day = {"day": d, "meals": {}}
        for m in meals:
            day["meals"][m] = ordered[idx % n]
            idx += 1
        out.append(day)

    return out


def _plan_list(recipes: List[Dict[str, Any]], parsed: dict, user_ctx: dict):
    valid = _filter_valid(recipes, parsed, user_ctx)
    if not valid:
        valid = recipes

    ordered = sorted(valid, key=lambda r: _score(r, parsed, user_ctx), reverse=True)

    num_items = parsed.get("num_items")
    if isinstance(num_items, int) and num_items > 0:
        return ordered[:num_items]

    return ordered[:20]


def build_plan(
    recipes: List[Dict[str, Any]],
    parsed: dict,
    user_ctx: Optional[Dict[str, Any]] = None
):
    if not recipes:
        return None

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    ordered = sorted(recipes, key=lambda r: _score(r, parsed, user_ctx), reverse=True)

    plan_type = parsed.get("plan_type", "calendar")

    if plan_type == "list":
        return _plan_list(ordered, parsed, user_ctx)

    valid_recipes = _filter_valid(ordered, parsed, user_ctx)
    if not valid_recipes:
        valid_recipes = ordered

    plan = _llm_plan(valid_recipes[:80], parsed, user_ctx)
    if plan:
        return plan

    fallback = _fallback_calendar(valid_recipes, parsed, user_ctx)
    if fallback:
        return fallback

    return _plan_list(valid_recipes, parsed, user_ctx)