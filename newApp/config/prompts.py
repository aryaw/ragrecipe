import json
import re
from typing import Dict, Any, List

from newApp.config.ingredients import (
    expand_terms,
    normalize_text,
    detect_constraints,
    build_constraint_set,
)


def _safe_text(x: Any) -> str:
    return str(x or "").strip()


def _safe_list(x: Any) -> List[str]:
    if not x:
        return []
    if isinstance(x, list):
        return [str(i).strip() for i in x if i]
    return [str(x).strip()]


def _normalize(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE)
    return text.strip()


def _recipe_text(r: Dict[str, Any]) -> str:
    return _normalize(
        f"{_safe_text(r.get('title'))} "
        f"{' '.join(_safe_list(r.get('ingredients')))} "
        f"{' '.join(_safe_list(r.get('steps')))}"
    )


def _normalize_list(x):
    if not x:
        return []
    if isinstance(x, list):
        return list(set(str(i).lower() for i in x if i))
    return [str(x).lower()]


def _collect_text(parsed: Dict[str, Any]) -> str:
    parts = []

    for k in [
        "query",
        "diet",
        "exclude_ingredients",
        "avoid_ingredients",
        "allergies",
        "prefer_ingredients",
        "intent",
    ]:
        v = parsed.get(k)
        if isinstance(v, list):
            parts.extend([str(i) for i in v])
        elif isinstance(v, str):
            parts.append(v)

    return _normalize(" ".join(parts))


def _augment_constraints(parsed: Dict[str, Any], user_ctx: Dict[str, Any]) -> Dict[str, Any]:
    parsed = parsed or {}
    user_ctx = user_ctx or {}

    text = _collect_text(parsed)

    detected = detect_constraints(text)

    base_constraints = build_constraint_set(user_ctx, parsed)

    exclude = set(_normalize_list(parsed.get("exclude_ingredients")))
    avoid = set(_normalize_list(parsed.get("avoid_ingredients")))
    allergies = set(_normalize_list(parsed.get("allergies")))
    prefer = set(_normalize_list(parsed.get("prefer_ingredients")))

    exclude |= base_constraints.get("hard", set())
    allergies |= base_constraints.get("hard", set())
    avoid |= base_constraints.get("soft", set())

    if detected.get("hard"):
        allergies |= set(detected.get("hard"))

    methods = set(parsed.get("exclude_methods") or [])
    methods |= set(detected.get("methods") or [])

    exclude = set(expand_terms(list(exclude)))
    avoid = set(expand_terms(list(avoid)))
    allergies = set(expand_terms(list(allergies)))
    prefer = set(expand_terms(list(prefer)))

    hard = (exclude | allergies) - prefer
    soft = avoid - prefer

    out = dict(parsed)
    out.update(detected.get("flags") or {})

    out["forbidden_ingredients"] = list(hard)
    out["exclude_ingredients"] = list(hard)
    out["avoid_ingredients"] = list(soft)
    out["exclude_methods"] = list(methods)
    out["allergies"] = list(allergies)

    return out


def _relax(parsed: Dict[str, Any], level: int) -> Dict[str, Any]:
    p = dict(parsed or {})

    if level == 1:
        p["avoid_ingredients"] = []

    elif level == 2:
        p["forbidden_ingredients"] = p.get("forbidden_ingredients", [])[:2]

    elif level == 3:
        p["forbidden_ingredients"] = []
        p["exclude_methods"] = []

    return p


def build_filter_prompt(parsed: Dict[str, Any], recipes: List[Dict[str, Any]], user_ctx: Dict[str, Any] = None) -> str:
    parsed = _augment_constraints(parsed, user_ctx or {})

    payload = {
        "task": "constraint_filter_multilingual_v6",
        "rules": [
            "strictly remove allergy violations",
            "use canonical ingredient mapping",
            "handle multilingual inputs",
            "infer hidden ingredients",
            "treat allergies as hard constraints",
            "avoid over filtering",
            "apply adaptive relaxation",
            "respect user context",
            "never return empty"
        ],
        "constraints": parsed,
        "recipes": [
            {
                "id": r.get("id"),
                "text": _recipe_text(r),
                "cook_time": r.get("cook_time"),
            }
            for r in recipes if isinstance(r, dict)
        ],
        "relaxation_strategy": [
            _relax(parsed, 1),
            _relax(parsed, 2),
            _relax(parsed, 3)
        ],
        "output_format": {"valid_ids": ["int"]}
    }

    return json.dumps(payload, ensure_ascii=False)


def build_batch_filter_prompt(parsed: Dict[str, Any], recipes: List[Dict[str, Any]], user_ctx: Dict[str, Any] = None) -> str:
    return build_filter_prompt(parsed, recipes, user_ctx=user_ctx)


def build_meal_plan_prompt(parsed: Dict[str, Any], recipes: List[Dict[str, Any]], user_ctx: Dict[str, Any] = None) -> str:
    parsed = _augment_constraints(parsed, user_ctx or {})

    payload = {
        "task": "meal_planning_multilingual_v6",
        "rules": [
            "strictly respect allergies",
            "use canonical ingredient mapping",
            "handle multilingual inputs",
            "ensure cook_time > 0",
            "prefer constraint matching",
            "allow adaptive relaxation",
            "respect user context",
            "ensure diversity",
            "avoid repetition",
            "balance nutrition",
            "never return empty"
        ],
        "constraints": parsed,
        "recipes": [
            {
                "id": r.get("id"),
                "title": _safe_text(r.get("title")),
                "text": _recipe_text(r),
                "protein": r.get("protein"),
                "calories": r.get("calories"),
                "cook_time": r.get("cook_time"),
            }
            for r in recipes
            if isinstance(r, dict) and (r.get("cook_time") or 0) > 0
        ],
        "relaxation_strategy": [
            _relax(parsed, 1),
            _relax(parsed, 2),
            _relax(parsed, 3)
        ],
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

    return json.dumps(payload, ensure_ascii=False)