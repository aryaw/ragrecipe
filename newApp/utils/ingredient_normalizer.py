from typing import Any, Dict, List, Optional, Set

from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    match_terms,
    build_constraint_set,
    MULTI_MAP,
)


DEFAULT_NUTRITION = {
    "cook_time": 5,
    "protein": 1.0,
    "calories": 10.0,
    "carbs": 1.0,
    "fat": 0.5,
    "fibre": 0.5
}


def normalize_ingredient(text: str) -> List[str]:
    if not text:
        return []

    if "v_page_element_ingredient_item" in str(text):
        return []

    tokens = normalize_text(str(text))

    out: List[str] = []
    seen: Set[str] = set()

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


def normalize_ingredients(arr: Any) -> List[str]:
    if not arr:
        return []

    if not isinstance(arr, list):
        arr = [arr]

    out: List[str] = []
    seen: Set[str] = set()

    for x in arr:
        if isinstance(x, dict):
            x = x.get("text") or x.get("name") or x.get("item") or ""

        if not x:
            continue

        if "v_page_element_ingredient_item" in str(x):
            continue

        tokens = normalize_ingredient(str(x))

        for t in tokens:
            if t and t not in seen:
                seen.add(t)
                out.append(t)

    return out


def build_ingredient_index(arr: Any) -> str:
    tokens = normalize_ingredients(arr)
    return " ".join(tokens) if tokens else ""


def contains_any_ingredient(text: str, ingredients: List[str]) -> bool:
    if not text or not ingredients:
        return False

    tokens = normalize_text(text)
    targets = expand_terms(normalize_ingredients(ingredients))

    return match_terms(tokens, targets)


def filter_ingredients(
    text: str,
    include: Optional[List[str]] = None,
    exclude: Optional[List[str]] = None
) -> bool:
    tokens = normalize_text(text)

    if include:
        include_terms = expand_terms(normalize_ingredients(include))
        if not match_terms(tokens, include_terms):
            return False

    if exclude:
        exclude_terms = expand_terms(normalize_ingredients(exclude))

        filtered_exclude = set()
        for t in exclude_terms:
            if t == "carrot":
                continue
            filtered_exclude.add(t)

        if match_terms(tokens, filtered_exclude):
            return False

    return True


def expand_query_ingredients(parsed: Dict[str, Any]) -> Dict[str, Any]:
    parsed = parsed or {}

    def expand_list(arr: Any) -> List[str]:
        tokens = normalize_ingredients(arr)
        return list(expand_terms(tokens))

    return {
        **parsed,
        "forbidden_ingredients": expand_list(parsed.get("forbidden_ingredients")),
        "avoid_ingredients": expand_list(parsed.get("avoid_ingredients")),
        "prefer_ingredients": expand_list(parsed.get("prefer_ingredients")),
        "exclude_ingredients": expand_list(parsed.get("exclude_ingredients")),
        "allergies": expand_list(parsed.get("allergies")),
    }


def enrich_parsed_with_ingredients(
    parsed: Dict[str, Any],
    user_ctx: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    parsed = expand_query_ingredients(parsed or {})
    user_ctx = expand_query_ingredients(user_ctx or {})

    def merge_unique(a: List[str], b: List[str]) -> List[str]:
        out: List[str] = []
        seen: Set[str] = set()

        for x in (a or []) + (b or []):
            if x and x not in seen:
                seen.add(x)
                out.append(x)

        return out

    return {
        **parsed,
        "forbidden_ingredients": merge_unique(
            parsed.get("forbidden_ingredients"),
            user_ctx.get("forbidden_ingredients")
        ),
        "exclude_ingredients": merge_unique(
            parsed.get("exclude_ingredients"),
            user_ctx.get("exclude_ingredients")
        ),
        "avoid_ingredients": merge_unique(
            parsed.get("avoid_ingredients"),
            user_ctx.get("avoid_ingredients")
        ),
        "prefer_ingredients": merge_unique(
            parsed.get("prefer_ingredients"),
            user_ctx.get("prefer_ingredients")
        ),
        "allergies": merge_unique(
            parsed.get("allergies"),
            user_ctx.get("allergies")
        ),
    }


def build_match_score(
    text: str,
    parsed: Dict[str, Any],
    user_ctx: Optional[Dict[str, Any]] = None
) -> float:
    if not text:
        return 0.0

    tokens = normalize_text(text)
    merged = enrich_parsed_with_ingredients(parsed, user_ctx)
    constraints = build_constraint_set(user_ctx or {}, parsed or {})

    score = 0.0

    prefer_terms = expand_terms(merged.get("prefer_ingredients"))
    if prefer_terms and match_terms(tokens, prefer_terms):
        score += 1.2

    avoid_terms = expand_terms(merged.get("avoid_ingredients"))
    if avoid_terms and match_terms(tokens, avoid_terms):
        score -= 0.5

    if match_terms(tokens, constraints.get("hard")):
        score -= 4.0

    if match_terms(tokens, constraints.get("soft")):
        score -= 1.5

    return score


def soft_match_filter(
    text: str,
    parsed: Dict[str, Any],
    user_ctx: Optional[Dict[str, Any]] = None,
    threshold: float = -3.0
) -> bool:
    score = build_match_score(text, parsed, user_ctx)
    return score >= threshold


def ensure_nutrition(recipe: Dict[str, Any]) -> Dict[str, Any]:
    if not recipe:
        return recipe

    nutrition = recipe.get("nutrition") or {}

    for k, v in DEFAULT_NUTRITION.items():
        val = nutrition.get(k)
        if val is None or val == 0 or val == 0.0:
            nutrition[k] = v

    recipe["nutrition"] = nutrition
    return recipe