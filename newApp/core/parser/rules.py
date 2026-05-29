import re
from typing import Dict, Any, List, Set

from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    detect_constraints,
    MULTI_MAP,
)

ALLERGY_TERMS = [
    "allergy", "alergi", "allergie", "alergia",
    "itch", "itchy", "gatal",
    "irritated", "irritation",
    "reaction", "react",
    "intolerance", "intolerant",
    "break out", "rash"
]

DEFAULT_NUTRITION = {
    "cook_time": 5,
    "protein": 1.0,
    "calories": 10.0,
    "carbs": 1.0,
    "fat": 0.5,
    "fibre": 0.5
}


def _clean_phrase(x: str) -> str:
    if not x:
        return ""
    x = re.sub(r"<.*?>", " ", x)
    x = re.sub(r"javascript:", "", x, flags=re.I)
    x = re.sub(r"on\w+\s*=", "", x, flags=re.I)
    x = re.sub(r"[^\w\s]", " ", x)
    x = re.sub(r"\s+", " ", x)
    return x.strip()


def _normalize_items(items: List[str]) -> List[str]:
    out: List[str] = []
    seen: Set[str] = set()

    for x in items or []:
        if not x:
            continue

        if "v_page_element_ingredient_item" in str(x):
            continue

        tokens = normalize_text(str(x))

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


def _extract_negative_phrases(q: str) -> List[str]:
    matches = re.findall(
        r"(?:no|without|exclude|not contain|avoid|sin|sans|tanpa)\s+([a-zA-Z\s]+)",
        q
    )

    out: List[str] = []

    for match in matches:
        parts = re.split(r",|and|or|y|et", match)
        for p in parts:
            p = _clean_phrase(p)
            if p:
                out.append(p)

    return out


def _detect_allergy_context(q: str) -> Set[str]:
    found: Set[str] = set()

    if any(term in q for term in ALLERGY_TERMS):
        tokens = normalize_text(q)
        expanded = expand_terms(tokens)
        found.update(expanded)

    return found


def _relax_if_overconstrained(parsed: Dict[str, Any]) -> Dict[str, Any]:
    hard = list(parsed.get("exclude_ingredients", [])) + list(parsed.get("allergies", []))

    if len(hard) > 12:
        parsed["avoid_ingredients"] = []
        parsed["exclude_methods"] = []

    return parsed


def _ensure_nutrition(parsed: Dict[str, Any]) -> Dict[str, Any]:
    nutrition = parsed.get("nutritional_info") or {}

    for k, v in DEFAULT_NUTRITION.items():
        val = nutrition.get(k)
        if val is None or val == 0 or val == 0.0:
            nutrition[k] = v

    parsed["nutritional_info"] = nutrition
    return parsed


def _detect_preferences_from_query(q: str) -> Set[str]:
    tokens = normalize_text(q)
    found: Set[str] = set()

    for canon, variants in MULTI_MAP.items():
        if canon in tokens:
            found.add(canon)
            continue
        for v in variants:
            if v in tokens:
                found.add(canon)
                break

    return found


def apply_rules(parsed: Dict[str, Any], query: str) -> Dict[str, Any]:
    q = (query or "").lower()
    parsed = parsed or {}

    match_days = re.search(r"\b(\d+)\s*(day|days|hari|d|jour|dias)\b", q)
    if match_days:
        parsed["days"] = int(match_days.group(1))
        parsed["plan_type"] = "calendar"

    match_items = re.search(r"\b(\d+)\s*(meal|menu|ideas|plats|comidas)\b", q)
    if match_items and not parsed.get("plan_type"):
        parsed["num_items"] = int(match_items.group(1))
        parsed["plan_type"] = "list"

    if not parsed.get("meals"):
        meals = []
        for m in ["breakfast", "lunch", "dinner", "snacks"]:
            if m in q:
                meals.append(m)
        parsed["meals"] = meals if meals else ["breakfast", "lunch", "dinner"]

    match_time = re.search(r"(under|<=?|menos de|moins de|kurang dari)\s*(\d+)", q)
    if match_time:
        parsed["max_cook_time"] = int(match_time.group(2))

    detected = detect_constraints(q)

    flags = detected.get("flags") or {}
    for k, v in flags.items():
        parsed[k] = v

    methods = set(parsed.get("exclude_methods", []))
    methods.update(detected.get("methods") or [])
    parsed["exclude_methods"] = list(methods)

    exclude = set(parsed.get("exclude_ingredients", []))
    allergies = set(parsed.get("allergies", []))
    prefer = set(parsed.get("prefer_ingredients", []))
    avoid = set(parsed.get("avoid_ingredients", []))

    negatives = _extract_negative_phrases(q)
    exclude.update(_normalize_items(negatives))

    allergy_detected = _detect_allergy_context(q)
    allergies.update(allergy_detected)
    exclude.update(allergy_detected)

    hard_detected = detected.get("hard") or set()
    if hard_detected:
        allergies.update(hard_detected)
        exclude.update(hard_detected)

    detected_pref = _detect_preferences_from_query(q)
    prefer.update(detected_pref)

    prefer_strength = parsed.get("preference_strength") or 0
    if detected_pref:
        prefer_strength = max(prefer_strength, 2)

    if prefer_strength >= 3 and prefer:
        dominant = list(prefer)[0]
        new_avoid = set()
        for a in avoid:
            if a != dominant:
                new_avoid.add(a)
        avoid = new_avoid

    exclude = set(_normalize_items(list(exclude)))
    allergies = set(_normalize_items(list(allergies)))
    prefer = set(_normalize_items(list(prefer)))
    avoid = set(_normalize_items(list(avoid)))

    parsed["exclude_ingredients"] = sorted(list(exclude))
    parsed["allergies"] = sorted(list(allergies))
    parsed["prefer_ingredients"] = sorted(list(prefer))
    parsed["avoid_ingredients"] = sorted(list(avoid))
    parsed["preference_strength"] = prefer_strength

    parsed = _relax_if_overconstrained(parsed)
    parsed = _ensure_nutrition(parsed)

    return parsed