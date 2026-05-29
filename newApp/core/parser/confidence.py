import re
from typing import Dict, Any

from newApp.config.ingredients import normalize_text, expand_terms


MULTI_VAGUE = [
    r"(something|anything|whatever|maybe)",
    r"(not too much|somewhat|kinda|sort of)",
    r"(apa saja|bebas|terserah)",
    r"(quelque chose|n'importe quoi)",
    r"(algo|cualquier cosa)",
]


def _safe_len(x):
    if isinstance(x, list):
        return len(x)
    return 0


def _normalized_query_tokens(query: str):
    return normalize_text(query or "")


def _constraint_strength(parsed: Dict[str, Any]) -> float:
    score = 0.0

    if parsed.get("high_protein"):
        score += 0.08

    if parsed.get("gluten_free"):
        score += 0.08

    diet = parsed.get("diet")
    if isinstance(diet, list) and diet:
        score += min(0.1, 0.03 * len(diet))

    health = parsed.get("health")
    if isinstance(health, list) and health:
        score += min(0.1, 0.03 * len(health))

    excludes = parsed.get("exclude_ingredients")
    if isinstance(excludes, list) and excludes:
        score += min(0.2, 0.04 * len(excludes))

    allergies = parsed.get("allergies")
    if isinstance(allergies, list) and allergies:
        score += min(0.25, 0.05 * len(allergies))

    return score


def _preference_strength(parsed: Dict[str, Any]) -> float:
    prefs = parsed.get("prefer_ingredients")
    strength = parsed.get("preference_strength", 0)

    if isinstance(prefs, list) and prefs:
        if strength >= 3:
            return 0.12
        if strength == 2:
            return 0.08
        return 0.05

    return 0.0


def compute_confidence(parsed: dict, query: str) -> float:
    if not isinstance(parsed, dict) or not query:
        return 0.0

    q = str(query or "").lower().strip()
    tokens = _normalized_query_tokens(q)

    score = 0.0

    intent = parsed.get("intent")
    if intent:
        score += 0.12

    days = parsed.get("days")
    if isinstance(days, int) and days > 1:
        score += min(0.12, 0.02 * days)

    meals = parsed.get("meals")
    if isinstance(meals, list) and meals:
        score += 0.08

    max_time = parsed.get("max_cook_time")
    if isinstance(max_time, int) and max_time > 0:
        score += 0.08

    score += _constraint_strength(parsed)
    score += _preference_strength(parsed)

    methods = parsed.get("exclude_methods")
    if isinstance(methods, list) and methods:
        score += 0.04

    constraint_density = (
        _safe_len(parsed.get("exclude_ingredients"))
        + _safe_len(parsed.get("allergies"))
        + _safe_len(parsed.get("diet"))
        + _safe_len(parsed.get("health"))
    )

    if constraint_density >= 5:
        score += 0.08

    word_count = len(tokens)

    if word_count < 4:
        score -= 0.12

    for p in MULTI_VAGUE:
        if re.search(p, q):
            score -= 0.1

    if "etc" in q:
        score -= 0.1

    if parsed.get("prefer_ingredients"):
        expanded = expand_terms(parsed.get("prefer_ingredients"))
        if expanded:
            score += 0.03

    score = max(0.0, min(score, 1.0))
    return round(score, 4)