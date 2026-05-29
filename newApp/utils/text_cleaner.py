import re
from typing import List, Any, Dict, Tuple

from newApp.config.ingredients import normalize_text, STOPWORDS, UNITS, XSS_PATTERNS, NOISE_PATTERNS

NOISE_WORDS = [
    "section", "bahan", "bahan bahan", "cara", "langkah",
    "step", "steps", "method", "instructions",
    "content", "contents", "item",
    "ingredients", "ingredientes", "instruction", "preparation"
]

def _is_xss(text: str) -> bool:
    if not text:
        return False
    t = str(text).lower()
    return any(re.search(p, t, flags=re.I) for p in XSS_PATTERNS)

def _is_noise(text: str) -> bool:
    if not text:
        return True
    t = text.strip()
    if len(t) < 3:
        return True
    return any(re.match(p, t) for p in NOISE_PATTERNS)

def clean_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<script.*?>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style.*?>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"&[a-z]+;", " ", text)
    text = re.sub(r"javascript:.*", " ", text, flags=re.I)
    text = re.sub(r"on\w+\s*=", " ", text, flags=re.I)
    text = re.sub(r"data\s*:\s*text\/html.*", " ", text, flags=re.I)
    return text

def _base_clean(text: str) -> str:
    text = clean_html(text)
    text = str(text).lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def remove_noise(text: str) -> str:
    if not text:
        return ""
    for w in NOISE_WORDS:
        text = re.sub(rf"\b{re.escape(w)}\b", " ", text)
    return text

def remove_units(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\d+([.,]\d+)?", " ", text)
    for u in UNITS:
        text = re.sub(rf"\b{re.escape(u)}\b", " ", text)
    return text

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = _base_clean(text)
    text = remove_noise(text)
    text = remove_units(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if _is_noise(text) or _is_xss(text):
        return ""
    tokens = normalize_text(text)
    return " ".join(tokens) if tokens else ""

def safe_list(x: Any) -> List[str]:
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

def join_clean(arr: Any) -> str:
    items = safe_list(arr)
    cleaned = [clean_text(x) for x in items]
    cleaned = [c for c in cleaned if c]
    return " ".join(cleaned)

def unique_list(arr: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in arr:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out

def build_semantic_text(
    title: Any,
    description: Any,
    ingredients: Any,
    steps: Any
) -> str:
    t = clean_text(title)
    d = clean_text(description)
    i = join_clean(ingredients)
    s = join_clean(steps)
    parts = [p for p in [t,d,i,s] if p]
    text = " ".join(parts)
    text = re.sub(r"\s+", " ", text).strip()
    if _is_noise(text) or _is_xss(text):
        return ""
    return text

def is_valid_document(
    title: Any,
    description: Any,
    ingredients: Any,
    steps: Any
) -> bool:
    text = build_semantic_text(title, description, ingredients, steps)
    if not text:
        return False
    return len(text.split()) >= 5

def deduplicate_key(title: Any, ingredients: Any) -> str:
    t = clean_text(title)
    i = join_clean(ingredients)
    key = f"{t}|{i}"
    return re.sub(r"\s+", " ", key).strip()

def is_duplicate(key: str, seen: set) -> bool:
    if not key or key in seen:
        return True
    seen.add(key)
    return False

def enrich_document(doc: Dict[str, Any]) -> Dict[str, Any]:
    title = doc.get("title") or doc.get("recipe_name")
    description = doc.get("description") or doc.get("recipe_descr")
    ingredients = doc.get("ingredients_new") or doc.get("ingredients")
    steps = doc.get("steps_new") or doc.get("steps")
    semantic = build_semantic_text(title, description, ingredients, steps)
    enriched = dict(doc)
    enriched["title"] = title
    enriched["description"] = description
    enriched["ingredients"] = safe_list(ingredients)
    enriched["steps"] = safe_list(steps)
    enriched["semantic_text"] = semantic
    return enriched

def validate_and_prepare(docs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    valid = []
    invalid = []
    seen = set()
    for d in docs:
        enriched = enrich_document(d)
        if not is_valid_document(enriched.get("title"), enriched.get("description"), enriched.get("ingredients"), enriched.get("steps")):
            invalid.append(enriched)
            continue
        key = deduplicate_key(enriched.get("title"), enriched.get("ingredients"))
        if is_duplicate(key, seen):
            continue
        valid.append(enriched)
    if not valid:
        return docs[:50], invalid
    return valid, invalid