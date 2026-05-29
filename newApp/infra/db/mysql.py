import pymysql
import re
from typing import List, Dict, Any, Optional
from newApp.config.settings import MYSQL_CONFIG
from newApp.config.ingredients import (
    normalize_text,
    normalize_token,
    expand_terms,
    match_terms,
    build_constraint_set,
    MULTI_MAP,
    METHOD_SYNONYM,
    STOPWORDS,
    UNITS,
    XSS_PATTERNS,
    NOISE_PATTERNS,
)

def get_mysql_conn():
    conn = pymysql.connect(
        host=MYSQL_CONFIG["host"],
        port=MYSQL_CONFIG["port"],
        user=MYSQL_CONFIG["user"],
        password=MYSQL_CONFIG["password"],
        database=MYSQL_CONFIG["database"],
        autocommit=MYSQL_CONFIG["autocommit"],
        connect_timeout=MYSQL_CONFIG["connect_timeout"],
        read_timeout=MYSQL_CONFIG["read_timeout"],
        write_timeout=MYSQL_CONFIG["write_timeout"],
        cursorclass=pymysql.cursors.DictCursor,
    )
    return conn

def fetch_recipes_batch(
    last_id: int = 0,
    limit: int = 200,
    user_ctx: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    user_ctx = user_ctx or {}
    conn = get_mysql_conn()
    rows: List[Dict[str, Any]] = []
    try:
        with conn.cursor() as cursor:
            sql = "SELECT * FROM recipes WHERE id > %s ORDER BY id ASC LIMIT %s"
            cursor.execute(sql, (last_id, limit))
            rows = cursor.fetchall()
    finally:
        conn.close()
    return rows

def _is_xss(text: Any) -> bool:
    if not text:
        return False
    t = str(text).lower()
    return any(re.search(p, t, flags=re.I) for p in XSS_PATTERNS)

def _is_noise(text: str) -> bool:
    if not text:
        return True
    t = text.strip().lower()
    if len(t) < 3:
        return True
    return any(re.match(p, t) for p in NOISE_PATTERNS)

def _normalize_fraction(text: str) -> str:
    def repl(m):
        try:
            return str(round(float(m.group(1)) / float(m.group(2)), 3))
        except Exception:
            return m.group(0)
    return re.sub(r"\b(\d+)\s*/\s*(\d+)\b", repl, text)

def _clean(text: Any) -> str:
    if not text:
        return ""
    text = str(text)
    text = re.sub(r"<script.*?>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style.*?>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    text = re.sub(r"[^\w\s/\.]", " ", text, flags=re.UNICODE)
    text = _normalize_fraction(text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()

def _tokenize(text: str) -> List[str]:
    return [normalize_token(t) for t in text.split() if t and t not in STOPWORDS and t not in UNITS]

def _extract_methods(text: str) -> List[str]:
    found = set()
    for k, vocab in METHOD_SYNONYM.items():
        if any(v in text for v in vocab):
            found.add(k)
    return list(found)

def _parse_qty_unit(text: str):
    tokens = text.split()
    qty = None
    unit = None
    if tokens and re.match(r"^\d+(\.\d+)?$", tokens[0]):
        qty = float(tokens[0])
        tokens = tokens[1:]
    if tokens:
        candidate = tokens[0]
        for k, vals in UNITS.items():
            if candidate in vals:
                unit = k
                tokens = tokens[1:]
                break
    item = " ".join(tokens).strip()
    return qty, unit, item

def _safe_extract(x: Any) -> str:
    if isinstance(x, dict):
        return str(x.get("item") or x.get("raw") or x.get("text") or "")
    return str(x)

def parse_ingredients(raw: Any) -> List[Dict[str, Any]]:
    if not raw:
        return []
    result = []
    parts = raw if isinstance(raw, list) else re.split(r",|\n|;|\|", str(raw))
    for p in parts:
        p = _safe_extract(p)
        if _is_xss(p):
            continue
        try:
            if p.strip().startswith("{"):
                parsed = json.loads(p.replace("'", '"'))
                p = parsed.get("item") or parsed.get("raw") or p
        except Exception:
            pass
        t = _clean(p)
        if not t or _is_noise(t):
            continue
        qty, unit, item = _parse_qty_unit(t)
        if not item or _is_noise(item):
            continue
        result.append({
            "raw": t,
            "qty": qty,
            "unit": unit,
            "item": item
        })
    return result

def parse_steps(raw: Any) -> List[str]:
    if not raw:
        return []
    arr = raw if isinstance(raw, list) else re.split(r"\n|\.|\d+\.", str(raw))
    steps = []
    for s in arr:
        text = _safe_extract(s)
        if _is_xss(text):
            continue
        t = _clean(text)
        if not t or _is_noise(t):
            continue
        if "http" in t or "image" in t:
            continue
        if len(t.split()) < 3:
            continue
        steps.append(t)
    return steps

def build_semantic_text(title: Any, description: Any, ingredients: List[Dict[str, Any]], steps: List[str]) -> str:
    title = _clean(title)
    description = _clean(description)
    ing = " ".join(i.get("item", "") for i in ingredients if i.get("item"))
    stp = " ".join(steps)
    text = f"{title} {description} {ing} {stp}"
    return _clean(text)

def extract_semantic_features(
    ingredients: List[Dict[str, Any]],
    steps: List[str],
    user_ctx: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    combined = " ".join([i.get("item", "") for i in ingredients] + steps)
    combined = _clean(combined)
    tokens = _tokenize(combined)
    canonical_tokens = [normalize_token(t) for t in tokens]
    methods = _extract_methods(combined)
    ctx = user_ctx or {}
    exclude = set(ctx.get("forbidden_ingredients", []))
    avoid = set(ctx.get("avoid_ingredients", []))
    flags = {
        "has_forbidden": any(a in combined for a in exclude),
        "has_avoid": any(a in combined for a in avoid),
        "high_protein": any(w in combined for w in ["egg","chicken","beef"]),
        "gluten_free": not any(w in combined for w in MULTI_MAP["gluten"])
    }
    return {
        "tokens": canonical_tokens,
        "methods": methods,
        "flags": flags
    }