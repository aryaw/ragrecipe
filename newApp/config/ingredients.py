from typing import Dict, List, Set, Any
import re

MULTI_MAP: Dict[str, List[str]] = {
    "chicken": ["chicken", "ayam", "pollo"],
    "beef": ["beef", "sapi", "daging", "carne de res"],
    "fish": ["fish", "ikan", "poisson", "salmon", "tuna", "cod", "dori", "tongkol", "mujair", "teri", "sarden", "gurami", "patin", "lele", "bandeng"],
    "seafood": ["seafood", "shrimp", "udang", "prawn", "ebi", "cumi", "squid", "mariscos", "lobster", "crab"],
    "egg": ["egg", "telur", "telor", "oeuf", "huevo"],
    "milk": ["milk", "susu", "leche", "lait"],
    "sugar": ["sugar", "gula", "azucar", "sucre", "gula aren", "gula jawa"],
    "rice": ["rice", "nasi", "riz", "arroz"],
    "gluten": ["gluten", "tepung", "flour", "harina", "terigu", "pasta", "noodle", "mie", "spaghetti", "bread", "roti", "makaroni"],
    "peanut": ["peanut", "kacang", "kacang tanah", "selai kacang", "pecel", "gado gado", "satay sauce"],
    "carrot": ["carrot", "wortel", "zanahoria", "carotte"],
    "spinach": ["spinach", "bayam", "espinaca"]
}

CONSTRAINT_MAP: Dict[str, Dict] = {
    "gluten_free": {"keywords": ["gluten free","no gluten","sin gluten","sans gluten","bebas gluten","tanpa gluten"],"expand":["gluten"]},
    "vegan": {"keywords":["vegan","plant based","plant-based","vegano","vegetalien"],"expand":["chicken","beef","fish","egg","milk","cheese","butter"]},
    "low_sugar": {"keywords":["low sugar","no sugar","tanpa gula","sin azucar","sans sucre"],"expand":["sugar"]},
    "diabetic": {"keywords":["diabetic","low sugar","low carb","keto","rendah gula"],"alias":"low_sugar"},
    "no_peanut": {"keywords":["peanut allergy","no peanut","tanpa kacang","sin cacahuate","sans arachide"],"expand":["peanut"]},
    "no_seafood": {"keywords":["no seafood","no fish","fish allergy","alergi ikan","sin mariscos","sans poisson"],"expand":["fish","seafood"]},
    "no_egg": {"keywords":["no egg","egg free","tanpa telur","sin huevo","sans oeuf"],"expand":["egg"]},
    "not_fried": {"keywords":["not fried","no fried","avoid fried","tanpa goreng","sin freir","sans frit"],"methods":["fried"]},
    "high_protein": {"keywords":["high protein","protein tinggi","riche en proteine","alto en proteina"]}
}

METHOD_SYNONYM: Dict[str, List[str]] = {
    "fried": ["goreng","fried","frying","deep fry"],
    "boiled": ["rebus","boil","boiled"],
    "grilled": ["bakar","grill","grilled"],
    "steamed": ["kukus","steam","steamed"],
    "roasted": ["panggang","roast","roasted"],
    "sauteed": ["tumis","saute","sauteed"]
}

STOPWORDS: Set[str] = {
    "secukupnya","sesuai","optional","tambahan",
    "to taste","as needed","au gout","al gusto"
}

NOISE_WORDS: Set[str] = {
    "section","bahan","bahan bahan","cara","langkah","step","steps",
    "method","instructions","content","contents","item","ingredients",
    "ingredientes","instruction","preparation"
}

XSS_PATTERNS: List[str] = [
    r"<\s*script",r"<\s*/\s*script",r"on\w+\s*=",r"javascript\s*:",
    r"<\s*img",r"<\s*iframe",r"<\s*svg",r"data\s*:\s*text\/html"
]

NOISE_PATTERNS: List[str] = [
    r"^(test|asdf|qwe|zxc|aaa+|bbb+|ccc+)$",
    r"^\d+$"
]

UNITS: List[str] = [
    "gr","g","kg","ml","l","tbsp","tsp","cup",
    "sdm","sdt","bh","buah","siung","lembar",
    "batang","pcs","pack","ons","gram","kilogram",
    "liter","ounce","oz","lb"
]

CATEGORY_MAP = {
    "chicken": ["chicken", "ayam", "pollo"],
    "beef": ["beef", "sapi", "carne de res"],
    "fish": ["fish", "ikan", "poisson", "salmon", "tuna"],
    "egg": ["egg", "telur", "oeuf", "huevo"],
}

def detect_categories(tokens: List[str]) -> List[str]:
    cats = set()
    tokens = [str(t).lower() for t in tokens]
    for cat, keywords in CATEGORY_MAP.items():
        for k in keywords:
            if k in tokens:
                cats.add(cat)
                break
    return list(cats)

def _build_reverse_map() -> Dict[str,str]:
    reverse = {}
    for canon, vals in MULTI_MAP.items():
        for v in vals:
            reverse[v.lower()] = canon
    return reverse

REVERSE_MAP: Dict[str,str] = _build_reverse_map()

def normalize_token(token: str) -> str:
    if not token:
        return ""
    return REVERSE_MAP.get(token.lower().strip(), token.lower().strip())

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"<.*?>"," ",text)
    text = re.sub(r"https?://\S+"," ",text)
    text = re.sub(r"[^\w\s]"," ",text)
    text = re.sub(r"\s+"," ",text)
    return text.strip()

def _is_noise(token: str) -> bool:
    if token in STOPWORDS:
        return True
    if token in NOISE_WORDS:
        return True
    if token in UNITS:
        return True
    for p in NOISE_PATTERNS:
        if re.match(p, token):
            return True
    return False

def tokenize(text: str) -> List[str]:
    if not text:
        return []
    text = clean_text(text)
    tokens = text.split()
    out: List[str] = []
    for t in tokens:
        if not t:
            continue
        if _is_noise(t):
            continue
        canon = normalize_token(t)
        if canon:
            out.append(canon)
    return out

def normalize_text(text: str) -> List[str]:
    return tokenize(text)

def expand_terms(terms: List[str]) -> Set[str]:
    out: Set[str] = set()
    for t in terms or []:
        t = t.lower()
        canon = REVERSE_MAP.get(t, t)
        out.add(canon)
        if canon in MULTI_MAP:
            for v in MULTI_MAP[canon]:
                out.add(v.lower())
    return out

def match_terms(tokens: List[str], targets: Set[str]) -> bool:
    if not tokens or not targets:
        return False
    token_set = set(tokens)
    for t in targets:
        canon = REVERSE_MAP.get(t, t)
        if canon in token_set:
            return True
        for v in MULTI_MAP.get(canon, []):
            if v in token_set:
                return True
    return False

def extract_methods(text: str) -> Set[str]:
    tokens = tokenize(text)
    found = set()
    for method, variants in METHOD_SYNONYM.items():
        for v in variants:
            if v in tokens:
                found.add(method)
                break
    return found

def detect_constraints(text: str) -> Dict[str, Any]:
    text = (text or "").lower()
    flags = {}
    hard = set()
    methods = set()

    for key, cfg in CONSTRAINT_MAP.items():
        for k in cfg.get("keywords", []):
            if k in text:
                flags[key] = True
                if "alias" in cfg:
                    flags[cfg["alias"]] = True
                hard |= set(cfg.get("expand", []))
                methods |= set(cfg.get("methods", []))
                break

    return {
        "flags": flags,
        "hard": expand_terms(list(hard)),
        "methods": methods
    }

def build_constraint_set(user_ctx: Dict, parsed: Dict) -> Dict[str, Set[str]]:
    hard = set()
    soft = set()

    hard |= set(parsed.get("forbidden_ingredients") or [])
    hard |= set(parsed.get("exclude_ingredients") or [])
    hard |= set(user_ctx.get("allergies") or [])
    hard |= set(user_ctx.get("exclude_ingredients") or [])

    soft |= set(parsed.get("avoid_ingredients") or [])
    soft |= set(user_ctx.get("avoid_ingredients") or [])

    detected = detect_constraints(" ".join([
        " ".join(parsed.get("forbidden_ingredients") or []),
        " ".join(parsed.get("avoid_ingredients") or []),
        " ".join(user_ctx.get("allergies") or [])
    ]))

    hard |= set(detected.get("hard") or [])

    return {
        "hard": expand_terms(list(hard)),
        "soft": expand_terms(list(soft))
    }