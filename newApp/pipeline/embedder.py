import threading
from functools import lru_cache
from typing import List, Dict, Any, Optional
import logging
import re
import os

import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("embedding_metrics")

HF_HOME = os.getenv("HF_HOME", "./models/hf")
TRANSFORMERS_CACHE = os.getenv("TRANSFORMERS_CACHE", os.path.join(HF_HOME, "hub"))

os.environ["HF_HOME"] = HF_HOME
os.environ["TRANSFORMERS_CACHE"] = TRANSFORMERS_CACHE

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EXPECTED_DIM = int(os.getenv("EMBEDDING_DIM", 1024))
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 32))

DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

torch.set_num_threads(int(os.getenv("TORCH_THREADS", 4)))

_model = SentenceTransformer(
    MODEL_NAME,
    device=DEVICE,
    cache_folder=HF_HOME
)

_lock = threading.Lock()


def _safe_join(arr):
    if not arr:
        return ""
    out = []
    for x in arr:
        if isinstance(x, dict):
            val = x.get("text") or x.get("name") or x.get("item") or ""
            if val:
                out.append(str(val))
        else:
            out.append(str(x))
    return " ".join(out)


def _clean(text: Any) -> str:
    if not text:
        return ""
    t = str(text).lower()
    t = re.sub(r"<script.*?>.*?</script>", " ", t, flags=re.I | re.S)
    t = re.sub(r"<style.*?>.*?</style>", " ", t, flags=re.I | re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"www\.\S+", " ", t)
    t = re.sub(r"&[a-z]+;", " ", t)
    t = re.sub(r"[^\w\s/\.]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t, flags=re.UNICODE)
    return t.strip()


def _normalize(text: str) -> str:
    text = _clean(text)
    text = re.sub(r"\d+([.,]\d+)?", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _safe_list(x):
    if not x:
        return []
    if isinstance(x, list):
        return x
    return [str(x)]


def _join(parts: List[str]) -> str:
    return " ".join([p for p in parts if p])


def _expand_multilingual(text: str) -> str:
    t = text.lower()

    vocab = {
        "chicken": ["chicken", "ayam"],
        "beef": ["beef", "sapi", "daging"],
        "fish": ["fish", "ikan", "poisson", "pescado"],
        "egg": ["egg", "telur", "oeuf", "huevo"],
        "milk": ["milk", "susu", "leche", "lait"],
        "sugar": ["sugar", "gula", "azucar", "sucre"],
        "rice": ["rice", "nasi", "riz", "arroz"],
        "gluten": ["gluten", "tepung", "flour", "harina"],
    }

    for vals in vocab.values():
        if any(v in t for v in vals):
            t += " " + " ".join(vals)

    return t


def _extract_dynamic(parsed: Dict[str, Any], user_ctx: Optional[Dict[str, Any]]) -> str:
    out = set()

    if parsed:
        for k in ["forbidden_ingredients", "avoid_ingredients", "prefer_ingredients", "allergies"]:
            for v in parsed.get(k) or []:
                if v:
                    out.add(str(v).lower())

        for k in ["diet", "health"]:
            for v in parsed.get(k) or []:
                if v:
                    out.add(str(v).lower())

        if parsed.get("high_protein"):
            out.add("high protein")

        if parsed.get("low_sugar"):
            out.add("low sugar")

        if parsed.get("gluten_free"):
            out.add("gluten free")

        if parsed.get("max_cook_time"):
            out.add(f"under {parsed['max_cook_time']} minutes")

    if user_ctx:
        for k in ["preferred_tags", "history", "likes"]:
            for v in user_ctx.get(k) or []:
                if v:
                    out.add(str(v).lower())

    return " ".join(out)


def build_query_text(
    query: str,
    parsed: Dict[str, Any] = None,
    user_ctx: Optional[Dict[str, Any]] = None
) -> str:
    base = _normalize(query)
    dynamic = _extract_dynamic(parsed or {}, user_ctx)

    text = _join([base, dynamic])
    text = _expand_multilingual(text)

    if len(text.split()) < 3:
        text = "food recipe cooking"

    return text


def build_doc_text(r: Dict) -> str:
    if "semantic_text" in r and r["semantic_text"]:
        text = _normalize(r["semantic_text"])
    else:
        title = _normalize(r.get("title"))
        desc = _normalize(r.get("description"))
        ingredients = _safe_join(_safe_list(r.get("ingredients_tokens") or r.get("ingredients")))
        steps = _safe_join(_safe_list(r.get("steps_tokens") or r.get("steps")))
        methods = _safe_join(_safe_list(r.get("methods")))

        text = _join([
            title,
            desc,
            _normalize(ingredients),
            _normalize(steps),
            methods
        ])

    text = _expand_multilingual(text)

    if len(text.split()) < 5:
        return ""

    return text


def _validate(vec: List[float]) -> List[float]:
    if len(vec) != EXPECTED_DIM:
        raise ValueError(f"embedding dim mismatch: {len(vec)} != {EXPECTED_DIM}")
    if all(v == 0 for v in vec):
        raise ValueError("zero vector")
    return vec


@lru_cache(maxsize=2048)
def _embed_query_cached(text: str):
    with _lock:
        with torch.no_grad():
            vec = _model.encode(
                [text],
                normalize_embeddings=True,
                batch_size=1,
                show_progress_bar=False,
                convert_to_numpy=True
            )[0]
    return tuple(_validate(vec.tolist()))


def embed_query(
    query: str,
    parsed: Dict[str, Any] = None,
    user_ctx: Optional[Dict[str, Any]] = None
) -> List[float]:
    try:
        text = build_query_text(query, parsed, user_ctx)
        vec = list(_embed_query_cached(text))

        logger.info({
            "type": "embed_query",
            "dim": len(vec),
            "device": DEVICE,
        })

        return vec

    except Exception as e:
        logger.error({
            "type": "embed_query_error",
            "error": str(e)
        })
        return []


def embed_batch(recipes: List[Any]) -> List[List[float]]:
    if not recipes:
        return []

    texts = []
    valid_index = []

    for i, r in enumerate(recipes):
        if isinstance(r, dict):
            t = build_doc_text(r)
        else:
            t = _normalize(r)

        if t:
            texts.append(t)
            valid_index.append(i)

    if not texts:
        return []

    try:
        with _lock:
            with torch.no_grad():
                vecs = _model.encode(
                    texts,
                    normalize_embeddings=True,
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    convert_to_numpy=True
                )

        out = [None] * len(recipes)

        for idx, v in zip(valid_index, vecs):
            try:
                out[idx] = _validate(v.tolist())
            except Exception:
                out[idx] = None

        final = [v for v in out if v]

        if not final:
            logger.warning({
                "type": "embed_batch_empty",
                "reason": "all_zero_or_invalid"
            })

        logger.info({
            "type": "embed_batch",
            "batch_size": len(final),
            "device": DEVICE,
        })

        return final

    except Exception as e:
        logger.error({
            "type": "embed_batch_error",
            "error": str(e)
        })
        return []