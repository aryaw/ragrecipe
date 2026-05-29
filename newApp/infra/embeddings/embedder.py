import os
import time
import threading
import logging
from functools import lru_cache
from typing import List, Dict, Any, Optional

import torch
from sentence_transformers import SentenceTransformer

from newApp.config.ingredients import (
    normalize_text,
    expand_terms,
    build_constraint_set,
)

logger = logging.getLogger("embedding_metrics")

HF_HOME = os.getenv("HF_HOME", "./models/hf")
os.environ["HF_HOME"] = HF_HOME

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EXPECTED_DIM = int(os.getenv("EMBEDDING_DIM", 1024))
BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", 32))

FORCE_CPU = os.getenv("EMBEDDING_DEVICE", "cpu").lower() == "cpu"


def _detect_device():
    if FORCE_CPU:
        return "cpu"
    if torch.cuda.is_available():
        try:
            _ = torch.zeros(1).cuda()
            return "cuda"
        except Exception:
            return "cpu"
    return "cpu"


DEVICE = _detect_device()
torch.set_num_threads(int(os.getenv("TORCH_THREADS", 4)))

_model = None
_lock = threading.Lock()


def _load_model(device: str):
    return SentenceTransformer(
        MODEL_NAME,
        device=device,
        cache_folder=HF_HOME
    )


def _get_model():
    global _model, DEVICE

    if _model:
        return _model

    try:
        _model = _load_model(DEVICE)
        logger.info({"type": "embed_model", "device": DEVICE})
    except Exception:
        DEVICE = "cpu"
        _model = _load_model("cpu")
        logger.warning({"type": "embed_model_fallback", "device": "cpu"})

    return _model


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


def _safe_join(arr):
    return " ".join(_safe_list(arr))


def _clean(text: Any) -> str:
    if not text:
        return ""
    t = str(text).lower()
    t = " ".join(normalize_text(t))
    return t.strip()


def _extract_dynamic(parsed: Dict[str, Any], user_ctx: Optional[Dict[str, Any]] = None) -> str:
    constraints = build_constraint_set(user_ctx or {}, parsed or {})

    dynamic = set()

    for k in ["prefer_ingredients", "avoid_ingredients", "allergies"]:
        for v in (parsed.get(k) or []) + (user_ctx or {}).get(k, []):
            if v:
                dynamic.add(str(v))

    dynamic |= set(constraints.get("hard", set()))
    dynamic |= set(constraints.get("soft", set()))

    return " ".join(expand_terms(list(dynamic)))


def build_query_text(query: str, parsed=None, user_ctx=None) -> str:
    base = _clean(query)
    dynamic = _extract_dynamic(parsed or {}, user_ctx)

    text = f"{base} {dynamic}".strip()

    if len(text.split()) < 3:
        text = "food recipe cooking"

    return text


def _validate(vec: List[float]) -> List[float]:
    if len(vec) != EXPECTED_DIM:
        raise ValueError("dim mismatch")
    if all(v == 0 for v in vec):
        raise ValueError("zero vector")
    return vec


def _encode_safe(texts: List[str]):
    global DEVICE, _model

    try:
        with torch.no_grad():
            return _model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=min(len(texts), BATCH_SIZE),
                show_progress_bar=False,
                convert_to_numpy=True
            )
    except Exception:
        DEVICE = "cpu"
        _model = _load_model("cpu")
        with torch.no_grad():
            return _model.encode(
                texts,
                normalize_embeddings=True,
                batch_size=min(len(texts), BATCH_SIZE),
                show_progress_bar=False,
                convert_to_numpy=True
            )


@lru_cache(maxsize=2048)
def _embed_query_cached(text: str):
    model = _get_model()
    with _lock:
        vec = _encode_safe([text])[0]
    return tuple(_validate(vec.tolist()))


def embed_query(query: str, parsed=None, user_ctx=None) -> List[float]:
    start = time.time()
    try:
        text = build_query_text(query, parsed, user_ctx)
        vec = list(_embed_query_cached(text))

        logger.info({
            "type": "embed_query",
            "dim": len(vec),
            "device": DEVICE,
            "time_sec": round(time.time() - start, 4),
        })

        return vec

    except Exception as e:
        logger.error({"type": "embed_query_error", "error": str(e)})
        return []


def embed_batch(recipes: List[Dict[str, Any]]) -> List[List[float]]:
    start = time.time()

    if not recipes:
        return []

    try:
        texts = []
        valid_idx = []

        for i, r in enumerate(recipes):
            text = _clean(
                (r.get("semantic_text") or "") + " " +
                (r.get("title") or r.get("recipe_name") or "") + " " +
                (r.get("description") or r.get("recipe_descr") or "") + " " +
                _safe_join(r.get("ingredients") or r.get("ingredients_new")) + " " +
                _safe_join(r.get("steps") or r.get("steps_new"))
            )

            if text and len(text.split()) >= 5:
                texts.append(text)
                valid_idx.append(i)

        if not texts:
            return []

        vecs = _encode_safe(texts)

        out = [None] * len(recipes)

        for i, v in zip(valid_idx, vecs):
            try:
                out[i] = _validate(v.tolist())
            except Exception:
                out[i] = None

        final = [v for v in out if v]

        logger.info({
            "type": "embed_batch",
            "input": len(recipes),
            "output": len(final),
            "device": DEVICE,
            "time_sec": round(time.time() - start, 4),
        })

        return final

    except Exception as e:
        logger.error({"type": "embed_batch_error", "error": str(e)})
        return []