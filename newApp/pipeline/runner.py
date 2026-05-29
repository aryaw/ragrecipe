from typing import List, Dict, Any, Optional
import re
import logging
import time
import hashlib

from newApp.infra.db.mysql import fetch_recipes_batch
from newApp.infra.db.pg import get_pg_conn, insert_recipe
from newApp.pipeline.cleaner import (
    parse_ingredients,
    parse_steps,
    extract_semantic_features,
    build_semantic_text,
    validate_semantic_quality
)
from newApp.pipeline.embedder import embed_batch

logger = logging.getLogger("etl_metrics")

BATCH_SIZE = 200
MAX_EMPTY_STREAK = 5
MIN_BATCH_INSERT = 5


def _clean(text: Any) -> str:
    if not text:
        return ""

    t = str(text).lower()

    t = re.sub(r"<script.*?>.*?</script>", " ", t, flags=re.I | re.S)
    t = re.sub(r"<style.*?>.*?</style>", " ", t, flags=re.I | re.S)
    t = re.sub(r"<[^>]+>", " ", t)

    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"www\.\S+", " ", t)

    t = re.sub(r"u00[a-f0-9]{2}", " ", t)

    t = re.sub(r"[^a-z0-9\s]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t)

    return t.strip()


def _hash_key(title: str, ingredients: List[Dict[str, Any]]) -> str:
    base = (title or "") + " " + " ".join(i.get("item", "") for i in ingredients[:5])
    return hashlib.md5(base.encode()).hexdigest()


def _dynamic_validate(
    semantic_text: str,
    title: str,
    ingredients: List[Dict[str, Any]],
    user_ctx: Dict[str, Any]
) -> bool:
    if not semantic_text or len(semantic_text.split()) < 6:
        return False

    if not title or len(title) < 3:
        return False

    if not ingredients:
        return False

    if user_ctx.get("strict_mode"):
        if len(semantic_text.split()) < 12:
            return False

    return True


def _transform(row: Dict[str, Any], user_ctx: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    title = _clean(row.get("recipe_name") or row.get("title"))
    description = _clean(row.get("recipe_descr") or row.get("description"))

    ingredients_struct = parse_ingredients(
        row.get("ingredients_new") or row.get("ingredients")
    )

    steps_struct = parse_steps(
        row.get("steps_new") or row.get("steps")
    )

    steps_clean = [_clean(s) for s in steps_struct if s]

    semantic_text = build_semantic_text(
        title,
        description,
        ingredients_struct,
        steps_clean
    )

    if not validate_semantic_quality(semantic_text, title, description):
        if not _dynamic_validate(semantic_text, title, ingredients_struct, user_ctx):
            return None

    semantic = extract_semantic_features(ingredients_struct, steps_clean, user_ctx)

    return {
        "id": row.get("id"),
        "title": title,
        "description": description,
        "ingredients": ingredients_struct,
        "ingredients_new": ingredients_struct,
        "steps": steps_clean,
        "cook_time": int(row.get("recipe_time") or 0),
        "protein": float(row.get("protein") or 0),
        "calories": float(row.get("calorie") or 0),
        "portion": int(row.get("recipe_portion") or 1),
        "carbs": float(row.get("carbohydrate") or 0),
        "fat": float(row.get("fat") or 0),
        "fibre": float(row.get("fibre") or 0),
        "methods": semantic.get("methods", []),
        "ingredients_tokens": semantic.get("tokens", []),
        "steps_tokens": semantic.get("tokens", []),
        "diet_flags": semantic.get("flags", {}),
        "semantic_text": semantic_text,
        "embedding_dev": None,
        "_dedup_key": _hash_key(title, ingredients_struct),
    }


def _fallback_embeddings(n: int, dim: int = 1024):
    return [[0.0] * dim for _ in range(n)]


def _deduplicate(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []

    for r in batch:
        k = r.get("_dedup_key")
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(r)

    return out


def run_pipeline(
    start_id: int = 0,
    limit: int = BATCH_SIZE,
    user_ctx: Optional[Dict[str, Any]] = None,
):
    start_total = time.time()

    user_ctx = user_ctx or {}

    logger.info({
        "type": "etl_start",
        "start_id": start_id,
        "limit": limit,
        "ctx": user_ctx
    })

    pg_conn = get_pg_conn()

    last_id = start_id
    prev_last_id = -1

    total_processed = 0
    total_inserted = 0
    empty_streak = 0

    try:
        while True:
            batch_start = time.time()

            rows = fetch_recipes_batch(
                last_id=last_id,
                limit=limit,
                user_ctx=user_ctx,
            )

            if not rows:
                empty_streak += 1
                if empty_streak >= MAX_EMPTY_STREAK:
                    break
                time.sleep(0.2)
                continue

            empty_streak = 0

            if rows[-1]["id"] == prev_last_id:
                break

            prev_last_id = rows[-1]["id"]

            transformed: List[Dict[str, Any]] = []

            for r in rows:
                tr = _transform(r, user_ctx)
                if tr:
                    transformed.append(tr)

            transformed = _deduplicate(transformed)

            if not transformed:
                last_id = rows[-1]["id"]
                continue

            vecs = embed_batch(transformed)

            if not vecs or len(vecs) != len(transformed):
                vecs = _fallback_embeddings(len(transformed))

            for r, v in zip(transformed, vecs):
                r["embedding_dev"] = v

            inserted = 0

            with pg_conn:
                for r in transformed:
                    vec = r.get("embedding_dev")
                    if not vec or all(x == 0 for x in vec):
                        continue
                    try:
                        insert_recipe(pg_conn, r)
                        inserted += 1
                    except Exception:
                        continue

            if inserted < MIN_BATCH_INSERT:
                for r in transformed[:MIN_BATCH_INSERT]:
                    try:
                        insert_recipe(pg_conn, r)
                        inserted += 1
                    except Exception:
                        continue

            total_processed += len(rows)
            total_inserted += inserted

            logger.info({
                "type": "etl_batch",
                "processed": len(rows),
                "transformed": len(transformed),
                "inserted": inserted,
                "time_sec": round(time.time() - batch_start, 4),
            })

            last_id = rows[-1]["id"]

    finally:
        try:
            pg_conn.close()
        except Exception:
            pass

    logger.info({
        "type": "etl_total",
        "total_processed": total_processed,
        "total_inserted": total_inserted,
        "time_sec": round(time.time() - start_total, 4),
    })