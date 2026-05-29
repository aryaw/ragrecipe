from typing import Dict, Any, List, Optional
import psycopg2
from psycopg2.extras import RealDictCursor, Json
import logging
import time
import re

from newApp.config.settings import PG_CONFIG

logger = logging.getLogger("pg_metrics")


def _vector_literal(vec: Optional[List[float]]) -> Optional[str]:
    if not vec:
        return None
    try:
        return "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]"
    except Exception:
        return None


def _safe_text(x):
    if not x:
        return ""
    if isinstance(x, dict):
        return str(x.get("text") or x.get("name") or x.get("item") or "")
    if isinstance(x, list):
        out = []
        for i in x:
            if isinstance(i, dict):
                val = i.get("text") or i.get("name") or i.get("item")
                if val:
                    out.append(str(val))
            else:
                out.append(str(i))
        return " ".join(out)
    return str(x)


def _normalize(text: str) -> str:
    t = str(text or "").lower()
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"www\.\S+", " ", t)
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t, flags=re.UNICODE)
    return t.strip()


def get_pg_conn():
    start = time.time()
    conn = psycopg2.connect(
        host=PG_CONFIG.get("host"),
        port=int(PG_CONFIG.get("port", 5432)),
        user=PG_CONFIG.get("user"),
        password=PG_CONFIG.get("password"),
        dbname=PG_CONFIG.get("dbname"),
        cursor_factory=RealDictCursor,
    )
    logger.info({
        "type": "pg_conn",
        "status": "connected",
        "time_sec": round(time.time() - start, 4),
    })
    return conn


def _adaptive_limit(parsed: Dict[str, Any], top_k: int) -> int:
    base = max(top_k * 8, 120)

    if parsed:
        if parsed.get("strict_mode"):
            base *= 1.4
        if parsed.get("high_protein") or parsed.get("diet"):
            base *= 1.3
        if parsed.get("forbidden_ingredients"):
            base *= 1.5
        if parsed.get("max_cook_time"):
            base *= 1.2

    return min(int(base), 1500)


def _expand_terms(parsed: Dict[str, Any], user_ctx: Optional[Dict[str, Any]]) -> List[str]:
    terms = set()

    for k in ["prefer_ingredients", "forbidden_ingredients", "avoid_ingredients"]:
        for v in parsed.get(k) or []:
            if v:
                terms.add(str(v).lower())

    if parsed.get("high_protein"):
        terms.update(["protein", "high protein"])

    if parsed.get("gluten_free"):
        terms.update(["gluten", "flour", "tepung"])

    if user_ctx:
        for k in ["likes", "preferences", "history"]:
            for v in user_ctx.get(k) or []:
                if v:
                    terms.add(str(v).lower())

    return list(terms)


def _apply_soft_filter(rows: List[Dict[str, Any]], parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    if not rows:
        return []

    def ok(r):
        text = _normalize(
            _safe_text(r.get("title")) + " " +
            _safe_text(r.get("description")) + " " +
            _safe_text(r.get("ingredients")) + " " +
            _safe_text(r.get("steps"))
        )

        forbidden = parsed.get("forbidden_ingredients") or []
        if forbidden and any(f in text for f in forbidden):
            return False

        if parsed.get("max_cook_time"):
            try:
                if int(r.get("cook_time") or 0) > int(parsed["max_cook_time"]) * 1.8:
                    return False
            except Exception:
                pass

        return True

    filtered = [r for r in rows if ok(r)]
    return filtered if filtered else rows


def search_similar(
    vec: List[float],
    parsed: dict,
    top_k: int = 20,
    user_ctx: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    if not vec:
        return []

    vec_lit = _vector_literal(vec)
    if not vec_lit:
        return []

    parsed = parsed or {}
    user_ctx = user_ctx or {}

    limit = _adaptive_limit(parsed, top_k)
    lexical_terms = _expand_terms(parsed, user_ctx)

    conn = get_pg_conn()
    start = time.time()

    try:
        with conn.cursor() as cur:
            if lexical_terms:
                cur.execute(
                    """
                    SELECT
                        id, title, description,
                        ingredients_new, steps,
                        cook_time, protein, calories,
                        carbs, fat, fibre,
                        1 - (embedding_dev <=> %s::vector) AS similarity,
                        (
                            SELECT COUNT(*) FROM unnest(%s::text[]) t
                            WHERE LOWER(title) LIKE '%%' || t || '%%'
                               OR LOWER(description) LIKE '%%' || t || '%%'
                        ) AS lexical_score
                    FROM recipe_embeddings
                    WHERE embedding_dev IS NOT NULL
                    ORDER BY embedding_dev <=> %s::vector
                    LIMIT %s
                    """,
                    [vec_lit, lexical_terms, vec_lit, limit]
                )
            else:
                cur.execute(
                    """
                    SELECT
                        id, title, description,
                        ingredients_new, steps,
                        cook_time, protein, calories,
                        carbs, fat, fibre,
                        1 - (embedding_dev <=> %s::vector) AS similarity,
                        0 AS lexical_score
                    FROM recipe_embeddings
                    WHERE embedding_dev IS NOT NULL
                    ORDER BY embedding_dev <=> %s::vector
                    LIMIT %s
                    """,
                    [vec_lit, vec_lit, limit]
                )

            rows = cur.fetchall() or []

        logger.info({
            "type": "pg_search",
            "returned": len(rows),
            "limit": limit,
            "time_sec": round(time.time() - start, 4),
        })

        if not rows:
            return []

        results = []

        for r in rows:
            if not isinstance(r, dict):
                continue

            sim = float(r.get("similarity") or 0)
            lex = float(r.get("lexical_score") or 0)

            hybrid = (sim * 1.2) + (lex * 0.4)

            results.append({
                "id": r.get("id"),
                "title": r.get("title") or "",
                "description": r.get("description") or "",
                "ingredients": r.get("ingredients_new") or [],
                "steps": r.get("steps") or [],
                "cook_time": r.get("cook_time") or 0,
                "protein": r.get("protein") or 0,
                "calories": r.get("calories") or 0,
                "carbs": r.get("carbs") or 0,
                "fat": r.get("fat") or 0,
                "fibre": r.get("fibre") or 0,
                "similarity": sim,
                "_score": hybrid,
            })

        results = _apply_soft_filter(results, parsed)

        if not results:
            return rows[: max(top_k, 20)]

        results.sort(key=lambda x: x["_score"], reverse=True)

        return results[: max(top_k * 3, 30)]

    except Exception as e:
        logger.error({
            "type": "pg_search",
            "error": str(e)
        })
        return []
    finally:
        conn.close()


def insert_recipe(conn, r: Dict[str, Any]):
    vec = _vector_literal(r.get("embedding_dev"))
    if not vec:
        return

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO recipe_embeddings (
                id, title, slug, description,
                ingredients, ingredients_new, steps,
                cook_time, protein, calories, portion,
                carbs, fat, fibre,
                embedding_dev
            )
            VALUES (
                %s,%s,%s,%s,
                %s::jsonb,%s::jsonb,%s::jsonb,
                %s,%s,%s,%s,
                %s,%s,%s,
                %s::vector
            )
            ON CONFLICT (id) DO UPDATE SET
                title = EXCLUDED.title,
                slug = EXCLUDED.slug,
                description = EXCLUDED.description,
                ingredients = EXCLUDED.ingredients,
                ingredients_new = EXCLUDED.ingredients_new,
                steps = EXCLUDED.steps,
                cook_time = EXCLUDED.cook_time,
                protein = EXCLUDED.protein,
                calories = EXCLUDED.calories,
                portion = EXCLUDED.portion,
                carbs = EXCLUDED.carbs,
                fat = EXCLUDED.fat,
                fibre = EXCLUDED.fibre,
                embedding_dev = EXCLUDED.embedding_dev
            """,
            (
                r.get("id"),
                r.get("title"),
                r.get("slug"),
                r.get("description"),
                Json(r.get("ingredients") or []),
                Json(r.get("ingredients_new") or []),
                Json(r.get("steps") or []),
                r.get("cook_time"),
                r.get("protein"),
                r.get("calories"),
                r.get("portion"),
                r.get("carbs"),
                r.get("fat"),
                r.get("fibre"),
                vec,
            )
        )


def bulk_insert(recipes: List[Dict[str, Any]]):
    if not recipes:
        return

    conn = get_pg_conn()
    start = time.time()

    inserted = 0
    seen = set()

    try:
        with conn:
            for r in recipes:
                rid = r.get("id")
                title = (r.get("title") or "").strip().lower()

                key = (rid, title)

                if not rid or key in seen:
                    continue

                seen.add(key)

                try:
                    vec = _vector_literal(r.get("embedding_dev"))
                    if not vec:
                        continue
                    insert_recipe(conn, r)
                    inserted += 1
                except Exception:
                    continue

        logger.info({
            "type": "pg_bulk_insert",
            "input": len(recipes),
            "inserted": inserted,
            "time_sec": round(time.time() - start, 4),
        })

    except Exception as e:
        logger.error({
            "type": "pg_bulk_insert",
            "error": str(e),
        })
        conn.rollback()
    finally:
        conn.close()