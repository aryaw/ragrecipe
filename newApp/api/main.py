import asyncio
import logging
import time
import uuid
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from pathlib import Path
from typing import Dict, Any

from newApp.services.recommendation_service import generate_recommendations
from newApp.pipeline.runner import run_pipeline
from newApp.utils.logger import setup_logger

setup_logger()

logger = logging.getLogger("api")
metrics_logger = logging.getLogger("api_metrics")

app = FastAPI(title="RAG Recipe API", version="5.0.0")

BASE_DIR = Path(__file__).resolve().parent.parent

semaphore = asyncio.Semaphore(5)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)

    class Config:
        extra = "ignore"


@app.get("/")
def root():
    return {
        "status": "ok",
        "service": "newApp",
        "version": "5.0.0"
    }


@app.post("/etl/run")
def run_etl(bg: BackgroundTasks):
    try:
        bg.add_task(run_pipeline)
        logger.info({"type": "etl_triggered"})
        return {"status": "etl_started"}
    except Exception as e:
        logger.error({"type": "etl_error", "error": str(e)})
        raise HTTPException(status_code=500, detail="failed to start etl")


async def run_with_limit(fn, *args, **kwargs):
    async with semaphore:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, fn, *args, **kwargs)


def _dynamic_top_k(query: str) -> int:
    q = (query or "").lower()
    k = 20
    if "meal plan" in q or "plan" in q:
        k = 30
    if any(x in q for x in ["7 day", "7day", "weekly"]):
        k = 40
    if any(x in q for x in ["high protein", "gluten", "diet", "allergy"]):
        k += 10
    return min(max(k, 10), 60)


def _fallback_results(query: str, top_k: int) -> Dict[str, Any]:
    return {
        "results": [],
        "plan": None,
        "metrics": {
            "type": "fallback",
            "query": query,
            "top_k": top_k,
            "fallback": True
        }
    }


def _ensure_not_empty(results: Dict[str, Any], query: str, top_k: int) -> Dict[str, Any]:
    if not isinstance(results, dict):
        return _fallback_results(query, top_k)
    arr = results.get("results") or []
    plan = results.get("plan")
    if arr or plan:
        return results
    return _fallback_results(query, top_k)


async def _execute_query(q: str, top_k: int):
    return await run_with_limit(generate_recommendations, q)


@app.post("/query")
async def query(req: QueryRequest):
    request_id = str(uuid.uuid4())
    start = time.time()

    try:
        q = req.query.strip()
        if not q:
            raise HTTPException(status_code=400, detail="query is empty")

        top_k = _dynamic_top_k(q)

        logger.info({
            "type": "query_start",
            "request_id": request_id,
            "query": q,
            "top_k": top_k
        })

        results = await _execute_query(q, top_k)

        results = _ensure_not_empty(results, q, top_k)

        latency = time.time() - start

        metrics_logger.info({
            "type": "api_query",
            "request_id": request_id,
            "query": q,
            "top_k": top_k,
            "latency_sec": round(latency, 4),
            "has_results": bool(results.get("results")),
            "result_count": len(results.get("results") or []),
            "fallback": results.get("metrics", {}).get("fallback", False)
        })

        return {
            "request_id": request_id,
            "query": q,
            "results": results
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error({
            "type": "query_error",
            "request_id": request_id,
            "error": str(e)
        })
        raise HTTPException(status_code=500, detail="internal server error")


@app.get("/fe", include_in_schema=False)
def serve_fe():
    path = BASE_DIR / "web" / "index.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="frontend not found")
    return FileResponse(path)