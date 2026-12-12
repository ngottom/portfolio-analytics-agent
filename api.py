"""Production-ready REST API for the Portfolio Analytics Agent."""

import logging
import sqlite3
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from agent import PortfolioAgent
from evaluate import (
    compare_exposure,
    compare_list,
    compare_single_value,
    compare_table,
    get_expected_exposure,
    get_expected_sql_results,
    load_ground_truth,
)
from exposure_tool import (
    cache_info as exposure_cache_info,
    calculate_sector_exposure,
    clear_cache as clear_exposure_cache,
    format_exposure,
)
from init_db import TABLES, init_db
from sql_tool import (
    DB_PATH,
    cache_info as sql_cache_info,
    clear_cache as clear_sql_cache,
    run_sql_query,
)

load_dotenv()

logger = logging.getLogger("api")

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str = Field(
        ..., min_length=1, max_length=1000, description="Natural language question about portfolio data"
    )


class SectorExposure(BaseModel):
    sector: str
    weight: float
    percentage: float


class ExposureResult(BaseModel):
    portfolio_name: str
    exposures: list[SectorExposure]
    total_equity_weight: float


class QueryResult(BaseModel):
    request_id: str
    question: str
    tool: str
    sql: Optional[str] = None
    results: Optional[list[dict]] = None
    exposure: Optional[ExposureResult] = None
    formatted: str
    timestamp: datetime


class HealthResponse(BaseModel):
    status: str
    database: str
    tables: Optional[int] = None
    total_rows: Optional[int] = None
    timestamp: datetime


class EvalQuestionResult(BaseModel):
    id: int
    question: str
    type: str
    difficulty: str
    tool_correct: bool
    passed: bool
    error: Optional[str] = None
    elapsed_seconds: float


class EvaluationResult(BaseModel):
    total: int
    passed: int
    routing_accuracy: float
    result_accuracy: float
    results: list[EvalQuestionResult]
    timestamp: datetime


class CacheInfo(BaseModel):
    classification_cache_size: int
    sql_cache_size: int
    exposure_cache_size: int


class CacheClearResponse(BaseModel):
    message: str
    cleared: CacheInfo


# ---------------------------------------------------------------------------
# Application state
# ---------------------------------------------------------------------------

agent: Optional[PortfolioAgent] = None


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    db_path = DB_PATH
    if not db_path.exists():
        logger.info("Database not found, initializing...")
        init_db(db_path)
    else:
        logger.info("Database found at %s", db_path)

    agent = PortfolioAgent()
    logger.info("PortfolioAgent initialized")

    yield

    logger.info("Shutting down API")
    agent = None


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Portfolio Analytics API",
    description="AI-powered portfolio analytics with text-to-SQL and sector exposure tools",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/", include_in_schema=False)
def root():
    """Redirect to the interactive API docs."""
    return RedirectResponse(url="/docs")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


@app.middleware("http")
async def request_id_and_logging(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start = time.time()
    logger.info("Request %s: %s %s", request_id, request.method, request.url.path)

    response: Response = await call_next(request)

    elapsed = time.time() - start
    logger.info("Request %s: %d in %.3fs", request_id, response.status_code, elapsed)
    response.headers["X-Request-ID"] = request_id
    return response


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled exception in request %s", request_id)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Check API and database health."""
    try:
        uri = f"file:{DB_PATH}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        tables_count = 0
        total_rows = 0
        for table in TABLES:
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            tables_count += 1
            total_rows += count
        conn.close()
        return HealthResponse(
            status="healthy",
            database="connected",
            tables=tables_count,
            total_rows=total_rows,
            timestamp=datetime.now(timezone.utc),
        )
    except Exception as e:
        return HealthResponse(
            status="unhealthy",
            database=f"unavailable: {e}",
            timestamp=datetime.now(timezone.utc),
        )


@app.post("/query", response_model=QueryResult)
def query(request: Request, body: QueryRequest):
    """Accept a natural language question and return structured results."""
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    question = body.question.strip()

    try:
        classification = agent._classify(question)
        tool = classification.get("tool")

        if tool == "exposure_calculator":
            portfolio_name = classification.get("portfolio_name", "")
            if not portfolio_name:
                raise HTTPException(
                    status_code=422,
                    detail="Exposure calculator requires a portfolio name, but none was extracted.",
                )
            result = calculate_sector_exposure(portfolio_name)
            formatted = format_exposure(result)
            return QueryResult(
                request_id=request_id,
                question=question,
                tool="exposure_calculator",
                exposure=ExposureResult(**result),
                formatted=formatted,
                timestamp=datetime.now(timezone.utc),
            )
        else:
            result = run_sql_query(question)
            return QueryResult(
                request_id=request_id,
                question=question,
                tool="text2sql",
                sql=result["sql"],
                results=result["results"],
                formatted=result["formatted"],
                timestamp=datetime.now(timezone.utc),
            )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/exposure/{portfolio_name}", response_model=ExposureResult)
def get_exposure(portfolio_name: str):
    """Calculate sector exposure for a specific portfolio (equities only)."""
    try:
        result = calculate_sector_exposure(portfolio_name)
        if not result["exposures"]:
            raise HTTPException(
                status_code=404,
                detail=f"No equity holdings found for portfolio '{portfolio_name}'.",
            )
        return ExposureResult(**result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/evaluate", response_model=EvaluationResult)
def run_evaluation():
    """Run the 10-question evaluation suite and return structured results."""
    questions = load_ground_truth()
    eval_results = []

    for gt in questions:
        qid = gt["id"]
        qtype = gt["type"]
        question = gt["question"]
        result_type = gt["ground_truth"].get("expected_result_type", "")
        difficulty = gt.get("difficulty", "unknown")

        start = time.time()
        error_msg = None
        tool_correct = False
        passed = False

        try:
            classification = agent._classify(question)

            if qtype == "text2sql":
                tool_correct = classification.get("tool") == "text2sql"
                agent_result = run_sql_query(question)
                agent_data = agent_result["results"]
                expected_data = get_expected_sql_results(gt)

                if result_type == "single_value":
                    passed = compare_single_value(expected_data, agent_data)
                elif result_type == "list":
                    passed = compare_list(expected_data, agent_data)
                elif result_type == "table":
                    passed = compare_table(expected_data, agent_data)

            elif qtype == "exposure_calculator":
                tool_correct = classification.get("tool") == "exposure_calculator"
                portfolio_name = classification.get("portfolio_name", "")
                agent_exposure = calculate_sector_exposure(portfolio_name)
                expected_exposure = get_expected_exposure(gt)
                passed = compare_exposure(expected_exposure, agent_exposure)

        except Exception as e:
            error_msg = str(e)

        elapsed = time.time() - start
        eval_results.append(
            EvalQuestionResult(
                id=qid,
                question=question,
                type=qtype,
                difficulty=difficulty,
                tool_correct=tool_correct,
                passed=passed,
                error=error_msg,
                elapsed_seconds=round(elapsed, 3),
            )
        )

    total = len(eval_results)
    passed_count = sum(1 for r in eval_results if r.passed)
    routed_count = sum(1 for r in eval_results if r.tool_correct)

    return EvaluationResult(
        total=total,
        passed=passed_count,
        routing_accuracy=round(routed_count / total * 100, 1) if total else 0,
        result_accuracy=round(passed_count / total * 100, 1) if total else 0,
        results=eval_results,
        timestamp=datetime.now(timezone.utc),
    )


@app.delete("/cache", response_model=CacheClearResponse)
def clear_caches():
    """Clear all caches (classification, SQL query, exposure)."""
    before = CacheInfo(
        classification_cache_size=agent.cache_info()["classification_cache_size"],
        sql_cache_size=sql_cache_info()["size"],
        exposure_cache_size=exposure_cache_info()["size"],
    )

    agent.clear_cache()
    clear_sql_cache()
    clear_exposure_cache()

    return CacheClearResponse(message="All caches cleared successfully", cleared=before)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
