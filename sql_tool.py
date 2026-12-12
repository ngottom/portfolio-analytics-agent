import logging
import re
import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv()

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "portfolio_database.db"
SCHEMA_PATH = Path(__file__).parent / "database_schema.sql"

# Query result cache: (question, db_path) -> result dict
_query_cache: dict[tuple, dict] = {}


def clear_cache() -> None:
    """Clear the SQL query cache."""
    _query_cache.clear()
    logger.info("SQL query cache cleared")


def cache_info() -> dict:
    """Return cache statistics."""
    return {"size": len(_query_cache)}

SYSTEM_PROMPT = """\
You are a SQL expert. Given a SQLite database schema and a natural language question, \
generate a single SQL query that answers the question.

Rules:
- Return ONLY the SQL query, no explanation, no markdown fences.
- Use SQLite syntax.
- Asset types are 'Stock' or 'Bond'.
- Portfolio statuses are 'Active' or 'Passive'.
- Use JOINs when relating tables (e.g., securities.sector_id → sectors.sector_id).
- For percentage calculations, cast to REAL before dividing.
- Use ROUND() for readable numeric output.
"""


def _load_schema() -> str:
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Database schema file not found: {SCHEMA_PATH}")
    return SCHEMA_PATH.read_text()


def _generate_sql(question: str, schema: str) -> str:
    """Send the question + schema to Gemini and get back a SQL query."""
    logger.info("Generating SQL for question: %s", question)
    client = genai.Client()
    prompt = f"Database schema:\n{schema}\n\nQuestion: {question}"
    try:
        response = client.models.generate_content(
            model="gemini-3.1-flash-lite-preview",
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
    except Exception as e:
        logger.error("Gemini API error during SQL generation: %s", e)
        raise RuntimeError(f"Failed to generate SQL (API error): {e}") from e

    raw = response.text.strip()
    if not raw:
        raise ValueError("LLM returned an empty response when generating SQL.")
    logger.debug("Raw LLM response: %s", raw)
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:sql)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    sql = raw.strip()
    if not sql:
        raise ValueError("LLM response contained no SQL after stripping markdown fences.")
    logger.info("Generated SQL: %s", sql)
    return sql


class UnsafeSQLError(ValueError):
    """Raised when generated SQL contains disallowed statements."""


# Disallowed SQL keywords that indicate write/DDL operations
_WRITE_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|REINDEX|VACUUM)\b",
    re.IGNORECASE,
)

MAX_ROWS = 500


def _validate_sql(sql: str) -> None:
    """Reject SQL that is not a read-only SELECT statement.

    Raises UnsafeSQLError for write/DDL statements or multiple statements.
    """
    stripped = sql.strip().rstrip(";")

    # Block multiple statements (semicolon-separated injection)
    if ";" in stripped:
        logger.warning("Blocked multi-statement SQL: %s", sql)
        raise UnsafeSQLError("Multiple SQL statements are not allowed.")

    # Must start with SELECT or WITH (for CTEs)
    if not re.match(r"^\s*(SELECT|WITH)\b", stripped, re.IGNORECASE):
        logger.warning("Blocked non-SELECT SQL: %s", stripped[:80])
        raise UnsafeSQLError(f"Only SELECT queries are allowed, got: {stripped[:40]}...")

    # Block write/DDL keywords even inside subqueries
    match = _WRITE_PATTERN.search(stripped)
    if match:
        logger.warning("Blocked SQL with disallowed keyword '%s': %s", match.group(0), sql)
        raise UnsafeSQLError(f"Disallowed SQL keyword: {match.group(0)}")


def _execute_sql(sql: str, db_path: Path | None = None) -> list[dict]:
    """Execute a read-only SQL query and return results as a list of dicts.

    Opens the database in read-only mode and validates the SQL before execution.
    """
    _validate_sql(sql)

    db_path = db_path or DB_PATH
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")
    logger.debug("Executing SQL against %s", db_path)
    # Open in read-only mode via URI to prevent accidental writes
    uri = f"file:{db_path}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchmany(MAX_ROWS)
        if not rows:
            logger.info("Query returned no results")
            return []
        columns = rows[0].keys()
        results = [dict(zip(columns, row)) for row in rows]
        logger.info("Query returned %d rows", len(results))
        return results
    finally:
        conn.close()


def _format_results(results: list[dict]) -> str:
    """Format query results into a readable string."""
    if not results:
        return "No results found."

    # Single value
    if len(results) == 1 and len(results[0]) == 1:
        return str(list(results[0].values())[0])

    # Single column list
    if len(results[0]) == 1:
        key = list(results[0].keys())[0]
        return ", ".join(str(r[key]) for r in results)

    # Table: header + rows
    columns = list(results[0].keys())
    col_widths = [len(c) for c in columns]
    for row in results:
        for i, col in enumerate(columns):
            col_widths[i] = max(col_widths[i], len(str(row[col])))

    header = " | ".join(c.ljust(col_widths[i]) for i, c in enumerate(columns))
    separator = "-+-".join("-" * w for w in col_widths)
    lines = [header, separator]
    for row in results:
        lines.append(
            " | ".join(str(row[c]).ljust(col_widths[i]) for i, c in enumerate(columns))
        )
    return "\n".join(lines)


def run_sql_query(question: str, db_path: Path | None = None) -> dict:
    """
    End-to-end: natural language question → SQL via Gemini → execute → results.

    Returns a dict with keys: question, sql, results (list[dict]), formatted (str).
    """
    if not question or not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    db_path = db_path or DB_PATH
    cache_key = (question, str(db_path))
    if cache_key in _query_cache:
        logger.info("SQL query cache hit for: %s", question)
        return _query_cache[cache_key]

    schema = _load_schema()
    sql = _generate_sql(question, schema)
    results = _execute_sql(sql, db_path)
    formatted = _format_results(results)
    result = {
        "question": question,
        "sql": sql,
        "results": results,
        "formatted": formatted,
    }
    _query_cache[cache_key] = result
    logger.info("SQL query result cached for: %s", question)
    return result


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "How many portfolios do we have in total?"
    out = run_sql_query(q)
    print(f"Question: {out['question']}")
    print(f"SQL: {out['sql']}")
    print(f"Result:\n{out['formatted']}")
