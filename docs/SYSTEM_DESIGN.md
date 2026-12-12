# Portfolio Analytics Agent — System Design Document

## Architecture Overview

The system is a natural language portfolio analytics agent built on a tool-routing pattern. A user submits a plain-English question, the agent classifies it, dispatches it to the correct tool, and returns a formatted answer. The system is served through both a REST API (FastAPI) and a chat-based UI (Streamlit).

```
User Question
     │
     ├─── Streamlit UI (app.py) ───┐
     │                             │
     ├─── REST API (api.py) ───────┤
     │                             ▼
     │                      ┌──────────┐    classify     ┌─────────────────┐
     └─────────────────────►│  Agent   │───────────────►│  Gemini LLM      │
                            │ agent.py │◄───────────────│  (routing)       │
                            └──────────┘    JSON route   └─────────────────┘
                                 │
                                 ├── tool = "text2sql"
                                 │       │
                                 │       ▼
                                 │   ┌──────────────┐   schema+question   ┌─────────────────┐
                                 │   │  SQL Tool    │──────────────────►  │  Gemini LLM      │
                                 │   │  sql_tool.py │◄──────────────────  │  (text-to-SQL)   │
                                 │   └──────────────┘   SQL query         └─────────────────┘
                                 │       │
                                 │       ├── _validate_sql() ── reject unsafe SQL
                                 │       │
                                 │       ▼ execute (read-only)
                                 │   ┌──────────────┐
                                 │   │   SQLite DB   │
                                 │   └──────────────┘
                                 │
                                 └── tool = "exposure_calculator"
                                         │
                                         ▼
                                     ┌──────────────────┐
                                     │ Exposure Tool     │──► SQLite DB
                                     │ exposure_tool.py  │
                                     └──────────────────┘
                                         │
                                         ▼
                                    Sector Exposure %
```

---

## Phase 1: Database Setup (`init_db.py`)

### Purpose
Initialize a SQLite database from the provided schema and CSV data files, producing a ready-to-query `portfolio_database.db`.

### How It Works

1. **Idempotent reset** — If `portfolio_database.db` already exists, it is deleted so every run starts from a clean state. This prevents duplicate-row errors or schema drift.
2. **Schema application** — Reads `database_schema.sql` in its entirety and executes it via `conn.executescript()`. This creates all 9 tables with their constraints, foreign keys, and indices in a single atomic operation.
3. **Dependency-ordered loading** — The `TABLES` list is ordered to satisfy foreign key constraints (e.g., `sectors` before `securities`, `portfolios` before `holdings`). Each CSV is loaded via `pandas.read_csv()` into a DataFrame, then inserted with `df.to_sql(table, conn, if_exists="append")`.
4. **Verification** — After each table load, a `SELECT COUNT(*)` is printed so the operator can confirm expected row counts (13 portfolios, 30 securities, 95 holdings, etc.).
5. **Foreign key enforcement** — `PRAGMA foreign_keys = ON` is set before any data is loaded, ensuring referential integrity violations are caught immediately rather than silently ignored.

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **Idempotency** | Database is deleted and recreated on every run, guaranteeing reproducible state |
| **Fail-fast** | Foreign keys enforced at load time; a bad CSV row raises immediately |
| **Separation of concerns** | Schema lives in `database_schema.sql` (declarative DDL), data in `data/*.csv`, loader logic in Python — each can be modified independently |
| **Dependency ordering** | Table load sequence mirrors the foreign key dependency graph |

### Data Model Summary

- **9 tables**: `sectors`, `securities`, `benchmarks`, `portfolios`, `holdings`, `transactions`, `historical_prices`, `portfolio_performance`, `risk_metrics`
- **Key relationships**: `sectors → securities` (via `sector_id`), `securities → holdings` (via `security_id`), `portfolios → holdings/transactions/performance/risk_metrics` (via `portfolio_id`)
- **Constraints**: `securities.asset_type` constrained to `'Stock'`/`'Bond'`; `holdings` has `UNIQUE(portfolio_id, security_id)`; bonds have `sector_id = NULL`
- **Indices**: 15 indices including composite indices for common join/filter patterns

---

## Phase 2: SQL Query Tool (`sql_tool.py`)

### Purpose
Translate a natural language question into a SQL query using the Gemini LLM, execute it against the SQLite database, and return structured results.

### How It Works

The pipeline has five stages:

1. **Schema loading** (`_load_schema`) — Reads the full `database_schema.sql` file as text. This is sent to the LLM verbatim so it has complete knowledge of table structures, column types, constraints, and relationships.

2. **SQL generation** (`_generate_sql`) — Constructs a prompt containing the schema and the user's question, then sends it to `gemini-3.1-flash-lite-preview` with a system prompt that enforces:
   - SQLite syntax only
   - Raw SQL output (no markdown fences, no explanations)
   - Domain-specific hints (asset types are `'Stock'`/`'Bond'`, statuses are `'Active'`/`'Passive'`)
   - Best practices (`JOIN` for relationships, `ROUND()` for readability, `CAST` to `REAL` for division)

   Temperature is set to `0.0` for deterministic output. A regex post-processor strips any residual markdown fences the model may include.

3. **Validation** (`_validate_sql`) — A defense-in-depth layer that rejects any SQL that is not a read-only query:
   - **Whitelist**: Only `SELECT` or `WITH` (CTEs) statements are allowed
   - **Blacklist**: Regex blocks write/DDL keywords (`INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `TRUNCATE`, `ATTACH`, `DETACH`, `PRAGMA`, `REINDEX`, `VACUUM`) — even inside subqueries
   - **Multi-statement injection**: Semicolons within the query body (after stripping a trailing one) are rejected
   - Raises `UnsafeSQLError` (a `ValueError` subclass) on any violation

4. **Execution** (`_execute_sql`) — Opens a **read-only** connection to `portfolio_database.db` via SQLite URI (`file:{path}?mode=ro`), executes the validated SQL, and returns results as a `list[dict]` using `sqlite3.Row` for named column access. Results are capped at `MAX_ROWS = 500`. The connection is always closed via `try/finally`.

5. **Formatting** (`_format_results`) — Adapts output to the result shape:
   - **Single value** (1 row, 1 column): returns the scalar as a string (e.g., `"13"`)
   - **List** (N rows, 1 column): returns comma-separated values (e.g., `"Fund A, Fund B, Fund C"`)
   - **Table** (N rows, M columns): returns an aligned ASCII table with headers and separator
   - **Empty**: returns `"No results found."`

### Caching

A module-level `_query_cache` dict stores results keyed by `(question, db_path)`. Repeated identical questions skip the entire LLM + execution pipeline. `clear_cache()` and `cache_info()` functions provide external control.

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **Schema-grounded generation** | The full DDL is included in every prompt, which grounds the LLM in the real table and column names |
| **Deterministic output** | `temperature=0.0` minimizes variation across runs for the same question |
| **SQL injection prevention** | `_validate_sql()` blocks all write/DDL operations and multi-statement injection before execution |
| **Read-only database access** | SQLite URI mode `?mode=ro` prevents accidental writes even if validation is bypassed |
| **Defense-in-depth parsing** | Regex stripping handles markdown fences even though the system prompt forbids them |
| **Resource safety** | Database connections are closed in `finally` blocks regardless of query success or failure |
| **Result limiting** | `MAX_ROWS = 500` prevents unbounded memory consumption from large result sets |
| **Adaptive formatting** | Output format is inferred from result shape rather than requiring the caller to specify it |
| **Separation of generation and execution** | SQL generation, validation, and execution are separate functions, allowing independent testing and reuse |

---

## Phase 3: Exposure Calculator (`exposure_tool.py`)

### Purpose
Compute sector exposure percentages for a given portfolio using only equity holdings. This is a deterministic calculation (no LLM involved) that implements a specific financial formula.

### How It Works

1. **Input validation** — Validates that the portfolio name is a non-empty string, then checks it against all portfolio names in the database. If not found, uses `difflib.get_close_matches()` to suggest the closest match (e.g., `"Tech Innovtion Fund"` → `"Did you mean 'Tech Innovation Fund'?"`).

2. **Single parameterized query** — A SQL query joins `holdings → portfolios → securities → sectors`, filtering to `asset_type = 'Stock'` and the target `portfolio_name`. It aggregates `SUM(h.current_weight)` grouped by `sector_name`, ordered by weight descending.

3. **Percentage computation** — In Python, the total equity weight is summed across all sector rows. Each sector's percentage is calculated as:
   ```
   sector_exposure_% = (sector_weight / total_equity_weight) * 100
   ```
   Weights are rounded to 4 decimal places; percentages to 2.

4. **Structured return** — Returns a dict with:
   - `portfolio_name`: the input name
   - `exposures`: list of `{sector, weight, percentage}` dicts sorted by percentage descending
   - `total_equity_weight`: the portfolio's total equity weight (rounded to 4 decimal places)

5. **Formatting** — `format_exposure()` renders the result as a human-readable breakdown with sector names, percentages, and total equity weight.

### Caching

A module-level `_exposure_cache` dict stores results keyed by `(portfolio_name, db_path)`. Repeated calls for the same portfolio skip the database query entirely. `clear_cache()` and `cache_info()` functions provide external control.

### Critical Business Rule: Bond Exclusion

The `WHERE s.asset_type = 'Stock'` clause is the core business rule. Bonds have `sector_id = NULL` in the data and must not participate in sector exposure calculations. The exposure formula operates exclusively on equities, using the `current_weight` column from the `holdings` table.

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **No LLM dependency** | Pure SQL + Python computation; deterministic and testable without API keys |
| **Parameterized queries** | Portfolio name is passed as a bind parameter (`?`), preventing SQL injection |
| **Fuzzy matching** | `difflib.get_close_matches()` suggests the closest portfolio name on typos, improving UX |
| **Domain correctness** | Bond exclusion via `asset_type = 'Stock'` and weight-based computation follow the specification exactly |
| **Graceful empty handling** | Returns an empty exposures list with `total_equity_weight: 0.0` if no equities are found |
| **Single responsibility** | Calculation logic and formatting are separate functions |

---

## Phase 4: Portfolio Agent (`agent.py`)

### Purpose
Serve as the unified entry point that accepts any natural language question, classifies it, routes it to the correct tool, and returns a formatted answer.

### How It Works

1. **Classification** (`_classify`) — The user's question is sent to `gemini-3.1-flash-lite-preview` with a system prompt that defines two tools:
   - `"text2sql"` — for database-answerable questions (counts, lists, aggregations, etc.)
   - `"exposure_calculator"` — only for questions specifically about sector exposure for a named portfolio

   The model returns a JSON object: either `{"tool": "text2sql"}` or `{"tool": "exposure_calculator", "portfolio_name": "..."}`. A regex post-processor strips any markdown fences, and `json.loads()` parses the response. Results are cached in an instance-level `_classify_cache` dict keyed by question text.

2. **Routing** (`ask`) — Based on the `tool` field:
   - `"exposure_calculator"`: extracts `portfolio_name` from the classification, calls `calculate_sector_exposure()`, and formats with `format_exposure()`
   - Anything else (default): passes the question to `run_sql_query()` and returns the formatted result

3. **CLI interface** — When run directly, accepts a question as command-line arguments and prints the answer.

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **LLM-based routing** | Classification is semantic rather than keyword-based, handling paraphrases and varied phrasing |
| **Structured contract** | The LLM returns JSON with a defined schema, enabling reliable programmatic parsing |
| **Classification caching** | Instance-level `_classify_cache` avoids redundant LLM calls for repeated questions |
| **Default fallback** | Unknown tool values fall through to `text2sql`, ensuring every question gets an answer attempt |
| **Parameter extraction** | Portfolio name extraction is handled by the same LLM call as classification, avoiding a second round trip |
| **Minimal coupling** | The agent imports tool functions but has no knowledge of their internals |
| **Temperature zero** | Deterministic routing reduces classification flakiness across repeated runs |

---

## Phase 5: REST API (`api.py`)

### Purpose
Expose the agent's capabilities as a production-ready HTTP service with structured request/response models, health monitoring, cache management, and an evaluation endpoint.

### How It Works

**Framework**: FastAPI with Uvicorn, using an `asynccontextmanager` lifespan that initializes the database (if missing) and creates a `PortfolioAgent` instance on startup.

**Pydantic models** enforce request validation and response serialization:
- `QueryRequest`: `{question: str}` with min/max length constraints
- `QueryResult`: `{request_id, question, tool, sql?, results?, exposure?, formatted, timestamp}`
- `ExposureResult`: `{portfolio_name, exposures: [SectorExposure], total_equity_weight}`
- `HealthResponse`, `EvaluationResult`, `CacheInfo`, `CacheClearResponse`

### Endpoints

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/` | Redirects to `/docs` (Swagger UI) |
| `GET` | `/health` | Returns database connection status, table count, total row count, timestamp |
| `POST` | `/query` | Accepts a natural language question, classifies and routes it, returns structured result with SQL or exposure data |
| `GET` | `/exposure/{portfolio_name}` | Direct endpoint for sector exposure calculation (bypasses classification) |
| `POST` | `/evaluate` | Runs the 10-question ground truth evaluation suite, returns per-question and aggregate results |
| `DELETE` | `/cache` | Clears all three caches (classification, SQL, exposure), returns pre-clear cache sizes |

### Middleware

- **CORS**: Allows all origins, methods, and headers without credentials, for development; restrict origins before deploying
- **Request ID**: Generates a UUID per request, attaches it as `X-Request-ID` response header and logs it for traceability
- **Logging**: Logs every request with method, path, status code, and elapsed time

### Error Handling

| Status | Trigger |
|--------|---------|
| `422` | Validation errors: empty question, missing field, portfolio not found |
| `502` | Gemini API unavailable or returning errors |
| `503` | Database file not found |
| `500` | Unhandled exceptions (global handler returns request ID for debugging) |

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **Structured contracts** | Pydantic models enforce input validation and guarantee response shape |
| **Observability** | Request IDs, timing logs, and health check endpoint enable monitoring |
| **Graceful degradation** | Specific HTTP status codes for each failure mode (API error vs. DB missing vs. validation) |
| **Auto-initialization** | Database is created on startup if missing, so the API is self-bootstrapping |
| **Cache transparency** | `/cache` endpoint exposes cache sizes and allows clearing without restart |

---

## Phase 6: Streamlit UI (`app.py`)

### Purpose
Provide an interactive chat-based interface for exploring portfolio data, running evaluations, managing caches, and executing the test suite — all without touching the command line.

### How It Works

**Layout**: Wide page with a sidebar for controls and a main area for the chat interface.

**Sidebar sections**:
1. **Database Overview** — Row counts per table via `@st.cache_data`
2. **Settings** — Toggle to show/hide generated SQL in responses
3. **Cache Management** — View cache sizes across all three layers; clear all caches
4. **Evaluation Suite** — Run the 10-question ground truth evaluation, display captured stdout
5. **Test Suite** — Visual index of all test classes and test cases; button to run `pytest` and display results
6. **Sample Questions** — Pre-defined buttons for common queries

**Chat area**:
- Message history persisted in `st.session_state.messages`
- User questions processed via `process_question()` which classifies and routes
- Rich rendering per tool type:
  - **text2sql**: SQL in collapsible expander, single values as `st.metric`, tables/lists as `st.dataframe`
  - **exposure_calculator**: sector table as `st.dataframe`, bar chart of percentages via `st.bar_chart`

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **Session persistence** | Chat history, agent instance, and settings survive Streamlit reruns |
| **Rich rendering** | Result shape determines visualization (metric, dataframe, bar chart) rather than raw text |
| **Self-contained** | All features (eval, tests, cache management) accessible from the UI without CLI |
| **Read-only database** | Database overview uses `?mode=ro` URI to prevent accidental writes |

---

## Phase 7: Evaluation Script (`evaluate.py`)

### Purpose
Systematically test the agent against the 10 ground-truth questions, measuring both routing accuracy (did the agent pick the right tool?) and result accuracy (did the tool return the correct data?).

### How It Works

1. **Ground truth loading** — Reads `ground_truth_dataset.json`, which contains 10 questions each annotated with type (`text2sql`/`exposure_calculator`), difficulty, expected SQL, and expected result type.

2. **Per-question evaluation loop** — For each question:
   - Calls `agent._classify()` to test routing accuracy independently
   - Runs the appropriate tool to get the agent's result
   - Executes the ground-truth SQL (or exposure calculator with ground-truth params) to get the expected result
   - Compares using a type-specific comparator

3. **Comparison strategies** — Four comparators handle different result shapes:

   | Result Type | Strategy | Tolerance |
   |-------------|----------|-----------|
   | `single_value` | Numeric approximate match; falls back to case-insensitive string match for non-numeric values | Relative: `0.01 * max(1, |expected|)` |
   | `list` | Set-based comparison on first column values, order-independent | Exact (case-insensitive) |
   | `table` | Two-tier: first tries matching rows on shared columns; falls back to backtracking algorithm that infers a one-to-one column mapping from expected to actual based on value compatibility, then compares full projected rows under that mapping | Exact (case-insensitive) |
   | `sector_exposure_breakdown` | Compares sector name sets (must match exactly) and percentage values per sector | Absolute: 2.0 percentage points |

4. **Reporting** — Prints per-question detail (generated SQL, routing correctness, pass/fail, elapsed time) and a summary with routing accuracy and result accuracy percentages.

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **Ground-truth execution** | Expected results are computed by running the ground-truth SQL against the actual database, not hardcoded — so evaluation stays correct if data changes |
| **Dual-axis measurement** | Routing and result accuracy are tracked independently, isolating classification errors from SQL generation errors |
| **Tolerant comparison** | Numeric tolerance, case-insensitive matching, and set-based (order-independent) comparison accommodate valid LLM output variation |
| **Resilient table matching** | The two-tier `compare_table` handles column name differences and column ordering differences between generated and expected SQL via backtracking |
| **Error isolation** | Each question is wrapped in try/except so one failure doesn't abort the remaining evaluations |
| **Timing** | Per-question elapsed time is reported to identify performance bottlenecks |

---

## Phase 8: Test Suite (`tests/`)

### Purpose
Verify every component in isolation and integration, with all external API calls mocked for fast, deterministic, offline execution against a real temporary SQLite database.

### Test Fixtures (`conftest.py`)

- `test_db`: Creates a fresh temporary SQLite database via `init_db()` for each test. Cleanup is automatic via pytest's `tmp_path` fixture.

### Test Coverage

| File | Component | Classes | Tests | Focus |
|------|-----------|---------|-------|-------|
| `test_agent.py` | Agent routing | `TestClassify`, `TestAsk` | 5 | Classification correctness, markdown fence stripping, tool routing |
| `test_sql_tool.py` | SQL pipeline | `TestValidateSQL`, `TestExecuteSQL`, `TestFormatResults`, `TestGenerateSQL`, `TestRunSQLQuery` | 23 | SQL injection prevention (11 cases), query execution, formatting, LLM mocking, end-to-end |
| `test_exposure_tool.py` | Exposure calculator | `TestCalculateSectorExposure`, `TestFormatExposure` | 9 | Bond exclusion, percentage accuracy, fuzzy matching, formatting |
| `test_evaluate.py` | Comparison functions | `TestCompareSingleValue`, `TestCompareList`, `TestCompareTable`, `TestCompareExposure` | 31 | Numeric tolerance, set-based comparison, column mapping, exposure tolerance |
| `test_init_db.py` | Database setup | `TestInitDB` | 5 | File creation, table existence, row counts, idempotency, FK constraints |
| `test_api.py` | REST API | `TestHealth`, `TestQuery`, `TestExposure`, `TestCache`, `TestMiddleware` | 17 | All endpoints, error codes, CORS, request ID header |

### Mocking Strategy

- All Gemini API calls are mocked via `@patch("agent.genai")` / `@patch("sql_tool.genai")`
- Database tests use real SQLite (temporary file per test)
- No external dependencies required to run the full suite

### Design Protocols

| Protocol | Implementation |
|----------|---------------|
| **Real database, mocked LLM** | Tests validate actual SQL execution and data integrity while avoiding API costs and flakiness |
| **Isolation** | Each test gets a fresh database; no shared mutable state between tests |
| **Security coverage** | 11 dedicated SQL injection tests cover allowed queries and the common write, DDL and multi-statement cases |
| **Comparison coverage** | 31 tests across 4 comparator functions ensure evaluation logic is trustworthy |

---

## Cross-Cutting Design Decisions

### LLM Integration Pattern
The system uses Gemini in two distinct roles, both using the same lightweight model:
- **Routing** (agent.py): classification task using `gemini-3.1-flash-lite-preview`
- **SQL generation** (sql_tool.py): text-to-SQL task using `gemini-3.1-flash-lite-preview`

Both use `temperature=0.0` for reproducibility and include defensive regex parsing for markdown fences.

### Three-Layer Caching

| Layer | Scope | Key | Location |
|-------|-------|-----|----------|
| Classification | Agent instance | `question` | `PortfolioAgent._classify_cache` |
| SQL query | Module-level | `(question, db_path)` | `sql_tool._query_cache` |
| Exposure | Module-level | `(portfolio_name, db_path)` | `exposure_tool._exposure_cache` |

All caches expose `clear_cache()` and `cache_info()` functions. The API's `DELETE /cache` endpoint clears all three simultaneously.

### Data Flow
```
Question → Agent (classify) → Tool (compute) → Formatted Answer
                                    │
                                    ▼
                              SQLite Database (read-only)
```

All tools share a single `portfolio_database.db` file path, defaulting to the project root. Each tool accepts an optional `db_path` parameter for testability.

### Security Model

| Layer | Mechanism |
|-------|-----------|
| **SQL validation** | `_validate_sql()` rejects write/DDL keywords, multi-statement injection, and non-SELECT queries |
| **Read-only database** | SQLite URI mode `?mode=ro` prevents writes even if validation is bypassed |
| **Parameterized queries** | Exposure calculator uses bind parameters (`?`) to prevent SQL injection |
| **Input validation** | Pydantic models enforce type, length, and presence constraints on API inputs |
| **Error sanitization** | Internal errors are caught and returned as structured HTTP responses without leaking stack traces |

### Error Handling Strategy
- **Database**: query connections are opened read-only, which prevents accidental writes
- **LLM output**: regex post-processing handles common formatting issues (markdown fences); empty responses raise explicitly
- **API**: specific HTTP status codes per failure mode (422/502/503/500) with request ID for tracing
- **Evaluation**: per-question try/except prevents cascade failures
- **Empty results**: each tool returns a meaningful empty-state response rather than crashing
- **Fuzzy matching**: exposure calculator suggests the closest portfolio name on typos

### Testability
- Each phase is independently executable via `python <file>.py`
- Tools accept `db_path` parameters for pointing at test databases
- The exposure calculator requires no API keys, making it unit-testable without external dependencies
- The evaluator compares against dynamically-computed ground truth rather than static snapshots
- The full test suite runs offline with mocked LLM calls

### Key Files

| File | Purpose |
|------|---------|
| `agent.py` | LLM-based routing: `PortfolioAgent`, `_classify()`, `ask()` |
| `sql_tool.py` | Text-to-SQL pipeline: `run_sql_query()`, `_validate_sql()`, `_execute_sql()` |
| `exposure_tool.py` | Sector exposure calculation: `calculate_sector_exposure()`, `format_exposure()` |
| `init_db.py` | Database setup: `init_db()` |
| `evaluate.py` | Ground truth evaluation: `compare_*()` functions, `evaluate()` |
| `api.py` | FastAPI REST API: 6 endpoints, middleware, Pydantic models |
| `app.py` | Streamlit chat UI: sidebar controls, rich rendering, eval/test integration |
| `database_schema.sql` | DDL for 9 tables + 15 indices |
| `ground_truth_dataset.json` | 10 Q&A pairs for evaluation |
| `conftest.py` | Pytest fixtures: `test_db` with fresh temporary database |
| `tests/test_*.py` | 90 automated tests across 6 test files |
