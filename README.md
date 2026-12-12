# Portfolio Analytics Agent

Ask questions about investment portfolios in plain English. An LLM router sends each question to one of two tools: a text-to-SQL pipeline for general queries, or a deterministic calculator for sector exposure. It runs from the command line, as a REST API, or as a Streamlit chat app.

**Stack:** Python, Google Gemini, SQLite, FastAPI, Streamlit, pytest

## Example

```console
$ python exposure_tool.py "International Equity Fund"
Sector Exposure for International Equity Fund:

  Energy: 38.00%
  Technology: 36.00%
  Automotive: 15.00%
  Consumer Staples: 11.00%

Total Equity Weight: 1.0000
```

This command needs no API key. The agent gives the same breakdown when asked "Calculate the sector exposure breakdown for international equity".

## How it works

```mermaid
flowchart TD
    U["CLI, REST API or Streamlit"] --> R["Router (Gemini)"]
    R -->|text2sql| G["Generate SQL (Gemini)"]
    G --> V["Validate SQL"]
    V --> D[("SQLite, read-only")]
    R -->|exposure_calculator| E["Exposure calculator"]
    E --> D
    D --> A["Answer"]
```

- **The LLM interprets; code calculates.** Sector exposure comes from one fixed, parameterized query, so the model only picks the tool and the portfolio name. Bonds are excluded, and equity weights are rescaled to 100%.
- **Generated SQL is treated as untrusted.** Only a single `SELECT` or `WITH` statement is accepted, write and DDL keywords are blocked, the database is opened read-only, and results are capped at 500 rows.
- **Routing and results are scored separately,** so a wrong answer can be traced to the router or to the SQL.

[docs/SYSTEM_DESIGN.md](docs/SYSTEM_DESIGN.md) covers each component in more depth.

## Quick start

Requires Python 3.10 or later and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env           # then add your GEMINI_API_KEY
python init_db.py              # builds portfolio_database.db from data/
```

Then choose an interface:

```bash
python agent.py "Which securities are in the Technology sector?"
streamlit run app.py           # http://localhost:8501
python api.py                  # http://localhost:8000/docs
```

Questions and the database schema are sent to the Gemini API. Query results are not.

## REST API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/query` | Answer a natural language question |
| `GET` | `/exposure/{portfolio_name}` | Sector exposure, with no LLM call |
| `GET` | `/health` | Database status and row counts |
| `POST` | `/evaluate` | Run the evaluation set |
| `DELETE` | `/cache` | Clear all caches |

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How many portfolios do we have in total?"}'
```

The API has no authentication or rate limiting and allows all CORS origins. It binds to localhost by default; add those controls before deploying it.

## Evaluation

`python evaluate.py` runs 10 reference questions through the live model and compares the results with the reference answers.

| Metric | Last recorded run (March 2026) |
|---|---|
| Correct tool chosen | 10/10 |
| Correct result | 9/10 |

The miss was the question on Technology holdings as a share of each portfolio. The model used the stored `total_aum` column instead of adding up the holdings. Scores can change between runs and model versions.

## Tests

```bash
python -m pytest
```

The 90 tests run offline: Gemini calls are mocked, and database tests use a temporary SQLite database.

## Project structure

```text
agent.py                    Question routing and CLI
sql_tool.py                 SQL generation, validation and execution
exposure_tool.py            Sector exposure calculator
api.py                      FastAPI service
app.py                      Streamlit chat app
evaluate.py                 Evaluation runner and result comparison
init_db.py                  Builds the database from the CSV files
database_schema.sql         9-table schema
ground_truth_dataset.json   10 reference questions
data/                       Sample data
docs/                       System design
tests/                      Test suite
```

## Limitations

- The evaluation set is small, and its questions were used during development.
- Table comparison accepts extra rows, and can pass a result when only the columns it shares with the reference match.
- Failed SQL is reported to the user, not retried.
- Caches are in memory, have no size limit, and are not shared between processes.

## Background

This project began as a technical exercise. The schema, sample data and reference questions were supplied with it; the agent, tools, API, UI, evaluation code and tests were built on top. The portfolios are sample data, not real funds, and nothing here is investment advice.
