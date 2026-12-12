"""Streamlit UI for the Portfolio Analytics Agent."""

import ast
import contextlib
import io
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import PortfolioAgent
from sql_tool import run_sql_query, clear_cache as clear_sql_cache, cache_info as sql_cache_info, DB_PATH
from exposure_tool import (
    calculate_sector_exposure,
    format_exposure,
    clear_cache as clear_exposure_cache,
    cache_info as exposure_cache_info,
)
from evaluate import evaluate
from init_db import TABLES

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Portfolio Analytics Agent",
    page_icon="📊",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = PortfolioAgent()
if "show_sql" not in st.session_state:
    st.session_state.show_sql = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_data
def get_db_stats() -> dict[str, int]:
    """Return row counts for every table in the database."""
    uri = f"file:{DB_PATH}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    stats = {}
    for table in TABLES:
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
        stats[table] = count
    conn.close()
    return stats


def run_evaluation() -> str:
    """Run the evaluation suite and capture its printed output."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        evaluate()
    return buf.getvalue()


def process_question(agent: PortfolioAgent, question: str) -> dict:
    """Classify and route a question, returning structured data for rendering."""
    classification = agent._classify(question)
    tool = classification.get("tool")

    if tool == "exposure_calculator":
        portfolio_name = classification.get("portfolio_name", "")
        if not portfolio_name:
            raise ValueError("Exposure calculator requires a portfolio name, but none was extracted.")
        result = calculate_sector_exposure(portfolio_name)
        return {
            "tool": "exposure_calculator",
            "portfolio_name": portfolio_name,
            "exposures": result["exposures"],
            "total_equity_weight": result["total_equity_weight"],
            "formatted": format_exposure(result),
        }
    else:
        result = run_sql_query(question)
        return {
            "tool": "text2sql",
            "sql": result["sql"],
            "results": result["results"],
            "formatted": result["formatted"],
        }


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Portfolio Analytics")

    # --- Database Overview ---
    with st.expander("Database Overview"):
        stats = get_db_stats()
        df_stats = pd.DataFrame(
            {"Table": list(stats.keys()), "Rows": list(stats.values())}
        )
        st.dataframe(df_stats, hide_index=True, width="stretch")
        st.caption(f"{len(stats)} tables, {sum(stats.values()):,} total rows")

    # --- Settings ---
    st.subheader("Settings")
    st.session_state.show_sql = st.toggle("Show Generated SQL", value=st.session_state.show_sql)

    # --- Cache Management ---
    with st.expander("Cache Management"):
        agent_cache = st.session_state.agent.cache_info()
        sql_cache = sql_cache_info()
        exp_cache = exposure_cache_info()
        st.markdown(
            f"- Classification cache: **{agent_cache['classification_cache_size']}** entries\n"
            f"- SQL query cache: **{sql_cache['size']}** entries\n"
            f"- Exposure cache: **{exp_cache['size']}** entries"
        )
        if st.button("Clear All Caches"):
            st.session_state.agent.clear_cache()
            clear_sql_cache()
            clear_exposure_cache()
            st.cache_data.clear()
            st.success("All caches cleared.")

    # --- Evaluation Suite ---
    with st.expander("Evaluation Suite"):
        if st.button("Run Evaluation"):
            with st.spinner("Running 10-question evaluation..."):
                eval_output = run_evaluation()
            st.code(eval_output, language="text")

    # --- Test Suite ---
    with st.expander("Test Suite"):
        st.markdown(
            "Automated tests verify each component works correctly. "
            "All LLM calls are mocked so tests run instantly against a real temporary database."
        )

        tests_dir = Path(__file__).parent / "tests"
        test_files = sorted(tests_dir.glob("test_*.py"))

        # Descriptions for each file and test class
        file_info = {
            "test_agent.py": {
                "label": "Agent (Routing)",
                "desc": "Verifies the agent correctly classifies questions and routes them to the right tool.",
                "classes": {
                    "TestClassify": {
                        "desc": "Question classification via Gemini",
                        "tests": {
                            "test_text2sql_classification": "Routes database questions to the SQL tool",
                            "test_exposure_classification": "Routes exposure questions to the calculator and extracts portfolio name",
                            "test_strips_markdown_fences": "Handles LLM responses wrapped in ```json``` fences",
                        },
                    },
                    "TestAsk": {
                        "desc": "End-to-end question answering",
                        "tests": {
                            "test_routes_to_sql": "SQL tool is called and formatted result returned",
                            "test_routes_to_exposure": "Exposure calculator is called and formatted result returned",
                        },
                    },
                },
            },
            "test_sql_tool.py": {
                "label": "SQL Query Tool",
                "desc": "Tests the full text-to-SQL pipeline: generation, safety validation, execution, and formatting.",
                "classes": {
                    "TestValidateSQL": {
                        "desc": "SQL injection prevention (defense in depth)",
                        "tests": {
                            "test_select_allowed": "SELECT queries pass validation",
                            "test_with_cte_allowed": "WITH (CTE) queries pass validation",
                            "test_drop_blocked": "DROP TABLE is rejected",
                            "test_delete_blocked": "DELETE is rejected",
                            "test_insert_blocked": "INSERT is rejected",
                            "test_update_blocked": "UPDATE is rejected",
                            "test_multiple_statements_blocked": "Multi-statement injection (;DROP) is rejected",
                            "test_pragma_blocked": "PRAGMA commands are rejected",
                            "test_attach_blocked": "ATTACH DATABASE is rejected",
                            "test_subquery_with_write_blocked": "Write keywords inside subqueries are rejected",
                            "test_trailing_semicolon_ok": "Trailing semicolons don't cause false rejections",
                        },
                    },
                    "TestExecuteSQL": {
                        "desc": "Query execution against real database",
                        "tests": {
                            "test_count_portfolios": "Simple COUNT(*) returns correct number",
                            "test_select_active_portfolios": "WHERE clause filtering works",
                            "test_invalid_table_raises": "Querying nonexistent table raises error",
                            "test_empty_result": "Queries with no matches return empty list",
                            "test_returns_list_of_dicts": "Results are structured as list of dictionaries",
                        },
                    },
                    "TestFormatResults": {
                        "desc": "Result formatting for different shapes",
                        "tests": {
                            "test_empty": "Empty results display 'No results found'",
                            "test_single_value": "Single value (e.g., COUNT) formatted as scalar",
                            "test_single_column_list": "Column of values formatted as comma-separated list",
                            "test_table_format": "Multi-column results formatted as aligned table",
                        },
                    },
                    "TestGenerateSQL": {
                        "desc": "LLM SQL generation (mocked)",
                        "tests": {
                            "test_strips_markdown_fences": "Removes ```sql``` wrappers from LLM output",
                            "test_plain_response": "Clean SQL responses pass through unchanged",
                        },
                    },
                    "TestRunSQLQuery": {
                        "desc": "Full pipeline integration",
                        "tests": {
                            "test_end_to_end": "Question in, formatted result out (mocked LLM, real DB)",
                        },
                    },
                },
            },
            "test_exposure_tool.py": {
                "label": "Exposure Calculator",
                "desc": "Tests sector exposure calculation using holding weights, excluding bonds.",
                "classes": {
                    "TestCalculateSectorExposure": {
                        "desc": "Core calculation logic",
                        "tests": {
                            "test_known_portfolio_returns_exposures": "Valid portfolio returns sector breakdown",
                            "test_percentages_sum_to_100": "All sector percentages sum to 100%",
                            "test_no_bond_sectors": "Bond holdings are excluded from results",
                            "test_nonexistent_portfolio_raises": "Invalid portfolio name raises clear error",
                            "test_close_name_suggests_match": "Misspelled name suggests closest portfolio",
                            "test_exposure_has_required_keys": "Each exposure has sector, weight, and percentage",
                            "test_exposures_sorted_descending": "Results ordered from largest to smallest exposure",
                        },
                    },
                    "TestFormatExposure": {
                        "desc": "Human-readable output",
                        "tests": {
                            "test_format_with_data": "Formats sectors with percentages and total weight",
                            "test_format_empty_portfolio": "Shows 'no equity holdings' for empty results",
                        },
                    },
                },
            },
            "test_evaluate.py": {
                "label": "Evaluation Comparisons",
                "desc": "Tests the comparison functions used to check agent answers against ground truth.",
                "classes": {
                    "TestCompareSingleValue": {
                        "desc": "Single value comparison (1% numeric tolerance)",
                        "tests": {
                            "test_exact_numeric_match": "Identical numbers match",
                            "test_within_tolerance": "Numbers within 1% relative error match",
                            "test_outside_tolerance": "Numbers beyond tolerance are rejected",
                            "test_string_match_case_insensitive": "String comparison ignores case",
                            "test_string_mismatch": "Different strings are rejected",
                            "test_empty_expected": "Empty expected returns false",
                            "test_empty_actual": "Empty actual returns false",
                            "test_both_empty": "Both empty returns false",
                            "test_different_column_names": "Matching works regardless of column names",
                            "test_zero_value": "Zero values compared correctly",
                        },
                    },
                    "TestCompareList": {
                        "desc": "List comparison (order-independent, set-based)",
                        "tests": {
                            "test_same_order": "Identical lists match",
                            "test_different_order": "Same items in different order still match",
                            "test_different_sets": "Different items are rejected",
                            "test_both_empty": "Both empty returns true",
                            "test_one_empty": "One empty returns false",
                            "test_case_insensitive": "Comparison ignores case",
                            "test_different_column_names": "Matching works regardless of column names",
                        },
                    },
                    "TestCompareTable": {
                        "desc": "Table comparison (shared column matching with fallback)",
                        "tests": {
                            "test_shared_columns_matching": "Rows match on shared columns",
                            "test_shared_columns_missing_row": "Missing expected row is detected",
                            "test_actual_has_extra_rows": "Extra rows in actual are allowed",
                            "test_no_shared_columns_value_fallback": "Falls back to value-based matching",
                            "test_both_empty": "Both empty returns true",
                            "test_one_empty": "One empty returns false",
                            "test_case_insensitive": "Comparison ignores case",
                        },
                    },
                    "TestCompareExposure": {
                        "desc": "Exposure comparison (2% absolute tolerance on percentages)",
                        "tests": {
                            "test_exact_match": "Identical exposures match",
                            "test_within_tolerance": "Percentages within 2% tolerance match",
                            "test_outside_tolerance": "Percentages beyond tolerance are rejected",
                            "test_different_sectors": "Mismatched sector names are rejected",
                            "test_both_empty": "Both empty returns true",
                            "test_one_empty": "One empty returns false",
                            "test_missing_key_defaults": "Missing keys handled gracefully",
                        },
                    },
                },
            },
            "test_init_db.py": {
                "label": "Database Initialization",
                "desc": "Verifies the database is created correctly from schema and CSV files.",
                "classes": {
                    "TestInitDB": {
                        "desc": "Database setup and integrity",
                        "tests": {
                            "test_creates_database_file": "Database file is created on disk",
                            "test_all_tables_exist": "All 9 tables are present",
                            "test_expected_row_counts": "Each table has the correct number of rows",
                            "test_idempotent": "Running init_db twice produces the same result",
                            "test_foreign_keys_enforced": "Foreign key constraints are active",
                        },
                    },
                },
            },
            "test_api.py": {
                "label": "REST API",
                "desc": "Tests all FastAPI endpoints, error handling, and middleware.",
                "classes": {
                    "TestHealth": {
                        "desc": "GET /health",
                        "tests": {
                            "test_returns_200": "Returns 200 with 'healthy' status",
                            "test_reports_tables": "Reports correct table count (9)",
                            "test_reports_rows": "Reports total row count across all tables",
                            "test_has_timestamp": "Response includes a timestamp",
                        },
                    },
                    "TestQuery": {
                        "desc": "POST /query",
                        "tests": {
                            "test_text2sql_query": "Routes to SQL tool and returns SQL + results",
                            "test_exposure_query": "Routes to exposure calculator with portfolio name",
                            "test_empty_question_returns_422": "Empty string is rejected",
                            "test_missing_question_returns_422": "Missing field is rejected",
                        },
                    },
                    "TestExposure": {
                        "desc": "GET /exposure/{portfolio_name}",
                        "tests": {
                            "test_known_portfolio": "Returns sector breakdown for valid portfolio",
                            "test_percentages_sum_to_100": "Exposure percentages sum to 100%",
                            "test_unknown_portfolio_returns_422": "Invalid name returns error",
                            "test_close_name_suggests_match": "Misspelled name gets 'Did you mean?' hint",
                            "test_exposure_has_required_fields": "Response has weight, percentage, total fields",
                        },
                    },
                    "TestCache": {
                        "desc": "DELETE /cache",
                        "tests": {
                            "test_delete_cache": "Clears all caches and confirms",
                            "test_cache_response_structure": "Reports cache sizes before clearing",
                        },
                    },
                    "TestMiddleware": {
                        "desc": "Request tracking and CORS",
                        "tests": {
                            "test_request_id_in_response_headers": "Every response has X-Request-ID header",
                            "test_cors_headers": "CORS preflight returns correct headers",
                        },
                    },
                },
            },
        }

        total_tests = 0
        for tf in test_files:
            info = file_info.get(tf.name)
            if not info:
                continue

            st.markdown(f"**{info['label']}**")
            st.caption(info["desc"])

            for cls_name, cls_info in info["classes"].items():
                st.markdown(f"*{cls_info['desc']}*")
                for test_name, description in cls_info["tests"].items():
                    st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;{description}")
                    total_tests += 1

            st.divider()

        st.caption(f"{total_tests} tests across {len(test_files)} files")

        if st.button("Run Tests"):
            with st.spinner("Running pytest..."):
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
                    capture_output=True,
                    text=True,
                    cwd=str(Path(__file__).parent),
                )
            if result.returncode == 0:
                st.success("All tests passed!")
            else:
                st.error("Some tests failed.")
            st.code(result.stdout + result.stderr, language="text")

    # --- Sample Questions ---
    with st.expander("Sample Questions", expanded=True):
        samples = [
            "How many portfolios do we have in total?",
            "What are the sector exposures for the Tech Innovation Fund?",
            "Which portfolios have a High risk level?",
            "What is the total market value of all holdings?",
        ]
        for sample in samples:
            if st.button(sample, key=f"sample_{sample}"):
                st.session_state.pending_question = sample
                st.rerun()


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def render_assistant_message(msg: dict):
    """Render a single assistant message with rich components."""
    meta = msg.get("meta", {})
    tool = meta.get("tool", "")

    # Tool badge
    if tool == "text2sql":
        st.caption("🔍 SQL Query Tool")
    elif tool == "exposure_calculator":
        st.caption("📊 Sector Exposure Calculator")

    # SQL expander (text2sql only)
    if tool == "text2sql" and st.session_state.show_sql and "sql" in meta:
        with st.expander("Generated SQL", expanded=False):
            st.code(meta["sql"], language="sql")

    # Rich results
    if tool == "text2sql":
        results = meta.get("results", [])
        if not results:
            st.info("No results found.")
        elif len(results) == 1 and len(results[0]) == 1:
            # Single value → metric
            key = list(results[0].keys())[0]
            val = results[0][key]
            st.metric(label=key, value=val)
        else:
            # Table or list → dataframe
            df = pd.DataFrame(results)
            st.dataframe(df, hide_index=True, width="stretch")

    elif tool == "exposure_calculator":
        exposures = meta.get("exposures", [])
        if not exposures:
            st.warning("No equity holdings found for this portfolio.")
        else:
            df_exp = pd.DataFrame(exposures)
            st.dataframe(
                df_exp.rename(columns={"sector": "Sector", "weight": "Weight", "percentage": "Exposure (%)"}),
                hide_index=True,
                width="stretch",
            )
            # Bar chart of percentages
            chart_df = pd.DataFrame({"Sector": [e["sector"] for e in exposures], "Exposure (%)": [e["percentage"] for e in exposures]})
            chart_df = chart_df.set_index("Sector")
            st.bar_chart(chart_df)
            st.caption(f"Total Equity Weight: **{meta.get('total_equity_weight', 0):.4f}**")
    else:
        st.markdown(msg.get("content", ""))


# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
st.header("Portfolio Analytics Agent")

# Render message history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_assistant_message(msg)

# Handle pending question from sample buttons
pending = st.session_state.pop("pending_question", None)

# Chat input
user_input = st.chat_input("Ask a question about the portfolio data...")

# Use pending question if no direct input
question = pending or user_input

if question:
    # Display user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Process and display assistant response
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = process_question(st.session_state.agent, question)

            assistant_msg = {
                "role": "assistant",
                "content": result["formatted"],
                "meta": result,
            }
            st.session_state.messages.append(assistant_msg)
            render_assistant_message(assistant_msg)

        except Exception as e:
            error_msg = f"Error: {e}"
            st.error(error_msg)
            st.session_state.messages.append({
                "role": "assistant",
                "content": error_msg,
                "meta": {},
            })
