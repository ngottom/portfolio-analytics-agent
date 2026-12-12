import json
import time
from pathlib import Path

from agent import PortfolioAgent
from sql_tool import _execute_sql, run_sql_query
from exposure_tool import calculate_sector_exposure
from collections import Counter

GT_PATH = Path(__file__).parent / "ground_truth_dataset.json"


def load_ground_truth() -> list[dict]:
    with open(GT_PATH) as f:
        return json.load(f)["questions"]


# ---------------------------------------------------------------------------
# Ground-truth result fetchers
# ---------------------------------------------------------------------------

def get_expected_sql_results(gt: dict) -> list[dict]:
    """Execute the ground-truth SQL and return structured results."""
    return _execute_sql(gt["ground_truth"]["sql_query"])


def get_expected_exposure(gt: dict) -> dict:
    """Run the exposure calculator with ground-truth params."""
    portfolio_name = gt["ground_truth"]["parameters"]["portfolio_name"]
    return calculate_sector_exposure(portfolio_name)


# ---------------------------------------------------------------------------
# Comparison functions
# ---------------------------------------------------------------------------

def compare_single_value(expected: list[dict], actual: list[dict], tol: float = 0.01) -> bool:
    """Compare single-value results with numeric tolerance."""
    if not expected or not actual:
        return False
    exp_val = list(expected[0].values())[0]
    act_val = list(actual[0].values())[0]
    try:
        return abs(float(exp_val) - float(act_val)) <= tol * max(1, abs(float(exp_val)))
    except (ValueError, TypeError):
        return str(exp_val).strip().lower() == str(act_val).strip().lower()


def compare_list(expected: list[dict], actual: list[dict]) -> bool:
    """Set-based comparison of single-column results (order-independent)."""
    if not expected or not actual:
        return not expected and not actual
    exp_key = list(expected[0].keys())[0]
    act_key = list(actual[0].keys())[0]
    exp_set = {str(r[exp_key]).strip().lower() for r in expected}
    act_set = {str(r[act_key]).strip().lower() for r in actual}
    return exp_set == act_set


def compare_table(expected: list[dict], actual: list[dict]) -> bool:
    """Compare tabular results while allowing renamed columns.

    Rules:
    - Empty matches empty.
    - actual may contain extra rows, but must contain all expected rows.
    - If there are shared column names, try matching on those first.
    - Otherwise, infer a one-to-one mapping from expected columns to actual
      columns based on value compatibility, then compare full rows under
      that mapping.

    This avoids false positives from matching on a single generic column
    like "status".
    """
    if not expected or not actual:
        return not expected and not actual

    if len(actual) < len(expected):
        return False

    def norm(v):
        if v is None:
            return ""
        return str(v).strip().lower()

    exp_cols = list(expected[0].keys())
    act_cols = list(actual[0].keys())

    # ------------------------------------------------------------------
    # 1) Prefer direct comparison on shared column names
    # ------------------------------------------------------------------
    shared = [c for c in exp_cols if c in act_cols]
    if shared:
        exp_rows = Counter(tuple(norm(row[c]) for c in shared) for row in expected)
        act_rows = Counter(tuple(norm(row[c]) for c in shared) for row in actual)

        if all(act_rows[row] >= count for row, count in exp_rows.items()):
            return True

    # ------------------------------------------------------------------
    # 2) Infer renamed-column mapping, but require a full-row match
    # ------------------------------------------------------------------
    if len(exp_cols) > len(act_cols):
        return False

    exp_value_sets = {
        ec: {norm(row.get(ec)) for row in expected}
        for ec in exp_cols
    }
    act_value_sets = {
        ac: {norm(row.get(ac)) for row in actual}
        for ac in act_cols
    }

    # Candidate actual columns for each expected column:
    # expected column values must all appear in the mapped actual column.
    candidates = {
        ec: [ac for ac in act_cols if exp_value_sets[ec].issubset(act_value_sets[ac])]
        for ec in exp_cols
    }

    # If any expected column has no possible match, fail early.
    if any(not opts for opts in candidates.values()):
        return False

    # Try more constrained columns first.
    ordered_exp_cols = sorted(exp_cols, key=lambda c: len(candidates[c]))

    def backtrack(i: int, used_actual: set[str], mapping: dict[str, str]) -> dict[str, str] | None:
        if i == len(ordered_exp_cols):
            return mapping.copy()

        ec = ordered_exp_cols[i]
        for ac in candidates[ec]:
            if ac in used_actual:
                continue
            mapping[ec] = ac
            used_actual.add(ac)

            result = backtrack(i + 1, used_actual, mapping)
            if result is not None:
                return result

            used_actual.remove(ac)
            del mapping[ec]

        return None

    mapping = backtrack(0, set(), {})
    if mapping is None:
        return False

    # Compare full projected rows under the inferred mapping.
    exp_rows = Counter(
        tuple(norm(row[ec]) for ec in exp_cols)
        for row in expected
    )
    act_rows = Counter(
        tuple(norm(row[mapping[ec]]) for ec in exp_cols)
        for row in actual
    )

    return all(act_rows[row] >= count for row, count in exp_rows.items())


def compare_exposure(expected: dict, actual: dict, tol: float = 2.0) -> bool:
    """Compare sector exposure breakdowns with percentage tolerance."""
    exp_exposures = expected.get("exposures", [])
    act_exposures = actual.get("exposures", [])
    if not exp_exposures or not act_exposures:
        return not exp_exposures and not act_exposures
    exp_map = {e["sector"]: e["percentage"] for e in exp_exposures}
    act_map = {e["sector"]: e["percentage"] for e in act_exposures}
    if set(exp_map.keys()) != set(act_map.keys()):
        return False
    return all(abs(exp_map[s] - act_map[s]) <= tol for s in exp_map)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate():
    questions = load_ground_truth()
    agent = PortfolioAgent()
    results = []

    print(f"Running evaluation on {len(questions)} questions...\n")
    print("-" * 70)

    for gt in questions:
        qid = gt["id"]
        qtype = gt["type"]
        question = gt["question"]
        result_type = gt["ground_truth"].get("expected_result_type", "")

        print(f"\nQ{qid} [{gt['difficulty']}] ({qtype}): {question}")

        try:
            start = time.time()
            # Run through agent
            if qtype == "text2sql":
                classification = agent._classify(question)
                tool_correct = classification.get("tool") == "text2sql"

                agent_result = run_sql_query(question)
                agent_data = agent_result["results"]
                expected_data = get_expected_sql_results(gt)

                print(f"  Generated SQL: {agent_result['sql'][:100]}...")

                if result_type == "single_value":
                    passed = compare_single_value(expected_data, agent_data)
                elif result_type == "list":
                    passed = compare_list(expected_data, agent_data)
                elif result_type == "table":
                    passed = compare_table(expected_data, agent_data)
                else:
                    passed = False

            elif qtype == "exposure_calculator":
                classification = agent._classify(question)
                tool_correct = classification.get("tool") == "exposure_calculator"
                agent_portfolio = classification.get("portfolio_name", "")

                agent_exposure = calculate_sector_exposure(agent_portfolio)
                expected_exposure = get_expected_exposure(gt)

                print(f"  Extracted portfolio: {agent_portfolio}")
                passed = compare_exposure(expected_exposure, agent_exposure)
            else:
                tool_correct = False
                passed = False

            elapsed = time.time() - start
            status = "PASS" if passed else "FAIL"
            route_status = "correct" if tool_correct else "WRONG ROUTE"
            print(f"  Routing: {route_status} | Result: {status} ({elapsed:.1f}s)")

        except Exception as e:
            passed = False
            tool_correct = False
            print(f"  ERROR: {e}")

        results.append({
            "id": qid,
            "passed": passed,
            "tool_correct": tool_correct,
        })

    # Summary
    print("\n" + "=" * 70)
    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    routed_count = sum(1 for r in results if r["tool_correct"])
    print(f"Routing accuracy: {routed_count}/{total} ({routed_count/total*100:.0f}%)")
    print(f"Result accuracy:  {passed_count}/{total} ({passed_count/total*100:.0f}%)")
    print("=" * 70)


if __name__ == "__main__":
    evaluate()
