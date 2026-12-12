import difflib
import logging
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "portfolio_database.db"

logger = logging.getLogger(__name__)

# Exposure result cache: (portfolio_name, db_path) -> result dict
_exposure_cache: dict[tuple, dict] = {}


def clear_cache() -> None:
    """Clear the exposure result cache."""
    _exposure_cache.clear()
    logger.info("Exposure cache cleared")


def cache_info() -> dict:
    """Return cache statistics."""
    return {"size": len(_exposure_cache)}


def calculate_sector_exposure(portfolio_name: str, db_path: Path | None = None) -> dict:
    """
    Calculate sector exposure percentages for a portfolio (equities only).

    Returns a dict with keys:
      - portfolio_name: str
      - exposures: list of {sector, weight, percentage} dicts, sorted by percentage desc
      - total_equity_weight: float
    """
    if not portfolio_name or not isinstance(portfolio_name, str) or not portfolio_name.strip():
        raise ValueError("Portfolio name must be a non-empty string.")
    portfolio_name = portfolio_name.strip()

    db_path = db_path or DB_PATH
    cache_key = (portfolio_name, str(db_path))
    if cache_key in _exposure_cache:
        logger.info("Exposure cache hit for portfolio: %s", portfolio_name)
        return _exposure_cache[cache_key]

    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    logger.info("Calculating sector exposure for portfolio: %s", portfolio_name)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    # Validate portfolio name against the database
    all_names = [
        row[0] for row in conn.execute("SELECT portfolio_name FROM portfolios").fetchall()
    ]
    if portfolio_name not in all_names:
        matches = difflib.get_close_matches(portfolio_name, all_names, n=1, cutoff=0.4)
        conn.close()
        hint = f" Did you mean '{matches[0]}'?" if matches else ""
        raise ValueError(f"Portfolio '{portfolio_name}' not found.{hint}")

    rows = conn.execute(
        """
        SELECT sec.sector_name,
               SUM(h.current_weight) AS sector_weight
        FROM holdings h
        JOIN portfolios p ON h.portfolio_id = p.portfolio_id
        JOIN securities s ON h.security_id = s.security_id
        JOIN sectors sec ON s.sector_id = sec.sector_id
        WHERE p.portfolio_name = ?
          AND s.asset_type = 'Stock'
        GROUP BY sec.sector_name
        ORDER BY sector_weight DESC
        """,
        (portfolio_name,),
    ).fetchall()
    conn.close()

    if not rows:
        logger.warning("No equity holdings found for portfolio: %s", portfolio_name)
        result = {
            "portfolio_name": portfolio_name,
            "exposures": [],
            "total_equity_weight": 0.0,
        }
        _exposure_cache[cache_key] = result
        return result

    total_equity_weight = sum(row["sector_weight"] for row in rows)
    logger.info("Found %d sectors, total equity weight: %.4f", len(rows), total_equity_weight)
    exposures = [
        {
            "sector": row["sector_name"],
            "weight": round(row["sector_weight"], 4),
            "percentage": round(row["sector_weight"] / total_equity_weight * 100, 2),
        }
        for row in rows
    ]

    result = {
        "portfolio_name": portfolio_name,
        "exposures": exposures,
        "total_equity_weight": round(total_equity_weight, 4),
    }
    _exposure_cache[cache_key] = result
    logger.info("Exposure result cached for portfolio: %s", portfolio_name)
    return result


def format_exposure(result: dict) -> str:
    """Format exposure results into a readable string."""
    if not result["exposures"]:
        return f"No equity holdings found for portfolio '{result['portfolio_name']}'."

    lines = [f"Sector Exposure for {result['portfolio_name']}:", ""]
    for exp in result["exposures"]:
        lines.append(f"  {exp['sector']}: {exp['percentage']:.2f}%")
    lines.append(f"\nTotal Equity Weight: {result['total_equity_weight']:.4f}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    name = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Tech Innovation Fund"
    result = calculate_sector_exposure(name)
    print(format_exposure(result))
