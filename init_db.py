import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = Path(__file__).parent / "portfolio_database.db"
SCHEMA_PATH = Path(__file__).parent / "database_schema.sql"
DATA_DIR = Path(__file__).parent / "data"

# Load order respects foreign key dependencies
TABLES = [
    "sectors",
    "securities",
    "benchmarks",
    "portfolios",
    "holdings",
    "transactions",
    "historical_prices",
    "portfolio_performance",
    "risk_metrics",
]


def init_db(db_path=DB_PATH):
    """Create the database, apply schema, and load all CSVs."""
    if not SCHEMA_PATH.exists():
        raise FileNotFoundError(f"Schema file not found: {SCHEMA_PATH}")
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    # Remove existing DB so we start fresh
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")

    # Create tables from schema
    schema_sql = SCHEMA_PATH.read_text()
    conn.executescript(schema_sql)

    # Load each CSV
    for table in TABLES:
        csv_path = DATA_DIR / f"{table}.csv"
        if not csv_path.exists():
            conn.close()
            raise FileNotFoundError(f"CSV file not found for table '{table}': {csv_path}")
        df = pd.read_csv(csv_path)
        df.to_sql(table, conn, if_exists="append", index=False)
        count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        print(f"  {table}: {count} rows")

    conn.commit()
    conn.close()
    print(f"\nDatabase created at {db_path}")
    return db_path


if __name__ == "__main__":
    init_db()
