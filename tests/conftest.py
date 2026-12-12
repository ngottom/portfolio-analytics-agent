import sys
from pathlib import Path

import pytest

# Ensure the project root is on sys.path so we can import modules directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from init_db import init_db


@pytest.fixture
def test_db(tmp_path):
    """Create a temporary SQLite DB with real schema + data, yield its path."""
    db_path = tmp_path / "test_portfolio.db"
    init_db(db_path)
    return db_path
