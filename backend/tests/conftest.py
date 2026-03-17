"""Shared test fixtures for backend tests.

Creates a temporary SQLite database for each test so that tests are fully
isolated from the production database and from each other.
"""

import pytest


@pytest.fixture(autouse=True)
def isolated_db(monkeypatch, tmp_path):
    """Point DB_PATH to a fresh temp database for every test."""
    db_path = tmp_path / "test_memory.db"

    # Patch everywhere DB_PATH is imported as a module-level name
    monkeypatch.setattr("app.core.config.DB_PATH", db_path)
    monkeypatch.setattr("app.memory.database.DB_PATH", db_path)

    from app.memory.database import init_db

    init_db()
    return db_path
