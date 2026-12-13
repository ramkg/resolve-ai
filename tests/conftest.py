"""Shared pytest fixtures for ResolveAI integration and unit test suites."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
for p in (str(PROJECT_ROOT), str(BACKEND_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from resolveai.db.session import close_sync_pool, run_migrations
from resolveai.ingestion.seeder import seed_all_tenants


@pytest.fixture(scope="session")
def seeded_database():
    """Ensure migrations and both seed tenants are loaded in PostgreSQL once per test session."""
    run_migrations()
    results = seed_all_tenants()
    yield results
    close_sync_pool()
