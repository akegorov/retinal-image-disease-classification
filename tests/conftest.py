"""Settings and a temporary SQLite database for the API tests."""

import asyncio
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

_folder = tempfile.TemporaryDirectory()
_database = Path(_folder.name) / "test.db"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_database}"
os.environ["JWT_SECRET"] = "test-secret-that-is-long-enough-for-hs256"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event

from app.db import engine as app_engine
from app.main import app
from app.models import Base


@event.listens_for(app_engine.sync_engine, "connect")
def enable_foreign_keys(connection, _record) -> None:
    connection.execute("PRAGMA foreign_keys=ON")


@pytest.fixture
def client() -> Iterator[TestClient]:
    engine = create_engine(f"sqlite:///{_database}")
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    engine.dispose()
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        asyncio.run(app_engine.dispose())
