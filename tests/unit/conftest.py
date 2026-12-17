"""Isolate unit tests from shell USE_RDS toggles intended for integration/runtime."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_unit_tests_from_use_rds_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("USE_RDS", raising=False)
