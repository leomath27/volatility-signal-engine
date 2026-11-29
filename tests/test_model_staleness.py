from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from src import config
from src.api.main import app
from src.models import train_xgb
from src.models.inference import model_age_days

NOW = datetime(2026, 1, 31, tzinfo=timezone.utc)
FAST = dict(train_xgb.XGB_PARAMS, n_estimators=100, learning_rate=0.1, early_stopping_rounds=10)


def test_age_is_measured_in_days():
    assert model_age_days((NOW - timedelta(days=10, hours=12)).isoformat(), now=NOW) == 10.5


def test_naive_timestamps_are_treated_as_utc():
    assert model_age_days("2026-01-30T00:00:00", now=NOW) == 1.0


def test_missing_timestamp_is_unknown():
    assert model_age_days(None) is None


@pytest.fixture(scope="module")
def trained():
    train_xgb.train_many("TEST", horizons=(1,), n_splits=3, params=FAST)


def test_fresh_model_has_no_warning(trained):
    r = TestClient(app).get("/signal/TEST", params={"horizon_days": 1}).json()
    assert r["model"]["stale"] is False and r["warnings"] == []
    assert 0 <= r["model"]["age_days"] < 1


def test_old_model_is_flagged_everywhere(trained, monkeypatch):
    monkeypatch.setattr(config, "STALE_MODEL_DAYS", -1.0)  # anything counts as stale
    c = TestClient(app)
    r = c.get("/signal/TEST", params={"horizon_days": 1}).json()
    assert r["model"]["stale"] is True and "stale" in r["warnings"][0].lower()
    listed = [m for m in c.get("/models").json()["models"] if m["symbol"] == "TEST"]
    assert listed and all(m["stale"] for m in listed)
