"""Tests for vibkit.web (Flask app, diagnosis service, signal file loading)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from vibkit.web.app import create_app
from vibkit.web.diagnose import DiagnosisService, load_signal_file

flask = pytest.importorskip("flask")


@pytest.fixture(scope="module")
def app() -> flask.Flask:
    """Return a module-scoped Flask application instance."""
    return create_app()


@pytest.fixture(scope="module")
def client(app: flask.Flask) -> Any:
    """Return a test client for the module-scoped Flask app."""
    return app.test_client()


def test_create_app_returns_flask_app(app: flask.Flask) -> None:
    """create_app returns an object exposing a test_client method."""
    assert app is not None
    assert hasattr(app, "test_client")


def test_index_route_returns_200(client: Any) -> None:
    """GET / renders the landing page mentioning VibKit."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"VibKit" in resp.data


def test_upload_route_returns_200(client: Any) -> None:
    """GET /upload renders the upload page."""
    resp = client.get("/upload")
    assert resp.status_code == 200


def test_api_health_returns_ok_json(client: Any) -> None:
    """GET /api/health returns status=ok and a version field."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["status"] == "ok"
    assert "version" in payload


def test_api_datasets_returns_list(client: Any) -> None:
    """GET /api/datasets returns a list containing CWRU."""
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert isinstance(payload, list)
    assert "CWRU" in payload


def test_api_diagnose_returns_dict(client: Any) -> None:
    """POST /api/diagnose returns fault_type, confidence, and 3 figures."""
    signal = np.random.RandomState(42).randn(2048).tolist()
    resp = client.post(
        "/api/diagnose",
        json={"signal": signal, "fs": 12000.0, "model_name": "svm"},
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert "fault_type" in payload
    assert "confidence" in payload
    assert "figures" in payload
    assert len(payload["figures"]) == 3


def test_api_diagnose_missing_signal_returns_400(client: Any) -> None:
    """POST /api/diagnose without a signal returns 400 and an error field."""
    resp = client.post("/api/diagnose", json={"fs": 12000})
    assert resp.status_code == 400
    payload = resp.get_json()
    assert "error" in payload


def test_results_unknown_task_returns_404(client: Any) -> None:
    """GET /results/<unknown-id> returns 404."""
    resp = client.get("/results/nonexistent-task-id")
    assert resp.status_code == 404


def test_diagnosis_service_direct() -> None:
    """DiagnosisService.diagnose returns fault_type and 3 figures."""
    svc = DiagnosisService()
    signal = np.random.RandomState(7).randn(2048)
    result = svc.diagnose(signal, 12000.0)
    assert "fault_type" in result
    assert len(result["figures"]) == 3


def test_load_signal_file_csv(tmp_path: Path) -> None:
    """load_signal_file reads a headerless CSV and defaults fs to 12000."""
    rng = np.random.RandomState(0)
    csv_path = tmp_path / "signal.csv"
    csv_path.write_text("\n".join(str(v) for v in rng.randn(100)))
    signal, fs = load_signal_file(str(csv_path))
    assert len(signal) == 100
    assert fs == 12000
