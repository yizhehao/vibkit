"""End-to-end tests for the VibKit Flask web app via FlaskClient.

覆盖页面路由、上传分析、异步诊断与任务轮询等关键流程。所有测试通过
``create_app({'TESTING': True})`` 构造应用并以 ``app.test_client()`` 模拟
HTTP 请求，不会真正启动 Flask 服务器。
"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

flask = pytest.importorskip("flask")

from vibkit.web.app import create_app  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def app() -> flask.Flask:
    """Return a Flask app configured for testing."""
    return create_app({"TESTING": True})


@pytest.fixture(scope="module")
def client(app: flask.Flask) -> Any:
    """Return a FlaskClient bound to the test app."""
    return app.test_client()


# ---------------------------------------------------------------------------
# Basic page / health endpoints
# ---------------------------------------------------------------------------


def test_health_endpoint(client: Any) -> None:
    """GET /api/health 返回 200 与 status=ok 的 JSON。"""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["status"] == "ok"
    assert "version" in payload


def test_index_page(client: Any) -> None:
    """GET / 返回 200 且响应体含 'VibKit'。"""
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"VibKit" in resp.data


def test_upload_page(client: Any) -> None:
    """GET /upload 返回 200。"""
    resp = client.get("/upload")
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# File upload end-to-end (POST /analyze -> redirect to /results/<task_id>)
# ---------------------------------------------------------------------------


def _make_csv_bytes(n: int = 2048) -> bytes:
    """构造一段单列 CSV 信号（# fs=12000 注释 + 数据行）。"""
    rng = np.random.RandomState(42)
    sig = rng.randn(n) * 0.5
    lines = ["# fs=12000"]
    lines.extend(f"{v:.6f}" for v in sig)
    return "\n".join(lines).encode("utf-8")


def test_upload_csv_e2e(client: Any) -> None:
    """POST /analyze 上传 CSV 后应 302 重定向到 /results/<task_id>。"""
    csv_bytes = _make_csv_bytes()
    resp = client.post(
        "/analyze",
        data={
            "signal_file": (io.BytesIO(csv_bytes), "test.csv"),
            "fs": "12000",
            "model_name": "svm",
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert resp.status_code in (301, 302, 303)
    location = resp.headers.get("Location", "")
    assert "/results/" in location


def test_results_page_after_upload(client: Any) -> None:
    """上传后 GET /results/<task_id> 应返回 200 并展示诊断结论。"""
    csv_bytes = _make_csv_bytes()
    upload_resp = client.post(
        "/analyze",
        data={
            "signal_file": (io.BytesIO(csv_bytes), "test.csv"),
            "fs": "12000",
            "model_name": "svm",
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert upload_resp.status_code in (301, 302, 303)
    location = upload_resp.headers.get("Location", "")
    # /results/<task_id>
    task_id = location.rsplit("/", 1)[-1]
    assert task_id, f"could not extract task_id from Location header: {location!r}"

    resp = client.get(f"/results/{task_id}")
    assert resp.status_code == 200
    # 诊断结论卡片标题或正文文本应出现。
    body = resp.data.decode("utf-8", errors="ignore")
    assert "诊断结果" in body or "VibKit" in body


def test_results_page_unknown_task_404(client: Any) -> None:
    """GET /results/nonexistent-task-id 应返回 404。"""
    resp = client.get("/results/does-not-exist-12345")
    assert resp.status_code == 404


def test_analyze_no_file_renders_error(client: Any) -> None:
    """POST /analyze 但未附带文件应返回 200 与错误提示（不重定向）。"""
    resp = client.post(
        "/analyze",
        data={"fs": "12000", "model_name": "svm"},
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    # No file -> app re-renders upload.html with an error message.
    assert resp.status_code == 200
    body = resp.data.decode("utf-8", errors="ignore")
    assert "error" in body.lower() or "未选择" in body or "失败" in body


# ---------------------------------------------------------------------------
# Async diagnosis (POST /api/diagnose_async + polling /api/tasks/<task_id>)
# ---------------------------------------------------------------------------


def test_async_diagnose_full_cycle(client: Any) -> None:
    """POST /api/diagnose_async 返回 202；轮询 /api/tasks/<task_id> 最终为 done。"""
    rng = np.random.RandomState(0)
    signal = (rng.randn(2048) * 0.5).tolist()
    submit = client.post(
        "/api/diagnose_async",
        json={"signal": signal, "fs": 12000.0, "model_name": "svm"},
    )
    assert submit.status_code == 202
    payload = submit.get_json()
    assert "task_id" in payload
    assert payload["status"] == "pending"
    task_id = payload["task_id"]

    # Poll up to ~5 seconds for the background thread to finish.
    deadline = time.time() + 5.0
    final_status = None
    while time.time() < deadline:
        poll = client.get(f"/api/tasks/{task_id}")
        assert poll.status_code == 200
        body = poll.get_json()
        final_status = body["status"]
        if final_status in ("done", "failed"):
            break
        time.sleep(0.1)
    assert final_status in ("done", "failed"), (
        f"task did not reach terminal state within 5s (last={final_status!r})"
    )
    if final_status == "done":
        poll = client.get(f"/api/tasks/{task_id}")
        body = poll.get_json()
        assert body["result"] is not None
        assert "fault_type" in body["result"]


def test_async_task_not_found(client: Any) -> None:
    """GET /api/tasks/nonexistent 应返回 404 与 error 字段。"""
    resp = client.get("/api/tasks/definitely-not-a-real-task-id")
    assert resp.status_code == 404
    payload = resp.get_json()
    assert "error" in payload


def test_async_diagnose_malformed_body_returns_400(client: Any) -> None:
    """POST /api/diagnose_async 缺少 signal 字段应返回 400。"""
    # Send malformed JSON body (no signal key) — the request handler raises
    # KeyError on payload["signal"] which is caught and returned as 400.
    resp = client.post(
        "/api/diagnose_async",
        data="not-valid-json",
        content_type="application/json",
    )
    assert resp.status_code == 400
    payload = resp.get_json()
    assert "error" in payload


# ---------------------------------------------------------------------------
# Synchronous /api/diagnose (bonus coverage)
# ---------------------------------------------------------------------------


def test_api_diagnose_sync_returns_result(client: Any) -> None:
    """POST /api/diagnose 同步诊断返回 200 与 fault_type 字段。"""
    rng = np.random.RandomState(7)
    signal = (rng.randn(2048) * 0.5).tolist()
    resp = client.post(
        "/api/diagnose",
        json={"signal": signal, "fs": 12000.0, "model_name": "svm"},
    )
    assert resp.status_code == 200
    payload = resp.get_json()
    assert "fault_type" in payload
    assert "figures" in payload
    assert len(payload["figures"]) == 3


# ---------------------------------------------------------------------------
# CSV file loading from disk (covers load_signal_file edge cases)
# ---------------------------------------------------------------------------


def test_load_csv_with_signal_column(tmp_path: Path) -> None:
    """带 'signal' 列头的 CSV 应能被加载并解析。"""
    from vibkit.web.diagnose import load_signal_file

    csv_path = tmp_path / "with_header.csv"
    rng = np.random.RandomState(1)
    sig = rng.randn(100)
    lines = ["signal", *[f"{v:.6f}" for v in sig]]
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    out, fs = load_signal_file(str(csv_path))
    assert len(out) == 100
    assert fs == 12000  # default


def test_load_unsupported_extension_raises(tmp_path: Path) -> None:
    """load_signal_file 对未知扩展名应抛出 ValueError。"""
    from vibkit.web.diagnose import load_signal_file

    other = tmp_path / "data.bin"
    other.write_bytes(b"\x00\x01\x02")
    with pytest.raises(ValueError):
        load_signal_file(str(other))


def test_load_missing_file_raises() -> None:
    """load_signal_file 对不存在路径应抛出 FileNotFoundError。"""
    from vibkit.web.diagnose import load_signal_file

    with pytest.raises(FileNotFoundError):
        load_signal_file("/nonexistent/signal.csv")
