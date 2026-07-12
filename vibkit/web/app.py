"""VibKit Web dashboard — Flask application factory and routes.

This module provides :func:`create_app`, the Flask application factory for the
VibKit web diagnostic dashboard, along with all HTTP routes (page views and
JSON APIs). Flask is an optional dependency; importing this module does not
require Flask to be installed — the dependency is only checked when
:func:`create_app` is actually called.
"""

from __future__ import annotations

import os
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

try:
    from flask import (
        Flask,
        Response,
        abort,
        jsonify,
        redirect,
        render_template,
        request,
        url_for,
    )

    _HAS_FLASK = True
except ImportError:  # pragma: no cover - exercised only when Flask is absent
    _HAS_FLASK = False

from vibkit import __version__

# Module-level thread-safe task store for background async diagnosis jobs.
# Each task is a dict: {"status": "pending|running|done|failed",
# "result": dict|None, "error": str|None}. Access is guarded by
# ``_task_lock`` so concurrent worker threads and request handlers can safely
# read/write entries.
_task_store: dict[str, dict[str, Any]] = {}
_task_lock = threading.Lock()


def _run_diagnosis_task(
    task_id: str,
    signal: list[float],
    fs: float,
    model_name: str,
) -> None:
    """Background worker that runs a single diagnosis and stores the result.

    Updates the ``_task_store`` entry for ``task_id`` under ``_task_lock``:
    transitions ``pending`` -> ``running`` -> ``done`` (or ``failed``).

    ``DiagnosisService`` is imported lazily here (mirroring ``create_app``)
    so the web module remains importable in environments without the full
    diagnosis dependency stack. The helper is only ever dispatched from
    inside ``create_app``, where Flask is already confirmed available.

    Args:
        task_id: Unique task identifier (uuid4 hex).
        signal: Raw signal samples (JSON-deserialized list).
        fs: Sampling frequency (Hz).
        model_name: Model name passed to ``DiagnosisService.diagnose``.
    """
    from vibkit.web.diagnose import DiagnosisService

    with _task_lock:
        _task_store[task_id]["status"] = "running"
    try:
        result = DiagnosisService().diagnose(signal, fs, model_name)
        with _task_lock:
            _task_store[task_id]["status"] = "done"
            _task_store[task_id]["result"] = result
    except Exception as exc:  # noqa: BLE001 - surface error to task store
        with _task_lock:
            _task_store[task_id]["status"] = "failed"
            _task_store[task_id]["error"] = str(exc)


def create_app(config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the VibKit web Flask application.

    Args:
        config: Optional configuration dict merged into ``app.config``.

    Returns:
        The configured :class:`~flask.Flask` application instance.

    Raises:
        ImportError: If Flask is not installed.
    """
    if not _HAS_FLASK:
        raise ImportError(
            'Flask is required for the VibKit web app. Install with: pip install "vibkit[web]"'
        )

    # Imported lazily so that this module remains importable even before the
    # diagnose service is present, and so Flask-missing environments fail fast
    # at the check above rather than here.
    from vibkit.web.diagnose import DiagnosisService, load_signal_file

    templates_dir = Path(__file__).parent / "templates"
    static_dir = Path(__file__).parent / "static"
    app = Flask(
        __name__,
        template_folder=str(templates_dir),
        static_folder=str(static_dir),
    )

    if config:
        app.config.update(config)

    # In-memory diagnosis service and a task_id -> result store.
    app.config["DIAGNOSIS_SERVICE"] = DiagnosisService()
    app.config["RESULTS_STORE"] = {}

    @app.route("/")
    def index() -> str:
        """Render the landing page."""
        return render_template("index.html", version=__version__)

    @app.route("/upload")
    def upload() -> str:
        """Render the signal upload page."""
        return render_template("upload.html")

    @app.route("/analyze", methods=["POST"])
    def analyze() -> str | Response:
        """Accept a signal file upload, run diagnosis, redirect to results."""
        file = request.files.get("signal_file")
        if file is None or not file.filename:
            return render_template("upload.html", error="No file selected.")

        tmp_path: str | None = None
        try:
            # `fs` and `model_name` are accepted from the form; load_signal_file
            # returns the authoritative (signal, fs) used for diagnosis.
            fs = float(request.form.get("fs", 12000))
            model_name = request.form.get("model_name", "svm")
            suffix = Path(file.filename or "").suffix or ".bin"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp_path = tmp.name
                file.save(tmp_path)

            signal, fs = load_signal_file(tmp_path)
            svc = app.config["DIAGNOSIS_SERVICE"]
            result = svc.diagnose(signal, fs, model_name=model_name)

            task_id = uuid.uuid4().hex
            app.config["RESULTS_STORE"][task_id] = result
            return redirect(url_for("results", task_id=task_id))
        except Exception as exc:  # noqa: BLE001 - surface user-friendly error
            return render_template("upload.html", error=f"Analysis failed: {exc}")
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @app.route("/results/<task_id>")
    def results(task_id: str) -> str:
        """Render the diagnosis result page for a given task."""
        store = app.config["RESULTS_STORE"]
        result = store.get(task_id)
        if result is None:
            abort(404)
        return render_template("results.html", result=result)

    @app.route("/api/datasets")
    def api_datasets() -> Response:
        """Return the list of supported dataset names as JSON."""
        datasets = ["CWRU", "PHM", "IMS", "XJTU-SY"]
        return jsonify(datasets)

    @app.route("/api/diagnose", methods=["POST"])
    def api_diagnose() -> Response:
        """Run diagnosis on a JSON-described signal and return the result."""
        try:
            payload = request.get_json(force=True) or {}
            signal = payload["signal"]
            fs = float(payload.get("fs", 12000))
            model_name = payload.get("model_name", "svm")

            svc = app.config["DIAGNOSIS_SERVICE"]
            result = svc.diagnose(signal, fs, model_name=model_name)
            return jsonify(result)
        except Exception as exc:  # noqa: BLE001 - return user-friendly error
            return jsonify({"error": str(exc)}), 400

    @app.route("/api/health")
    def api_health() -> Response:
        """Return service health and version metadata."""
        return jsonify({"status": "ok", "version": __version__})

    @app.route("/api/diagnose_async", methods=["POST"])
    def api_diagnose_async() -> Response:
        """Submit a background diagnosis job and return a task id immediately.

        Accepts a JSON body: ``{"signal": [...], "fs": 12000,
        "model_name": "svm"}``. The diagnosis runs in a daemon thread so
        the request returns immediately with HTTP 202 and a ``task_id``.
        Poll ``GET /api/tasks/<task_id>`` to retrieve the result.

        Returns:
            JSON ``{"task_id": str, "status": "pending"}`` with HTTP 202
            on success, or ``{"error": str}`` with HTTP 400 on a malformed
            request.
        """
        try:
            payload = request.get_json(force=True) or {}
            signal = payload["signal"]
            fs = float(payload.get("fs", 12000))
            model_name = payload.get("model_name", "svm")
        except Exception as exc:  # noqa: BLE001 - malformed request body
            return jsonify({"error": str(exc)}), 400

        task_id = uuid.uuid4().hex
        with _task_lock:
            _task_store[task_id] = {
                "status": "pending",
                "result": None,
                "error": None,
            }
        thread = threading.Thread(
            target=_run_diagnosis_task,
            args=(task_id, signal, fs, model_name),
            daemon=True,
        )
        thread.start()
        return jsonify({"task_id": task_id, "status": "pending"}), 202

    @app.route("/api/tasks/<task_id>")
    def api_tasks(task_id: str) -> Response:
        """Poll the status of a background diagnosis task.

        Args:
            task_id: Task id returned by ``POST /api/diagnose_async``.

        Returns:
            JSON ``{"status": "pending|running|done|failed", "result": ...,
            "error": ...}`` with HTTP 200, or ``{"error": "task not found"}``
            with HTTP 404 if the task id is unknown.
        """
        with _task_lock:
            task = _task_store.get(task_id)
            if task is None:
                return jsonify({"error": "task not found"}), 404
            # Shallow-copy so we don't hand out a reference to the live dict.
            snapshot = dict(task)
        return jsonify(snapshot)

    return app


if __name__ == "__main__":
    port = int(os.environ.get("VIBKIT_PORT", "5000"))
    debug = os.environ.get("VIBKIT_DEBUG", "0") == "1"
    app = create_app()
    print(f"VibKit Web Dashboard starting on http://0.0.0.0:{port} (debug={debug})")
    app.run(host="0.0.0.0", port=port, debug=debug)
