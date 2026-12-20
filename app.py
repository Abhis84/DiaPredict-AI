"""
Diabetes Risk Prediction & ML Analytics Web Server.

Zero-dependency HTTP server built on Python's ThreadingHTTPServer serving the
interactive clinical ML dashboard, persistent SQLite session/task history,
PDF report generation, and REST API powered by ml_engine.py.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import traceback
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
import uuid
from urllib.parse import parse_qs, urlparse

from ml_engine import DATA_PATH, DiabetesMLEngine
from pdf_report import generate_batch_pdf, generate_clinical_pdf
from storage import REPORTS_DIR, HistoryStore

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _parse_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() not in ("false", "0", "no", "off", "")
    return bool(val)

STORE = HistoryStore()
ENGINE = DiabetesMLEngine(store=STORE)


class AppRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler for static UI assets, JSON ML endpoints, persistence, and PDFs."""

    server_version = "DiabetesMLStudio/2.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[HTTP] {self.address_string()} - {format % args}")

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(
        self,
        path: Path,
        content_type: str | None = None,
        disposition: str | None = None,
    ) -> None:
        if not path.is_file():
            self._send_json({"error": "File not found"}, HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        mime = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if mime.startswith("text/") or mime in ("application/javascript", "application/json"):
            mime = f"{mime}; charset=utf-8"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        if disposition:
            self.send_header("Content-Disposition", disposition)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        try:
            if path in ("/", "/index.html"):
                self._send_file(STATIC_DIR / "index.html", "text/html")
                return

            if path.startswith("/static/"):
                rel = path.removeprefix("/static/")
                target = (STATIC_DIR / rel).resolve()
                if not target.is_relative_to(STATIC_DIR.resolve()):
                    self._send_json({"error": "Forbidden"}, HTTPStatus.FORBIDDEN)
                    return
                self._send_file(target)
                return

            if path == "/api/health":
                self._send_json({"status": "ok", "active_model": ENGINE.active_model_info["name"]})
                return

            if path == "/api/metadata":
                self._send_json(ENGINE.get_metadata())
                return

            if path == "/api/random-patient":
                outcome_str = qs.get("outcome", [None])[0]
                outcome_filter = int(outcome_str) if outcome_str in ("0", "1") else None
                self._send_json(ENGINE.get_random_patient(outcome_filter))
                return

            if path == "/api/sample-csv":
                sample_lines = DATA_PATH.read_text(encoding="utf-8").splitlines()[:26]
                data = ("\n".join(sample_lines) + "\n").encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="diabetes_sample.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/batch-dataset":
                threshold = float(qs.get("threshold", ["0.5"])[0])
                impute_zeros = qs.get("impute_zeros", ["true"])[0].lower() != "false"
                model_id = qs.get("model_id", [None])[0]
                session_id = qs.get("session_id", [None])[0]
                csv_text = DATA_PATH.read_text(encoding="utf-8")
                result = ENGINE.predict_batch_csv(
                    csv_text=csv_text,
                    threshold=threshold,
                    impute_zeros=impute_zeros,
                    model_id=model_id,
                )
                if session_id:
                    STORE.log_task(
                        session_id=session_id,
                        task_type="batch_screening",
                        title=f"Batch Screening: diabetes.csv ({result['total_rows']} rows)",
                        summary=f"Pos: {result['positive_count']} ({result['positive_rate_pct']}%) • Model: {result['model_used']['name']}",
                        payload=result,
                    )
                self._send_json(result)
                return

            if path == "/api/benchmark":
                test_size = float(qs.get("test_size", ["0.2"])[0])
                n_splits = int(qs.get("n_splits", ["10"])[0])
                impute_strategy = qs.get("impute_strategy", ["mean"])[0]
                use_engineered = qs.get("use_engineered", ["true"])[0].lower() != "false"
                session_id = qs.get("session_id", [None])[0]
                log_flag = qs.get("log", ["false"])[0].lower() == "true"
                result = ENGINE.run_benchmark(
                    test_size=test_size,
                    n_splits=n_splits,
                    impute_strategy=impute_strategy,
                    use_engineered_features=use_engineered,
                )
                if session_id and log_flag:
                    top = result["leaderboard"][0]
                    STORE.log_task(
                        session_id=session_id,
                        task_type="benchmark",
                        title=f"6-Model Benchmark ({n_splits}-fold CV, {int(test_size*100)}% test)",
                        summary=f"Top: {top['model']} (AUC {top['auc']}, Test {top['test_accuracy_pct']}%)",
                        payload=result,
                    )
                self._send_json(result)
                return

            if path == "/api/eda":
                self._send_json(ENGINE.get_eda_summary())
                return

            # ---------- Persistence Endpoints ----------
            if path == "/api/sessions":
                self._send_json({"sessions": STORE.list_sessions()})
                return

            if path == "/api/diagnoses":
                session_id = qs.get("session_id", ["all"])[0]
                self._send_json({"diagnoses": STORE.list_diagnoses(session_id=session_id)})
                return

            if path == "/api/tasks":
                session_id = qs.get("session_id", ["all"])[0]
                task_type = qs.get("task_type", ["all"])[0]
                self._send_json({"tasks": STORE.list_tasks(session_id=session_id, task_type=task_type)})
                return

            if path == "/api/task":
                task_id = qs.get("task_id", [None])[0]
                if not task_id:
                    raise ValueError("task_id is required.")
                task = STORE.get_task(task_id)
                if not task:
                    self._send_json({"error": "Task not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json({"task": task})
                return

            if path == "/api/reports":
                session_id = qs.get("session_id", ["all"])[0]
                self._send_json({"reports": STORE.list_reports(session_id=session_id)})
                return

            if path == "/api/reports/download":
                report_id = qs.get("report_id", [None])[0]
                inline = qs.get("inline", ["0"])[0] == "1"
                if not report_id:
                    raise ValueError("report_id is required.")
                rep = STORE.get_report(report_id)
                if not rep:
                    self._send_json({"error": "Report not found"}, HTTPStatus.NOT_FOUND)
                    return
                pdf_path = Path(rep["file_path"])
                disp_type = "inline" if inline else "attachment"
                self._send_file(
                    pdf_path,
                    content_type="application/pdf",
                    disposition=f'{disp_type}; filename="{rep["file_name"]}"',
                )
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/predict":
                result = ENGINE.predict_single(
                    payload=body.get("features", body),
                    threshold=float(body.get("threshold", 0.5)),
                    impute_zeros=_parse_bool(body.get("impute_zeros"), True),
                    model_id=body.get("model_id"),
                )
                self._send_json(result)
                return

            if path == "/api/batch-predict":
                csv_text = body.get("csv_text", "")
                if not csv_text.strip():
                    raise ValueError("No CSV content provided.")
                result = ENGINE.predict_batch_csv(
                    csv_text=csv_text,
                    threshold=float(body.get("threshold", 0.5)),
                    impute_zeros=_parse_bool(body.get("impute_zeros"), True),
                    model_id=body.get("model_id"),
                )
                session_id = body.get("session_id")
                file_name = body.get("file_name", "uploaded.csv")
                if session_id:
                    STORE.log_task(
                        session_id=session_id,
                        task_type="batch_screening",
                        title=f"Batch Screening: {file_name} ({result['total_rows']} rows)",
                        summary=f"Pos: {result['positive_count']} ({result['positive_rate_pct']}%) • Model: {result['model_used']['name']}",
                        payload=result,
                    )
                self._send_json(result)
                return

            if path == "/api/activate-model":
                model_id = body.get("model_id")
                if not model_id:
                    raise ValueError("model_id is required.")
                self._send_json({"active_model": ENGINE.activate_model(str(model_id))})
                return

            # ---------- Session & History Endpoints ----------
            if path == "/api/sessions":
                action = body.get("action", "ensure")
                if action == "create":
                    sess = STORE.create_session(title=body.get("title"), notes=body.get("notes", ""))
                else:
                    sess = STORE.ensure_session(session_id=body.get("session_id"), title=body.get("title"))
                self._send_json({"session": sess, "sessions": STORE.list_sessions()})
                return

            if path == "/api/sessions/rename":
                session_id = body.get("session_id")
                title = body.get("title", "")
                if not session_id or not title.strip():
                    raise ValueError("session_id and title are required.")
                sess = STORE.rename_session(str(session_id), str(title))
                self._send_json({"session": sess, "sessions": STORE.list_sessions()})
                return

            if path == "/api/diagnoses":
                session_id = str(body.get("session_id") or STORE.ensure_session()["id"])
                features = body.get("features") or {}
                threshold = float(body.get("threshold", 0.5))
                impute_zeros = _parse_bool(body.get("impute_zeros"), True)
                model_id = body.get("model_id")
                patient_label = str(body.get("patient_label") or "")
                notes = str(body.get("notes") or "")

                result = ENGINE.predict_single(
                    payload=features,
                    threshold=threshold,
                    impute_zeros=impute_zeros,
                    model_id=model_id,
                )
                saved = STORE.save_diagnosis(
                    session_id=session_id,
                    features=features,
                    result=result,
                    patient_label=patient_label,
                    notes=notes,
                )
                self._send_json({"diagnosis": saved})
                return

            if path == "/api/diagnoses/delete":
                diag_id = str(body.get("diagnosis_id", ""))
                if not diag_id:
                    raise ValueError("diagnosis_id is required.")
                deleted = STORE.delete_diagnosis(diag_id)
                self._send_json({"deleted": deleted})
                return

            # ---------- PDF Report Generation ----------
            if path == "/api/reports/clinical-pdf":
                session_id = str(body.get("session_id") or STORE.ensure_session()["id"])
                sess = STORE.ensure_session(session_id)
                diag_id = body.get("diagnosis_id")

                if diag_id:
                    diag = STORE.get_diagnosis(str(diag_id))
                    if not diag:
                        raise ValueError("Diagnosis not found.")
                    features = diag["features"]
                    result = diag["result"]
                    patient_label = str(body.get("patient_label") if body.get("patient_label") is not None else (diag.get("patient_label") or ""))
                    notes = str(body.get("notes") if body.get("notes") is not None else (diag.get("notes") or ""))
                else:
                    features = body.get("features") or {}
                    threshold = float(body.get("threshold", 0.5))
                    impute_zeros = _parse_bool(body.get("impute_zeros"), True)
                    model_id = body.get("model_id")
                    patient_label = str(body.get("patient_label") or "")
                    notes = str(body.get("notes") or "")
                    result = ENGINE.predict_single(
                        payload=features,
                        threshold=threshold,
                        impute_zeros=impute_zeros,
                        model_id=model_id,
                    )
                    diag = STORE.save_diagnosis(
                        session_id=session_id,
                        features=features,
                        result=result,
                        patient_label=patient_label,
                        notes=notes,
                    )
                    diag_id = diag["id"]

                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                file_name = f"clinical_report_{stamp}_{diag_id[-6:]}_{uuid.uuid4().hex[:4]}.pdf"
                pdf_path = REPORTS_DIR / file_name
                title_base = patient_label.strip() or f"Patient Diagnosis ({result['risk_tier']})"
                generate_clinical_pdf(
                    output_path=pdf_path,
                    features=features,
                    prediction_result=result,
                    report_title="Clinical Diabetes Risk Assessment",
                    patient_label=patient_label,
                    notes=notes,
                    session_title=sess["title"],
                    report_id=stamp,
                )
                rep = STORE.save_report_record(
                    session_id=session_id,
                    report_type="clinical_pdf",
                    title=title_base,
                    file_name=file_name,
                    file_path=pdf_path,
                    diagnosis_id=diag_id,
                )
                self._send_json(
                    {
                        "report": rep,
                        "diagnosis": diag,
                        "download_url": f"/api/reports/download?report_id={rep['id']}",
                        "preview_url": f"/api/reports/download?report_id={rep['id']}&inline=1",
                    }
                )
                return

            if path == "/api/reports/batch-pdf":
                session_id = str(body.get("session_id") or STORE.ensure_session()["id"])
                sess = STORE.ensure_session(session_id)
                batch_result = body.get("batch_result")
                if not batch_result:
                    raise ValueError("batch_result payload is required.")
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                file_name = f"batch_screening_report_{stamp}_{uuid.uuid4().hex[:4]}.pdf"
                pdf_path = REPORTS_DIR / file_name
                title = str(body.get("title") or f"Batch Screening ({batch_result.get('total_rows', 0)} records)")
                generate_batch_pdf(
                    output_path=pdf_path,
                    batch_result=batch_result,
                    report_title=title,
                    session_title=sess["title"],
                    report_id=stamp,
                )
                rep = STORE.save_report_record(
                    session_id=session_id,
                    report_type="batch_pdf",
                    title=title,
                    file_name=file_name,
                    file_path=pdf_path,
                )
                self._send_json(
                    {
                        "report": rep,
                        "download_url": f"/api/reports/download?report_id={rep['id']}",
                        "preview_url": f"/api/reports/download?report_id={rep['id']}&inline=1",
                    }
                )
                return

            self._send_json({"error": f"Unknown endpoint: {path}"}, HTTPStatus.NOT_FOUND)

        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)


def run_server(host: str = "127.0.0.1", port: int = 8501, open_browser: bool = False) -> None:
    server = ThreadingHTTPServer((host, port), AppRequestHandler)
    url = f"http://{host}:{port}"
    print(f"Diabetes ML Studio running at {url}")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Diabetes ML Studio Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8501, help="Bind port (default: 8501)")
    parser.add_argument("--open", action="store_true", help="Open browser automatically")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, open_browser=args.open)
