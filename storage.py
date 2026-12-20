"""
Persistent SQLite Storage for DiaPredict AI.

Stores sessions, clinical diagnoses, generated PDF report records, task logs
(batch screenings, benchmarks, custom model trainings), and custom model
registry entries so all work survives server stops and restarts.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "glucosense_history.db"
REPORTS_DIR = BASE_DIR / "reports"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _new_id(prefix: str) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def _resolve_report_path(file_path: str | Path, file_name: str) -> Path:
    """Resolve a report PDF path, falling back to local REPORTS_DIR if moved across machines."""
    candidate = Path(file_path)
    if candidate.is_file():
        return candidate
    local = REPORTS_DIR / file_name
    if local.is_file():
        return local
    return candidate


def _resolve_model_path(file_path: str | Path) -> Path:
    """Resolve a saved model/scaler artifact path, falling back to local SAVED_MODELS_DIR."""
    candidate = Path(file_path)
    if candidate.is_file():
        return candidate
    local = SAVED_MODELS_DIR / candidate.name
    if local.is_file():
        return local
    return candidate


class HistoryStore:
    """Thread-safe SQLite repository for sessions, diagnoses, tasks, and reports."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA foreign_keys = ON;

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    last_active_at TEXT NOT NULL,
                    notes TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS diagnoses (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    patient_label TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    features_json TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    impute_zeros INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    probability_pct REAL NOT NULL,
                    prediction INTEGER NOT NULL,
                    prediction_label TEXT NOT NULL,
                    risk_tier TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'completed',
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    diagnosis_id TEXT,
                    task_id TEXT,
                    report_type TEXT NOT NULL,
                    title TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS custom_models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    algorithm TEXT NOT NULL,
                    source TEXT NOT NULL,
                    use_engineered_features INTEGER NOT NULL,
                    impute_strategy TEXT NOT NULL,
                    impute_values_json TEXT NOT NULL,
                    feature_names_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    scaler_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    # ---------- Sessions ----------
    def ensure_session(self, session_id: str | None = None, title: str | None = None) -> dict[str, Any]:
        with self._lock:
            now = _now_iso()
            if session_id:
                row = self._conn.execute(
                    "SELECT * FROM sessions WHERE id = ?", (session_id,)
                ).fetchone()
                if row:
                    self._conn.execute(
                        "UPDATE sessions SET last_active_at = ? WHERE id = ?",
                        (now, session_id),
                    )
                    self._conn.commit()
                    return self._session_row_to_dict(
                        self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
                    )

            new_id = session_id or _new_id("sess")
            sess_title = title or f"Session {datetime.now().strftime('%b %d, %H:%M')}"
            self._conn.execute(
                "INSERT INTO sessions (id, title, started_at, last_active_at, notes) VALUES (?, ?, ?, ?, '')",
                (new_id, sess_title, now, now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (new_id,)).fetchone()
            return self._session_row_to_dict(row)

    def create_session(self, title: str | None = None, notes: str = "") -> dict[str, Any]:
        with self._lock:
            now = _now_iso()
            new_id = _new_id("sess")
            sess_title = title.strip() if title and title.strip() else f"Session {datetime.now().strftime('%b %d, %H:%M:%S')}"
            self._conn.execute(
                "INSERT INTO sessions (id, title, started_at, last_active_at, notes) VALUES (?, ?, ?, ?, ?)",
                (new_id, sess_title, now, now, notes),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (new_id,)).fetchone()
            return self._session_row_to_dict(row)

    def rename_session(self, session_id: str, title: str) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET title = ?, last_active_at = ? WHERE id = ?",
                (title.strip(), _now_iso(), session_id),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return self._session_row_to_dict(row) if row else None

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.*,
                    (SELECT COUNT(*) FROM diagnoses d WHERE d.session_id = s.id) AS diagnosis_count,
                    (SELECT COUNT(*) FROM reports r WHERE r.session_id = s.id) AS report_count,
                    (SELECT COUNT(*) FROM tasks t WHERE t.session_id = s.id) AS task_count
                FROM sessions s
                ORDER BY s.last_active_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def _touch_session(self, session_id: str) -> None:
        self._conn.execute(
            "UPDATE sessions SET last_active_at = ? WHERE id = ?",
            (_now_iso(), session_id),
        )

    @staticmethod
    def _session_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    # ---------- Diagnoses ----------
    def save_diagnosis(
        self,
        session_id: str,
        features: dict[str, Any],
        result: dict[str, Any],
        patient_label: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        self.ensure_session(session_id)
        with self._lock:
            diag_id = _new_id("diag")
            now = _now_iso()
            model_used = result.get("model_used", {})
            self._conn.execute(
                """
                INSERT INTO diagnoses (
                    id, session_id, created_at, patient_label, notes,
                    features_json, threshold, impute_zeros,
                    model_id, model_name, probability_pct, prediction,
                    prediction_label, risk_tier, result_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    diag_id,
                    session_id,
                    now,
                    patient_label.strip(),
                    notes.strip(),
                    json.dumps(features),
                    float(result.get("threshold", 0.5)),
                    1 if result.get("impute_zeros", True) else 0,
                    str(model_used.get("id", "saved_logreg")),
                    str(model_used.get("name", "Logistic Regression")),
                    float(result.get("probability_pct", 0.0)),
                    int(result.get("prediction", 0)),
                    str(result.get("prediction_label", "")),
                    str(result.get("risk_tier", "")),
                    json.dumps(result),
                ),
            )
            # Also log as a task for unified task timeline
            label_prefix = f"{patient_label.strip()} — " if patient_label.strip() else ""
            task_id = _new_id("task")
            self._conn.execute(
                """
                INSERT INTO tasks (id, session_id, task_type, title, summary, status, payload_json, created_at)
                VALUES (?, ?, 'diagnosis', ?, ?, 'completed', ?, ?)
                """,
                (
                    task_id,
                    session_id,
                    f"{label_prefix}{result.get('risk_tier', 'Diagnosis')} ({result.get('probability_pct', 0)}%)",
                    f"Model: {model_used.get('name', 'Model')} • Glucose {features.get('Glucose')}, BMI {features.get('BMI')}, Age {features.get('Age')}",
                    json.dumps({"diagnosis_id": diag_id}),
                    now,
                ),
            )
            self._touch_session(session_id)
            self._conn.commit()
            return self.get_diagnosis_unlocked(diag_id)

    def get_diagnosis_unlocked(self, diag_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            """
            SELECT d.*, s.title AS session_title
            FROM diagnoses d
            LEFT JOIN sessions s ON s.id = d.session_id
            WHERE d.id = ?
            """,
            (diag_id,),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["features"] = json.loads(d.pop("features_json"))
        d["result"] = json.loads(d.pop("result_json"))
        d["impute_zeros"] = bool(d["impute_zeros"])
        return d

    def get_diagnosis(self, diag_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self.get_diagnosis_unlocked(diag_id)

    def list_diagnoses(self, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            query = """
                SELECT d.*, s.title AS session_title,
                    (SELECT r.id FROM reports r WHERE r.diagnosis_id = d.id ORDER BY r.created_at DESC LIMIT 1) AS latest_report_id
                FROM diagnoses d
                LEFT JOIN sessions s ON s.id = d.session_id
            """
            params: list[Any] = []
            if session_id and session_id != "all":
                query += " WHERE d.session_id = ?"
                params.append(session_id)
            query += " ORDER BY d.created_at DESC LIMIT ?"
            params.append(limit)
            rows = self._conn.execute(query, params).fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["features"] = json.loads(d.pop("features_json"))
                d["result"] = json.loads(d.pop("result_json"))
                d["impute_zeros"] = bool(d["impute_zeros"])
                out.append(d)
            return out

    def delete_diagnosis(self, diag_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM diagnoses WHERE id = ?", (diag_id,))
            self._conn.execute(
                "DELETE FROM tasks WHERE task_type = 'diagnosis' AND json_extract(payload_json, '$.diagnosis_id') = ?",
                (diag_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ---------- Tasks ----------
    def log_task(
        self,
        session_id: str,
        task_type: str,
        title: str,
        summary: str,
        payload: dict[str, Any],
        status: str = "completed",
    ) -> dict[str, Any]:
        self.ensure_session(session_id)
        with self._lock:
            task_id = _new_id("task")
            now = _now_iso()
            self._conn.execute(
                """
                INSERT INTO tasks (id, session_id, task_type, title, summary, status, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (task_id, session_id, task_type, title, summary, status, json.dumps(payload), now),
            )
            self._touch_session(session_id)
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            return item

    def list_tasks(
        self,
        session_id: str | None = None,
        task_type: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        with self._lock:
            query = """
                SELECT t.*, s.title AS session_title
                FROM tasks t
                LEFT JOIN sessions s ON s.id = t.session_id
                WHERE 1=1
            """
            params: list[Any] = []
            if session_id and session_id != "all":
                query += " AND t.session_id = ?"
                params.append(session_id)
            if task_type and task_type != "all":
                query += " AND t.task_type = ?"
                params.append(task_type)
            query += " ORDER BY t.created_at DESC LIMIT ?"
            params.append(limit)
            rows = self._conn.execute(query, params).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json"))
                out.append(item)
            return out

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["payload"] = json.loads(item.pop("payload_json"))
            return item

    # ---------- Reports ----------
    def save_report_record(
        self,
        session_id: str,
        report_type: str,
        title: str,
        file_name: str,
        file_path: Path,
        diagnosis_id: str | None = None,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        self.ensure_session(session_id)
        with self._lock:
            report_id = _new_id("rep")
            now = _now_iso()
            self._conn.execute(
                """
                INSERT INTO reports (
                    id, session_id, diagnosis_id, task_id, report_type, title, file_name, file_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_id,
                    session_id,
                    diagnosis_id,
                    task_id,
                    report_type,
                    title,
                    file_name,
                    str(file_path),
                    now,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO tasks (id, session_id, task_type, title, summary, status, payload_json, created_at)
                VALUES (?, ?, 'pdf_report', ?, ?, 'completed', ?, ?)
                """,
                (
                    _new_id("task"),
                    session_id,
                    f"PDF Report: {title}",
                    f"Saved as {file_name}",
                    json.dumps({"report_id": report_id, "diagnosis_id": diagnosis_id}),
                    now,
                ),
            )
            self._touch_session(session_id)
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            return dict(row)

    def list_reports(self, session_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        with self._lock:
            query = """
                SELECT r.*, s.title AS session_title
                FROM reports r
                LEFT JOIN sessions s ON s.id = r.session_id
            """
            params: list[Any] = []
            if session_id and session_id != "all":
                query += " WHERE r.session_id = ?"
                params.append(session_id)
            query += " ORDER BY r.created_at DESC LIMIT ?"
            params.append(limit)
            rows = self._conn.execute(query, params).fetchall()
            out = []
            for row in rows:
                item = dict(row)
                resolved = _resolve_report_path(item["file_path"], item["file_name"])
                item["file_path"] = str(resolved)
                item["file_exists"] = resolved.is_file()
                out.append(item)
            return out

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            resolved = _resolve_report_path(item["file_path"], item["file_name"])
            item["file_path"] = str(resolved)
            item["file_exists"] = resolved.is_file()
            return item

    # ---------- Custom Models Registry ----------
    def save_custom_model(self, info: dict[str, Any], model_path: Path, scaler_path: Path) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO custom_models (
                    id, name, algorithm, source, use_engineered_features,
                    impute_strategy, impute_values_json, feature_names_json,
                    metrics_json, params_json, model_path, scaler_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    info["id"],
                    info["name"],
                    info["algorithm"],
                    info["source"],
                    1 if info["use_engineered_features"] else 0,
                    info["impute_strategy"],
                    json.dumps(info["impute_values"]),
                    json.dumps(info["feature_names"]),
                    json.dumps(info.get("metrics") or {}),
                    json.dumps(info.get("params") or {}),
                    str(model_path),
                    str(scaler_path),
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def list_custom_models(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM custom_models ORDER BY created_at ASC").fetchall()
            out = []
            for row in rows:
                d = dict(row)
                d["use_engineered_features"] = bool(d["use_engineered_features"])
                d["impute_values"] = json.loads(d.pop("impute_values_json"))
                d["feature_names"] = json.loads(d.pop("feature_names_json"))
                d["metrics"] = json.loads(d.pop("metrics_json"))
                d["params"] = json.loads(d.pop("params_json"))
                d["model_path"] = str(_resolve_model_path(d["model_path"]))
                d["scaler_path"] = str(_resolve_model_path(d["scaler_path"]))
                out.append(d)
            return out
