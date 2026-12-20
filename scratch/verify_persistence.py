"""
End-to-end verification for SQLite persistence + PDF generation.
Run with:  python scratch/verify_persistence.py
"""

import sys, json, tempfile, threading, urllib.request
from pathlib import Path

# Make sure the workspace root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from storage import HistoryStore
from ml_engine import DiabetesMLEngine
import app as app_mod
from http.server import ThreadingHTTPServer

# ── Isolated temp DB ──────────────────────────────────────────────────────────
tmp_db = Path(tempfile.gettempdir()) / "glucosense_test_verify.db"
if tmp_db.exists():
    tmp_db.unlink()

app_mod.STORE = HistoryStore(db_path=tmp_db)
app_mod.ENGINE = DiabetesMLEngine(store=app_mod.STORE)

srv = ThreadingHTTPServer(("127.0.0.1", 0), app_mod.AppRequestHandler)
port = srv.server_address[1]
t = threading.Thread(target=srv.serve_forever, daemon=True)
t.start()
base = f"http://127.0.0.1:{port}"


def get_raw(path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        assert r.status == 200
        return r.read()


def post(path, payload):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


# ── 1. Session creation ───────────────────────────────────────────────────────
sess = post("/api/sessions", {"action": "create", "title": "Verify Session"})["session"]
print("Session created:", sess["title"])

# ── 2. Random patient & single diagnosis ─────────────────────────────────────
rp = json.loads(get_raw("/api/random-patient?outcome=1").decode("utf-8"))
diag = post(
    "/api/diagnoses",
    {
        "session_id": sess["id"],
        "features": rp["values"],
        "patient_label": "Test Patient A",
        "notes": "Verify persistence",
    },
)["diagnosis"]
print("Diagnosis saved:", diag["id"], "Risk:", diag["risk_tier"])

# ── 3. Clinical PDF ───────────────────────────────────────────────────────────
pdf_res = post("/api/reports/clinical-pdf", {"session_id": sess["id"], "diagnosis_id": diag["id"]})
pdf_bytes = get_raw(pdf_res["download_url"])
assert pdf_bytes.startswith(b"%PDF-"), "Clinical PDF not valid"
print("Clinical PDF ok:", len(pdf_bytes), "bytes ->", pdf_res["report"]["file_name"])

# ── 4. Batch scoring + batch PDF ─────────────────────────────────────────────
batch_url = "/api/batch-dataset?threshold=0.5&impute_zeros=true&session_id=" + sess["id"]
batch = json.loads(get_raw(batch_url).decode("utf-8"))
bpdf_res = post(
    "/api/reports/batch-pdf",
    {"session_id": sess["id"], "batch_result": batch, "title": "Test Batch"},
)
bpdf_bytes = get_raw(bpdf_res["download_url"])
assert bpdf_bytes.startswith(b"%PDF-"), "Batch PDF not valid"
print("Batch PDF ok:", len(bpdf_bytes), "bytes ->", bpdf_res["report"]["file_name"])

srv.shutdown()

# ── 5. Restart simulation ─────────────────────────────────────────────────────
store2 = HistoryStore(db_path=tmp_db)
sessions2 = store2.list_sessions()
diags2 = store2.list_diagnoses(sess["id"])
reps2 = store2.list_reports(sess["id"])
tasks2 = store2.list_tasks(sess["id"])

assert len(sessions2) == 1 and sessions2[0]["title"] == "Verify Session"
assert len(diags2) == 1 and diags2[0]["patient_label"] == "Test Patient A"
assert len(reps2) == 2 and all(r["file_exists"] for r in reps2)
assert len(tasks2) >= 4
print("Restart simulation ok: sessions", len(sessions2),
      "| diags", len(diags2), "| pdfs", len(reps2), "| tasks", len(tasks2))

# ── 6. Cleanup ────────────────────────────────────────────────────────────────
for r in reps2:
    p = Path(r["file_path"])
    if p.exists():
        p.unlink()
store2._conn.close()
app_mod.STORE._conn.close()
if tmp_db.exists():
    tmp_db.unlink()

print("\nALL CHECKS PASSED.")
