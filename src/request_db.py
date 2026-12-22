"""SQLite persistence layer for CareGesture patient requests.

Uses Python's built-in `sqlite3` in WAL mode so the webcam script
(`src/live_prediction_v2.py`) and the Streamlit dashboard (`src/dashboard.py`)
can safely read and write `data/caregesture_requests.db` concurrently without
extra servers or dependencies.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "caregesture_requests.db"
HEARTBEAT_PATH = DATA_DIR / "webcam_status.json"

REQUEST_TYPES: list[str] = [
    "Help",
    "Call caregiver",
    "Comfort",
    "Discomfort",
    "Food",
    "Water",
]

# Maps CareGesture v2 predicted meaning keys to dashboard display labels
MEANING_TO_DISPLAY: dict[str, str] = {
    "help": "Help",
    "call_caregiver": "Call caregiver",
    "comfort": "Comfort",
    "discomfort": "Discomfort",
    "food": "Food",
    "water": "Water",
}

VALID_STATUSES: tuple[str, ...] = ("Pending", "Acknowledged", "Completed")


@contextmanager
def _connect(db_path: Path = DB_PATH, immediate: bool = False):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None lets us issue explicit atomic transactions cleanly
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        if immediate:
            conn.execute("BEGIN IMMEDIATE;")
        yield conn
        if conn.in_transaction:
            conn.execute("COMMIT;")
    except Exception:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the patient_requests table, index, and enable WAL mode once."""
    with _connect(db_path, immediate=False) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patient_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_type TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending',
                source TEXT NOT NULL DEFAULT 'manual',
                confidence REAL,
                sub_pose TEXT,
                created_at TEXT NOT NULL,
                acknowledged_at TEXT,
                completed_at TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_requests_status_created
            ON patient_requests (status, created_at DESC)
            """
        )


def create_request(
    request_type: str,
    source: str = "manual",
    confidence: float | None = None,
    sub_pose: str | None = None,
    cooldown_seconds: float = 0.0,
    db_path: Path = DB_PATH,
) -> int | None:
    """Insert a new Pending patient request.

    If `cooldown_seconds > 0`, skips insertion when an identical `request_type`
    from the same `source` was already created within the cooldown window.
    Returns the new row ID, or None if suppressed by cooldown.
    """
    if request_type not in REQUEST_TYPES:
        raise ValueError(f"Unsupported request type: {request_type!r}")

    init_db(db_path)
    now = datetime.now()
    now_str = now.strftime("%Y-%m-%d %H:%M:%S")

    with _connect(db_path, immediate=True) as conn:
        if cooldown_seconds > 0:
            row = conn.execute(
                """
                SELECT created_at FROM patient_requests
                WHERE request_type = ? AND source = ?
                ORDER BY id DESC LIMIT 1
                """,
                (request_type, source),
            ).fetchone()
            if row is not None:
                try:
                    last_dt = datetime.strptime(row["created_at"], "%Y-%m-%d %H:%M:%S")
                    if (now - last_dt).total_seconds() < cooldown_seconds:
                        return None
                except ValueError:
                    pass

        cursor = conn.execute(
            """
            INSERT INTO patient_requests
                (request_type, status, source, confidence, sub_pose, created_at)
            VALUES (?, 'Pending', ?, ?, ?, ?)
            """,
            (request_type, source, confidence, sub_pose, now_str),
        )
        return int(cursor.lastrowid)


def write_webcam_heartbeat(
    status: str,
    fps: float = 0.0,
    hand_detected: bool = False,
    last_label: str = "",
    heartbeat_path: Path = HEARTBEAT_PATH,
) -> None:
    """Atomically write lightweight webcam detector status (no DB schema change)."""
    try:
        heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "status": status,
            "updated_at": _now_iso(),
            "fps": round(float(fps), 1),
            "hand_detected": bool(hand_detected),
            "last_label": str(last_label),
        }
        tmp_path = heartbeat_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp_path, heartbeat_path)
    except OSError:
        pass


def read_webcam_heartbeat(
    stale_after_seconds: float = 6.0,
    heartbeat_path: Path = HEARTBEAT_PATH,
) -> dict:
    """Read webcam heartbeat and classify it as online, offline, or unknown."""
    if not heartbeat_path.exists():
        return {"state": "unknown", "label": "Not started", "fps": 0.0, "updated_at": None, "age_seconds": None}
    try:
        data = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        updated_str = data.get("updated_at")
        status = data.get("status", "stopped")
        age = None
        if updated_str:
            dt = datetime.strptime(updated_str, "%Y-%m-%d %H:%M:%S")
            age = max(0.0, (datetime.now() - dt).total_seconds())
        if status == "online" and age is not None and age <= stale_after_seconds:
            return {
                "state": "online",
                "label": "Detector Online",
                "fps": float(data.get("fps", 0.0)),
                "updated_at": updated_str,
                "age_seconds": age,
                "hand_detected": bool(data.get("hand_detected", False)),
                "last_label": str(data.get("last_label", "")),
            }
        return {
            "state": "offline",
            "label": "Detector Offline",
            "fps": 0.0,
            "updated_at": updated_str,
            "age_seconds": age,
            "hand_detected": False,
            "last_label": str(data.get("last_label", "")),
        }
    except (OSError, ValueError, json.JSONDecodeError):
        return {"state": "unknown", "label": "Status unavailable", "fps": 0.0, "updated_at": None, "age_seconds": None}


def acknowledge_request(request_id: int, db_path: Path = DB_PATH) -> bool:
    """Transition a Pending request to Acknowledged."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE patient_requests
            SET status = 'Acknowledged', acknowledged_at = ?
            WHERE id = ? AND status = 'Pending'
            """,
            (_now_iso(), int(request_id)),
        )
        conn.commit()
        return cur.rowcount > 0


def complete_request(request_id: int, db_path: Path = DB_PATH) -> bool:
    """Transition a Pending or Acknowledged request to Completed."""
    init_db(db_path)
    now_str = _now_iso()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE patient_requests
            SET status = 'Completed',
                acknowledged_at = COALESCE(acknowledged_at, ?),
                completed_at = ?
            WHERE id = ? AND status IN ('Pending', 'Acknowledged')
            """,
            (now_str, now_str, int(request_id)),
        )
        conn.commit()
        return cur.rowcount > 0


def get_counts(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return counts for Pending, Acknowledged, Completed, and Total."""
    init_db(db_path)
    counts = {"Pending": 0, "Acknowledged": 0, "Completed": 0, "Total": 0}
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM patient_requests GROUP BY status"
        ).fetchall()
    for row in rows:
        if row["status"] in counts:
            counts[row["status"]] = int(row["cnt"])
            counts["Total"] += int(row["cnt"])
    return counts


def list_requests(
    statuses: list[str] | None = None,
    request_types: list[str] | None = None,
    sources: list[str] | None = None,
    limit: int = 200,
    order: str = "DESC",
    db_path: Path = DB_PATH,
) -> list[dict]:
    """Return filtered patient requests as a list of plain dicts."""
    init_db(db_path)
    clauses: list[str] = []
    params: list = []

    if statuses:
        placeholders = ",".join("?" for _ in statuses)
        clauses.append(f"status IN ({placeholders})")
        params.extend(statuses)
    if request_types:
        placeholders = ",".join("?" for _ in request_types)
        clauses.append(f"request_type IN ({placeholders})")
        params.extend(request_types)
    if sources:
        placeholders = ",".join("?" for _ in sources)
        clauses.append(f"source IN ({placeholders})")
        params.extend(sources)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sort_dir = "ASC" if str(order).upper() == "ASC" else "DESC"

    sql = f"""
        SELECT id, request_type, status, source, confidence, sub_pose,
               created_at, acknowledged_at, completed_at
        FROM patient_requests
        {where_sql}
        ORDER BY
            CASE status
                WHEN 'Pending' THEN 0
                WHEN 'Acknowledged' THEN 1
                ELSE 2
            END,
            id {sort_dir}
        LIMIT ?
    """
    params.append(int(limit))

    with _connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def get_request_stats_by_type(db_path: Path = DB_PATH) -> dict[str, int]:
    """Return total request count for every supported request type."""
    init_db(db_path)
    stats = {rt: 0 for rt in REQUEST_TYPES}
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT request_type, COUNT(*) AS cnt FROM patient_requests GROUP BY request_type"
        ).fetchall()
    for row in rows:
        if row["request_type"] in stats:
            stats[row["request_type"]] = int(row["cnt"])
    return stats


def get_recent_activity(limit: int = 8, db_path: Path = DB_PATH) -> list[dict]:
    """Return the latest request lifecycle events (created/acknowledged/completed)."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, request_type, status, source, created_at, acknowledged_at, completed_at
            FROM patient_requests
            ORDER BY
                COALESCE(completed_at, acknowledged_at, created_at) DESC,
                CASE status
                    WHEN 'Completed' THEN 0
                    WHEN 'Acknowledged' THEN 1
                    ELSE 2
                END,
                id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()

    events = []
    for r in rows:
        event_time = r["completed_at"] or r["acknowledged_at"] or r["created_at"]
        events.append({
            "id": int(r["id"]),
            "request_type": r["request_type"],
            "status": r["status"],
            "source": r["source"],
            "event_time": event_time,
        })
    return events


def seed_demo_requests(db_path: Path = DB_PATH) -> int:
    """Insert a small batch of sample manual requests for demonstration."""
    init_db(db_path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    samples = [
        ("Help", "Pending", "manual", None, None, now, None, None),
        ("Water", "Pending", "manual", None, None, now, None, None),
        ("Call caregiver", "Acknowledged", "manual", None, None, now, now, None),
        ("Comfort", "Completed", "manual", None, None, now, now, now),
    ]
    with _connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO patient_requests
                (request_type, status, source, confidence, sub_pose,
                 created_at, acknowledged_at, completed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            samples,
        )
        conn.commit()
    return len(samples)


def clear_manual_requests(db_path: Path = DB_PATH) -> int:
    """Delete only rows created with source='manual'."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM patient_requests WHERE source = 'manual'")
        conn.commit()
        return cur.rowcount


def clear_all_requests(db_path: Path = DB_PATH) -> int:
    """Delete all patient request rows."""
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute("DELETE FROM patient_requests")
        conn.commit()
        return cur.rowcount
