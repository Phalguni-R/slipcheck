"""Tiny SQLite store for processed slips and the human review queue."""
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS slips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    image_path TEXT NOT NULL,
    status TEXT NOT NULL,            -- auto_approved | needs_review
    result_json TEXT NOT NULL,       -- full pipeline output
    corrections_json TEXT,           -- what the human changed (future training data)
    reviewer TEXT,
    resolved_at TEXT
)"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str = "data/slipcheck.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()          # one writer at a time
        with self.lock:
            self.conn.execute(SCHEMA)
            self.conn.commit()

    def add(self, image_path: str, result: dict) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO slips (created_at, image_path, status, result_json) VALUES (?, ?, ?, ?)",
                (now(), image_path, result["status"], json.dumps(result)))
            self.conn.commit()
            return cur.lastrowid

    def get(self, slip_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM slips WHERE id = ?", (slip_id,)).fetchone()
        return self._record(row) if row else None

    def queue(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM slips WHERE status = 'needs_review' AND resolved_at IS NULL ORDER BY id").fetchall()
        return [self._record(r) for r in rows]

    def resolve(self, slip_id: int, corrections: list[dict], reviewer: str | None) -> bool:
        with self.lock:
            cur = self.conn.execute(
                "UPDATE slips SET corrections_json = ?, reviewer = ?, resolved_at = ? WHERE id = ?",
                (json.dumps(corrections), reviewer, now(), slip_id))
            self.conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _record(row) -> dict:
        return {"id": row["id"], "created_at": row["created_at"], "image_path": row["image_path"],
                "status": row["status"], "result": json.loads(row["result_json"]),
                "corrections": json.loads(row["corrections_json"]) if row["corrections_json"] else None,
                "reviewer": row["reviewer"], "resolved_at": row["resolved_at"]}
