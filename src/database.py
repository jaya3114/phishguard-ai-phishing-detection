"""
PhishGuard - SQLite Scan History Store

Persists recent URL scan results and summary statistics locally in
data/processed/scan_history.db using Python's built-in sqlite3 module.
"""

import sqlite3
from pathlib import Path
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "processed" / "scan_history.db"


def _get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the scan_history table if it does not exist."""
    with _get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT NOT NULL,
                verdict TEXT NOT NULL,
                is_phishing INTEGER NOT NULL,
                risk_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                active_model TEXT NOT NULL,
                scanned_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def record_scan(result):
    """Save a completed URL scan result."""
    init_db()
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO scan_history (
                url, verdict, is_phishing, risk_score,
                risk_level, active_model, scanned_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result["url"],
                result["verdict"],
                int(bool(result["is_phishing"])),
                float(result["risk_score"]),
                result["risk_level"],
                result["active_model"],
                now_iso,
            ),
        )
        conn.commit()


def get_recent_scans(limit=15):
    """Return recent scans and aggregate totals."""
    init_db()
    with _get_connection() as conn:
        query = """
            SELECT id, url, verdict, is_phishing, risk_score,
                   risk_level, active_model, scanned_at
            FROM scan_history
            ORDER BY id DESC
        """
        if limit is not None:
            query += " LIMIT ?"
            rows = conn.execute(query, (limit,)).fetchall()
        else:
            rows = conn.execute(query).fetchall()

        stats_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_scans,
                COALESCE(SUM(CASE WHEN is_phishing = 1 THEN 1 ELSE 0 END), 0) AS phishing_count,
                COALESCE(SUM(CASE WHEN is_phishing = 0 THEN 1 ELSE 0 END), 0) AS legitimate_count
            FROM scan_history
            """
        ).fetchone()

    history = [
        {
            "id": row["id"],
            "url": row["url"],
            "verdict": row["verdict"],
            "is_phishing": bool(row["is_phishing"]),
            "risk_score": row["risk_score"],
            "risk_level": row["risk_level"],
            "active_model": row["active_model"],
            "scanned_at": row["scanned_at"],
        }
        for row in rows
    ]

    stats = {
        "total_scans": int(stats_row["total_scans"]),
        "phishing_count": int(stats_row["phishing_count"]),
        "legitimate_count": int(stats_row["legitimate_count"]),
    }

    return {"history": history, "stats": stats}


def clear_history():
    """Delete all saved scan history records."""
    init_db()
    with _get_connection() as conn:
        conn.execute("DELETE FROM scan_history")
        conn.commit()
