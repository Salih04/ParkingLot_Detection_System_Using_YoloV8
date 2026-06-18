from __future__ import annotations

import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator

from src.occupancy_manager import StatusChange
from src.timer_manager import format_duration

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    REAL    NOT NULL,
    space_id     TEXT    NOT NULL,
    prev_status  TEXT    NOT NULL,
    new_status   TEXT    NOT NULL,
    duration_s   REAL    NOT NULL,
    confidence   REAL    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_space ON events(space_id);
CREATE INDEX IF NOT EXISTS idx_events_ts    ON events(timestamp);

CREATE TABLE IF NOT EXISTS snapshots (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL    NOT NULL,
    occupied  INTEGER NOT NULL,
    empty     INTEGER NOT NULL,
    unknown   INTEGER NOT NULL,
    total     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_snaps_ts ON snapshots(timestamp);
"""


class ParkingDatabase:
    def __init__(self, db_path: Path | str = "logs/parking.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_schema()

    # Connection management
    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        if not hasattr(self._local, "conn"):
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        yield self._local.conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)
            conn.commit()
        logger.info("Database ready: %s", self.db_path)

    # Writers
    def record_event(self, change: StatusChange, duration_before: float) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO events
                       (timestamp, space_id, prev_status, new_status, duration_s, confidence)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        change.timestamp,
                        change.space_id,
                        change.previous_status.value,
                        change.new_status.value,
                        round(duration_before, 2),
                        round(change.confidence, 4),
                    ),
                )
                conn.commit()
        except Exception as e:
            logger.error("DB record_event: %s", e)

    def record_snapshot(self, occupied: int, empty: int, unknown: int, total: int) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    "INSERT INTO snapshots (timestamp, occupied, empty, unknown, total) VALUES (?,?,?,?,?)",
                    (time.time(), occupied, empty, unknown, total),
                )
                conn.commit()
        except Exception as e:
            logger.error("DB record_snapshot: %s", e)

    # Readers / Analytics
    def recent_events(self, limit: int = 50) -> list[dict]:
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT timestamp, space_id, prev_status, new_status, duration_s, confidence
                       FROM events ORDER BY timestamp DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
            return [
                {
                    "timestamp": datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S"),
                    "space_id": r["space_id"],
                    "prev_status": r["prev_status"],
                    "new_status": r["new_status"],
                    "duration": format_duration(r["duration_s"]),
                    "confidence": round(r["confidence"] * 100, 1),
                }
                for r in rows
            ]
        except Exception as e:
            logger.error("DB recent_events: %s", e)
            return []

    def utilization_rates(self, hours: float = 24.0) -> dict[str, float]:
        """Fraction of time (%) each space was OCCUPIED in the last N hours."""
        since = time.time() - hours * 3600
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT space_id,
                              SUM(CASE WHEN new_status='OCCUPIED' THEN duration_s ELSE 0 END) AS occ_s,
                              SUM(duration_s) AS total_s
                       FROM events
                       WHERE timestamp > ? AND new_status IN ('OCCUPIED','EMPTY')
                       GROUP BY space_id""",
                    (since,),
                ).fetchall()
            return {
                r["space_id"]: round(r["occ_s"] / r["total_s"] * 100, 1)
                if r["total_s"] > 0 else 0.0
                for r in rows
            }
        except Exception as e:
            logger.error("DB utilization_rates: %s", e)
            return {}

    def avg_park_duration(self, hours: float = 24.0) -> dict[str, str]:
        """Average occupied session duration per space (formatted HH:MM:SS)."""
        since = time.time() - hours * 3600
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT space_id, AVG(duration_s) as avg_s
                       FROM events
                       WHERE timestamp > ? AND prev_status = 'OCCUPIED'
                       GROUP BY space_id""",
                    (since,),
                ).fetchall()
            return {r["space_id"]: format_duration(r["avg_s"]) for r in rows}
        except Exception as e:
            logger.error("DB avg_park_duration: %s", e)
            return {}

    def occupancy_over_time(self, minutes: int = 60) -> list[dict]:
        """Bucketed occupancy count per minute — for time-series chart."""
        since = time.time() - minutes * 60
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT CAST((timestamp - :since) / 60 AS INTEGER) AS bucket,
                              AVG(occupied) AS avg_occ,
                              AVG(total)    AS avg_total
                       FROM snapshots
                       WHERE timestamp > :since
                       GROUP BY bucket
                       ORDER BY bucket""",
                    {"since": since},
                ).fetchall()
            return [
                {
                    "time": datetime.fromtimestamp(since + r["bucket"] * 60).strftime("%H:%M"),
                    "occupied": round(r["avg_occ"], 1),
                    "total": round(r["avg_total"], 1),
                }
                for r in rows
            ]
        except Exception as e:
            logger.error("DB occupancy_over_time: %s", e)
            return []

    def hourly_breakdown(self, days: int = 7) -> list[dict]:
        """
        Average occupied count per hour-of-day over last N days.
        Returns 24 entries [{hour: 0..23, avg_occupied: float}, ...].
        """
        since = time.time() - days * 86400
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT CAST(strftime('%H', datetime(timestamp, 'unixepoch', 'localtime')) AS INTEGER) AS hr,
                              AVG(occupied) AS avg_occ
                       FROM snapshots
                       WHERE timestamp > ?
                       GROUP BY hr
                       ORDER BY hr""",
                    (since,),
                ).fetchall()
            result = {r["hr"]: round(r["avg_occ"], 2) for r in rows}
            return [{"hour": h, "avg_occupied": result.get(h, 0)} for h in range(24)]
        except Exception as e:
            logger.error("DB hourly_breakdown: %s", e)
            return [{"hour": h, "avg_occupied": 0} for h in range(24)]

    def event_count_per_space(self, hours: float = 24.0) -> dict[str, int]:
        """Number of status changes per space in last N hours."""
        since = time.time() - hours * 3600
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    "SELECT space_id, COUNT(*) as cnt FROM events WHERE timestamp > ? GROUP BY space_id",
                    (since,),
                ).fetchall()
            return {r["space_id"]: r["cnt"] for r in rows}
        except Exception as e:
            logger.error("DB event_count_per_space: %s", e)
            return {}

    def export_events_csv(self, hours: float = 24.0) -> str:
        """Return all events as a CSV string for export."""
        since = time.time() - hours * 3600
        try:
            with self._conn() as conn:
                rows = conn.execute(
                    """SELECT timestamp, space_id, prev_status, new_status, duration_s, confidence
                       FROM events WHERE timestamp > ? ORDER BY timestamp DESC""",
                    (since,),
                ).fetchall()
            lines = ["timestamp,space_id,prev_status,new_status,duration_seconds,duration_hhmmss,confidence"]
            for r in rows:
                ts = datetime.fromtimestamp(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
                lines.append(
                    f"{ts},{r['space_id']},{r['prev_status']},{r['new_status']},"
                    f"{r['duration_s']:.1f},{format_duration(r['duration_s'])},{r['confidence']:.4f}"
                )
            return "\n".join(lines)
        except Exception as e:
            logger.error("DB export_events_csv: %s", e)
            return "error"

    def predict_next_hour(self) -> dict:
        """
        Predict occupancy for the next hour based on 7-day historical hourly averages.
        Returns current hour stats + next-hour forecast + peak hour info.
        """
        from datetime import datetime
        now_hour = datetime.now().hour
        next_hour = (now_hour + 1) % 24
        hourly = self.hourly_breakdown(7)
        hourly_map = {h["hour"]: h["avg_occupied"] for h in hourly}

        # Find total from latest snapshot
        total = 0
        try:
            with self._conn() as conn:
                row = conn.execute(
                    "SELECT total FROM snapshots ORDER BY timestamp DESC LIMIT 1"
                ).fetchone()
                if row:
                    total = row["total"]
        except Exception:
            pass

        now_avg = hourly_map.get(now_hour, 0)
        next_avg = hourly_map.get(next_hour, 0)

        peak_hour = max(hourly_map, key=hourly_map.get) if hourly_map else 0
        quiet_hour = min(hourly_map, key=hourly_map.get) if hourly_map else 0

        return {
            "current_hour": now_hour,
            "next_hour": next_hour,
            "now_avg_occupied": round(now_avg, 1),
            "next_avg_occupied": round(next_avg, 1),
            "next_pct": round(next_avg / total * 100, 1) if total > 0 else 0,
            "trend": "rising" if next_avg > now_avg else ("falling" if next_avg < now_avg else "stable"),
            "peak_hour": peak_hour,
            "quiet_hour": quiet_hour,
            "total_spaces": total,
            "based_on_days": 7,
        }

    def summary(self) -> dict:
        """Aggregated summary for the analytics API endpoint."""
        return {
            "utilization_24h": self.utilization_rates(24),
            "avg_duration_24h": self.avg_park_duration(24),
            "occupancy_chart": self.occupancy_over_time(60),
            "hourly_breakdown": self.hourly_breakdown(7),
            "event_count": self.event_count_per_space(24),
            "recent_events": self.recent_events(20),
        }
