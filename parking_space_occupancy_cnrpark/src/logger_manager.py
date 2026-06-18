from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

from src.occupancy_manager import StatusChange
from src.timer_manager import format_duration

logger = logging.getLogger(__name__)

_CSV_HEADERS = [
    "timestamp",
    "space_id",
    "previous_status",
    "new_status",
    "duration_seconds",
    "duration_hhmmss",
    "confidence",
]


class ParkingEventLogger:

    def __init__(self, log_file: Path | str) -> None:
        self.log_file = Path(log_file)
        self._ensure_file()

    def _ensure_file(self) -> None:
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            if not self.log_file.exists():
                with self.log_file.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(_CSV_HEADERS)
                logger.info("Created log file: %s", self.log_file)
        except OSError as e:
            logger.error("Cannot create log file %s: %s", self.log_file, e)

    def log_change(self, change: StatusChange, duration_before_change: float) -> None:
        try:
            ts = datetime.fromtimestamp(change.timestamp).strftime("%Y-%m-%d %H:%M:%S")
            row = [
                ts,
                change.space_id,
                change.previous_status.value,
                change.new_status.value,
                f"{duration_before_change:.1f}",
                format_duration(duration_before_change),
                f"{change.confidence:.4f}",
            ]
            with self.log_file.open("a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(row)
                f.flush()
        except OSError as e:
            logger.error("Failed to write log entry: %s", e)
