from __future__ import annotations

import time

from src.parking_space import ParkingSpace


def format_duration(seconds: float) -> str:
    """Convert seconds → HH:MM:SS string."""
    total = max(0, int(seconds))
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def get_current_duration(space: ParkingSpace, now: float | None = None) -> float:
    """Return seconds elapsed since current confirmed status started."""
    if now is None:
        now = time.time()
    return now - space.current_status_started_at


def get_current_duration_str(space: ParkingSpace, now: float | None = None) -> str:
    return format_duration(get_current_duration(space, now))
