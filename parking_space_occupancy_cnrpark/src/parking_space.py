from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class ParkingStatus(Enum):
    EMPTY = "EMPTY"
    OCCUPIED = "OCCUPIED"
    UNKNOWN = "UNKNOWN"


@dataclass
class ParkingSpace:
    id: str
    polygon: list[list[int]]
    current_status: ParkingStatus = ParkingStatus.UNKNOWN
    candidate_status: Optional[ParkingStatus] = None
    candidate_count: int = 0
    last_status_change_time: float = field(default_factory=time.time)
    current_status_started_at: float = field(default_factory=time.time)
    reserved: bool = False  # Reserved spaces shown in blue, excluded from lot stats


def validate_polygon(polygon: list) -> None:
    """Raise ValueError if polygon is invalid."""
    if not isinstance(polygon, list) or len(polygon) < 4:
        raise ValueError(f"Polygon must have at least 4 points, got: {polygon}")
    for i, point in enumerate(polygon):
        if not (isinstance(point, (list, tuple)) and len(point) == 2):
            raise ValueError(f"Point {i} must be [x, y], got: {point}")
        x, y = point
        if not (isinstance(x, (int, float)) and isinstance(y, (int, float))):
            raise ValueError(f"Point {i} coordinates must be numeric, got: {point}")


def load_parking_spaces(path: Path) -> list[ParkingSpace]:
    """Load and validate parking spaces from JSON file."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Parking spaces config not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {path}: {e}") from e

    spaces_data = data.get("spaces", [])
    if not spaces_data:
        raise ValueError(f"No parking spaces defined in {path}")

    spaces: list[ParkingSpace] = []
    seen_ids: set[str] = set()

    for i, entry in enumerate(spaces_data):
        space_id = entry.get("id", "").strip()
        if not space_id:
            raise ValueError(f"Space at index {i} has empty id")
        if space_id in seen_ids:
            raise ValueError(f"Duplicate space id: {space_id}")
        seen_ids.add(space_id)

        polygon = entry.get("polygon", [])
        validate_polygon(polygon)

        now = time.time()
        spaces.append(
            ParkingSpace(
                id=space_id,
                polygon=[[int(p[0]), int(p[1])] for p in polygon],
                current_status=ParkingStatus.UNKNOWN,
                candidate_status=None,
                candidate_count=0,
                last_status_change_time=now,
                current_status_started_at=now,
                reserved=bool(entry.get("reserved", False)),
            )
        )

    logger.info("Loaded %d parking spaces from %s", len(spaces), path)
    return spaces


def save_parking_spaces(spaces: list[ParkingSpace], path: Path) -> None:
    """Serialize parking spaces to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "spaces": [
            {"id": s.id, "polygon": s.polygon, **({"reserved": True} if s.reserved else {})}
            for s in spaces
        ]
    }
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("Saved %d parking spaces to %s", len(spaces), path)
