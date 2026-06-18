from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.parking_space import ParkingSpace, ParkingStatus, load_parking_spaces, save_parking_spaces

logger = logging.getLogger(__name__)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_SAVED_COLOR = (0, 255, 0)
_ACTIVE_COLOR = (0, 255, 255)
_POINT_COLOR = (255, 100, 0)


def _auto_id(index: int) -> str:
    letter = chr(ord("A") + index // 99)
    num = (index % 99) + 1
    return f"{letter}{num:02d}"


def _draw_instructions(frame: np.ndarray) -> None:
    instructions = [
        "CLICK: add point",
        "ENTER: save polygon",
        "BACKSPACE: remove last point",
        "R: reset polygon",
        "D: delete last space",
        "S: save to JSON",
        "Q: quit",
    ]
    x, y0 = frame.shape[1] - 240, 20
    for i, line in enumerate(instructions):
        y = y0 + i * 18
        cv2.rectangle(frame, (x - 4, y - 13), (x + 230, y + 4), (30, 30, 30), -1)
        cv2.putText(frame, line, (x, y), _FONT, 0.40, (200, 200, 200), 1, cv2.LINE_AA)


def _draw_saved_spaces(frame: np.ndarray, spaces: list[ParkingSpace]) -> None:
    for space in spaces:
        pts = np.array(space.polygon, dtype=np.int32)
        cv2.polylines(frame, [pts], True, _SAVED_COLOR, 2)
        cx = int(pts[:, 0].mean())
        cy = int(pts[:, 1].mean())
        cv2.putText(frame, space.id, (cx - 10, cy + 5), _FONT, 0.55, _SAVED_COLOR, 2, cv2.LINE_AA)


def _draw_active_polygon(frame: np.ndarray, points: list[list[int]]) -> None:
    for pt in points:
        cv2.circle(frame, (pt[0], pt[1]), 5, _POINT_COLOR, -1)
    if len(points) >= 2:
        pts = np.array(points, dtype=np.int32)
        cv2.polylines(frame, [pts], False, _ACTIVE_COLOR, 1)


def run_polygon_editor(
    first_frame: np.ndarray,
    spaces_path: Path,
    existing_spaces: Optional[list[ParkingSpace]] = None,
    window_name: str = "Parking Space Editor",
) -> list[ParkingSpace]:
    """
    Interactive editor. Returns list of defined ParkingSpace objects.

    Controls:
        Click     = add point
        ENTER     = confirm polygon
        BACKSPACE = remove last point
        R         = reset current polygon
        S         = save to JSON file
        Q         = quit
    """
    saved_spaces: list[ParkingSpace] = list(existing_spaces) if existing_spaces else []
    current_points: list[list[int]] = []

    base_frame = first_frame.copy()

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current_points.append([x, y])

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)

    while True:
        display = base_frame.copy()
        _draw_saved_spaces(display, saved_spaces)
        _draw_active_polygon(display, current_points)
        _draw_instructions(display)

        status_text = f"Spaces: {len(saved_spaces)}  Points: {len(current_points)}"
        cv2.putText(display, status_text, (10, 20), _FONT, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(window_name, display)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("q") or key == 27:  # Q or ESC
            break

        elif key == 13:  # ENTER — confirm current polygon
            if len(current_points) >= 4:
                space_id = _auto_id(len(saved_spaces))
                now = time.time()
                saved_spaces.append(
                    ParkingSpace(
                        id=space_id,
                        polygon=[list(p) for p in current_points],
                        current_status=ParkingStatus.UNKNOWN,
                        last_status_change_time=now,
                        current_status_started_at=now,
                    )
                )
                logger.info("Saved polygon %s with %d points", space_id, len(current_points))
                # Use .clear() not `= []` — rebinding breaks the mouse callback closure
                current_points.clear()
            else:
                logger.warning("Need at least 4 points to define a space (have %d)", len(current_points))

        elif key == ord("r"):  # R — reset current in-progress polygon
            current_points.clear()

        elif key == ord("d"):  # D — delete last confirmed space
            if saved_spaces:
                removed = saved_spaces.pop()
                logger.info("Deleted space %s", removed.id)
            else:
                logger.warning("No saved spaces to delete")

        elif key == 8:  # BACKSPACE — remove last point
            if current_points:
                current_points.pop()

        elif key == ord("s"):  # S — save to JSON
            if saved_spaces:
                save_parking_spaces(saved_spaces, spaces_path)
                logger.info("Saved %d spaces to %s", len(saved_spaces), spaces_path)
                # Show confirmation on screen briefly
                confirm = base_frame.copy()
                cv2.putText(
                    confirm, f"Saved {len(saved_spaces)} spaces!", (10, 50),
                    _FONT, 1.0, (0, 255, 0), 2, cv2.LINE_AA,
                )
                cv2.imshow(window_name, confirm)
                cv2.waitKey(1000)
            else:
                logger.warning("No spaces to save")

    cv2.destroyWindow(window_name)
    return saved_spaces
