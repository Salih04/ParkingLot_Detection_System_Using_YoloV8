from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

from src.classifier import ClassificationResult
from src.occupancy_manager import OccupancyManager  # used by draw_spaces
from src.parking_space import ParkingSpace, ParkingStatus
from src.timer_manager import get_current_duration_str

# BGR colors
_COLOR_EMPTY = (0, 200, 0)        # green
_COLOR_OCCUPIED = (0, 0, 220)     # red
_COLOR_UNKNOWN = (120, 120, 120)  # gray
_COLOR_PENDING = (0, 200, 255)    # yellow
_COLOR_RESERVED = (200, 140, 0)   # blue
_COLOR_TEXT_BG = (30, 30, 30)
_COLOR_WHITE = (255, 255, 255)
_COLOR_HUD_BG = (20, 20, 20)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_ALPHA = 0.35  # polygon fill transparency


def _status_color(status: ParkingStatus) -> tuple[int, int, int]:
    return {
        ParkingStatus.EMPTY: _COLOR_EMPTY,
        ParkingStatus.OCCUPIED: _COLOR_OCCUPIED,
        ParkingStatus.UNKNOWN: _COLOR_UNKNOWN,
    }.get(status, _COLOR_UNKNOWN)


def _draw_text_with_bg(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    font_scale: float = 0.45,
    thickness: int = 1,
    text_color: tuple = _COLOR_WHITE,
    bg_color: tuple = _COLOR_TEXT_BG,
    padding: int = 3,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
    cv2.rectangle(
        frame,
        (x - padding, y - th - padding),
        (x + tw + padding, y + baseline + padding),
        bg_color,
        -1,
    )
    cv2.putText(frame, text, (x, y), _FONT, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_spaces(
    frame: np.ndarray,
    spaces: list[ParkingSpace],
    results: dict[str, Optional[ClassificationResult]],
    manager: OccupancyManager,
    now: float,
) -> np.ndarray:
    """Draw all parking space polygons and labels onto frame."""
    overlay = frame.copy()

    for space in spaces:
        display_status = manager.get_display_status(space)

        is_pending = (
            space.candidate_status is not None
            and space.candidate_status != space.current_status
            and 0 < space.candidate_count < manager.stable_frames
        )
        if getattr(space, "reserved", False):
            color = _COLOR_RESERVED
        elif is_pending:
            color = _COLOR_PENDING
        else:
            color = _status_color(display_status)

        pts = np.array(space.polygon, dtype=np.int32)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

    # Blend fill
    cv2.addWeighted(overlay, _ALPHA, frame, 1 - _ALPHA, 0, frame)

    # Draw labels
    for space in spaces:
        result = results.get(space.id)
        conf_str = f"{result.confidence * 100:.0f}%" if result and result.confidence > 0 else "--"
        duration = get_current_duration_str(space, now)

        is_pending = (
            space.candidate_status is not None
            and space.candidate_status != space.current_status
            and 0 < space.candidate_count < manager.stable_frames
        )

        if is_pending:
            # Show what the space is transitioning TO, not "UNKNOWN"
            status_text = f">{space.candidate_status.value}"
            color = _COLOR_PENDING
        else:
            status_text = space.current_status.value
            color = _status_color(space.current_status)

        # Abbreviate status so labels fit inside narrow polygons
        abbrev = {"OCCUPIED": "OCC", "EMPTY": "FREE", "UNKNOWN": "UNK"}.get(
            status_text.lstrip(">"), status_text
        )
        if status_text.startswith(">"):
            abbrev = ">" + abbrev
        label = f"{space.id} {abbrev} {duration} {conf_str}"

        # Position label near the top-left of the polygon (not centroid) so
        # adjacent spaces at the same row don't overlap each other.
        pts = np.array(space.polygon, dtype=np.int32)
        x_min = int(pts[:, 0].min())
        y_min = int(pts[:, 1].min())
        frame_h, frame_w = frame.shape[:2]

        # Measure label width and clamp so it doesn't fall off the right edge
        (lw, lh), _ = cv2.getTextSize(label, _FONT, 0.42, 1)
        lx = max(2, min(x_min + 4, frame_w - lw - 8))
        ly = max(14, y_min + lh + 6)

        _draw_text_with_bg(frame, label, lx, ly, font_scale=0.42, text_color=color)

    return frame


def draw_hud(
    frame: np.ndarray,
    spaces: list[ParkingSpace],
    fps: float,
    source_type: str,
    model_path: str,
) -> np.ndarray:
    """Draw heads-up-display stats panel."""
    occupied = sum(1 for s in spaces if s.current_status == ParkingStatus.OCCUPIED)
    empty = sum(1 for s in spaces if s.current_status == ParkingStatus.EMPTY)
    unknown = sum(1 for s in spaces if s.current_status == ParkingStatus.UNKNOWN)
    total = len(spaces)

    lines = [
        f"FPS: {fps:.1f}",
        f"Source: {source_type}",
        f"Total: {total}  Occ: {occupied}  Empty: {empty}  Unk: {unknown}",
        f"Model: {model_path[:40]}",
    ]

    line_h = 18
    pad = 6
    panel_h = len(lines) * line_h + pad * 2
    panel_w = 400

    # Dark HUD background (top-left)
    cv2.rectangle(frame, (0, 0), (panel_w, panel_h), _COLOR_HUD_BG, -1)

    for i, line in enumerate(lines):
        y = pad + (i + 1) * line_h - 2
        cv2.putText(frame, line, (pad, y), _FONT, 0.40, _COLOR_WHITE, 1, cv2.LINE_AA)

    return frame
