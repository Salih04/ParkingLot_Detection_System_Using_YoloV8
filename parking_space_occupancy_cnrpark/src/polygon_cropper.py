from __future__ import annotations
import logging
from typing import Literal, Optional
import cv2
import numpy as np

logger = logging.getLogger(__name__)
CropMode = Literal["bbox", "warp"]


def crop_bbox(
    frame: np.ndarray,
    polygon: list[list[int]],
    padding: int = 4,
) -> Optional[np.ndarray]:
    pts = np.array(polygon, dtype=np.int32)
    h, w = frame.shape[:2]

    x, y, bw, bh = cv2.boundingRect(pts)
    # Expand by padding, then clamp to frame bounds
    x1 = max(0, x - padding)
    y1 = max(0, y - padding)
    x2 = min(w, x + bw + padding)
    y2 = min(h, y + bh + padding)

    if x2 <= x1 or y2 <= y1:
        logger.debug("Crop region degenerate after clamping: (%d,%d,%d,%d)", x1, y1, x2, y2)
        return None

    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return None

    # Build local mask
    local_pts = pts - np.array([x1, y1], dtype=np.int32)
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local_pts], 255)
    crop = cv2.bitwise_and(crop, crop, mask=mask)
    return crop


def crop_warp(frame: np.ndarray, polygon: list[list[int]]) -> Optional[np.ndarray]:
    if len(polygon) != 4:
        logger.debug("Warp mode requires exactly 4 points; falling back to bbox")
        return crop_bbox(frame, polygon)

    pts = np.array(polygon, dtype=np.float32)

    # Determine output rect size from bounding rect
    x, y, bw, bh = cv2.boundingRect(np.array(polygon, dtype=np.int32))
    if bw <= 0 or bh <= 0:
        return None

    dst = np.array(
        [[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]],
        dtype=np.float32,
    )

    try:
        M = cv2.getPerspectiveTransform(pts, dst)
        warped = cv2.warpPerspective(frame, M, (bw, bh))
        return warped
    except cv2.error as e:
        logger.warning("Perspective transform failed: %s; falling back to bbox", e)
        return crop_bbox(frame, polygon)


def crop_parking_space(
    frame: np.ndarray,
    polygon: list[list[int]],
    mode: CropMode = "bbox",
) -> Optional[np.ndarray]:
    if frame is None or frame.size == 0:
        return None
    if not polygon or len(polygon) < 4:
        return None
    try:
        if mode == "warp":
            return crop_warp(frame, polygon)
        return crop_bbox(frame, polygon)
    except Exception as e:
        logger.warning("Crop failed for polygon %s: %s", polygon, e)
        return None
