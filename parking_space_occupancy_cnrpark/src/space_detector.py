
from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def detect_parking_spaces(
    frame: np.ndarray,
    min_area: int = 1200,
    max_area: int = 120_000,
    line_threshold: int = 35,
    min_line_length: int = 28,
    max_line_gap: int = 18,
    cluster_gap: int = 14,
) -> list[list[list[int]]]:
    """
    Detect candidate parking space polygons from a camera frame.

    Returns list of 4-point polygons [[x,y], ...], clockwise from top-left.
    Returns a fallback uniform grid when detection finds too few lines.
    """
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Boost contrast for low-light / faded marking scenarios
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)

    edges = cv2.Canny(enhanced, 35, 110)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=line_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )

    if lines is None:
        logger.debug("Space detector: no Hough lines found — returning fallback grid")
        return _fallback_grid(w, h)

    h_lines: list = []  # horizontal: (y_mid, x1, x2, length)
    v_lines: list = []  # vertical:   (x_mid, y1, y2, length)

    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        length = float(np.hypot(x2 - x1, y2 - y1))

        if angle <= 20 or angle >= 160:
            y_mid = (y1 + y2) / 2.0
            h_lines.append((y_mid, min(x1, x2), max(x1, x2), length))
        elif 70 <= angle <= 110:
            x_mid = (x1 + x2) / 2.0
            v_lines.append((x_mid, min(y1, y2), max(y1, y2), length))

    h_clusters = _cluster_1d(h_lines, pos_idx=0, gap=cluster_gap)
    v_clusters = _cluster_1d(v_lines, pos_idx=0, gap=cluster_gap)

    if len(h_clusters) < 2 or len(v_clusters) < 2:
        logger.debug(
            "Space detector: too few clusters (h=%d, v=%d) — fallback grid",
            len(h_clusters), len(v_clusters),
        )
        return _fallback_grid(w, h)

    h_ys = sorted(c[0] for c in h_clusters)
    v_xs = sorted(c[0] for c in v_clusters)

    polygons: list[list[list[int]]] = []
    for i in range(len(h_ys) - 1):
        for j in range(len(v_xs) - 1):
            y1 = int(h_ys[i])
            y2 = int(h_ys[i + 1])
            x1 = int(v_xs[j])
            x2 = int(v_xs[j + 1])

            bw, bh = x2 - x1, y2 - y1
            area = bw * bh
            if area < min_area or area > max_area:
                continue
            if bw < 12 or bh < 12:
                continue
            ratio = max(bw, bh) / max(min(bw, bh), 1)
            if ratio > 7:
                continue

            polygons.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])

    if not polygons:
        return _fallback_grid(w, h)

    logger.info("Space detector: found %d candidate spaces", len(polygons))
    return polygons


def _cluster_1d(
    lines: list,
    pos_idx: int,
    gap: float,
) -> list[tuple]:
    """Merge lines within `gap` pixels on the `pos_idx` axis, weighted by length."""
    if not lines:
        return []
    sorted_lines = sorted(lines, key=lambda l: l[pos_idx])
    clusters: list[list] = [list(sorted_lines[0])]

    for line in sorted_lines[1:]:
        cur = clusters[-1]
        if abs(line[pos_idx] - cur[pos_idx]) <= gap:
            w1, w2 = cur[3], line[3]
            cur[pos_idx] = (cur[pos_idx] * w1 + line[pos_idx] * w2) / (w1 + w2)
            cur[3] = max(cur[3], line[3])
        else:
            clusters.append(list(line))

    return [tuple(c) for c in clusters]


def _fallback_grid(
    w: int, h: int,
    cols: int = 3,
    rows: int = 5,
    margin: int = 6,
) -> list[list[list[int]]]:
    """Uniform grid of polygons as a last resort."""
    cw = w // cols
    ch = h // rows
    polys = []
    for r in range(rows):
        for c in range(cols):
            x1 = c * cw + margin
            y1 = r * ch + margin
            x2 = x1 + cw - margin * 2
            y2 = y1 + ch - margin * 2
            polys.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return polys


def draw_detections(
    frame: np.ndarray,
    polygons: list[list[list[int]]],
    color: tuple = (0, 255, 255),
) -> np.ndarray:
    """Draw detected space suggestions on a copy of frame."""
    out = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, poly in enumerate(polygons):
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(out, [pts], True, color, 2)
        cx = int(sum(p[0] for p in poly) / 4)
        cy = int(sum(p[1] for p in poly) / 4)
        cv2.putText(out, f"S{i + 1:02d}", (cx - 14, cy + 5), font, 0.45, color, 1, cv2.LINE_AA)
    return out
