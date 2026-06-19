"""
Batch automatic parking-space polygon detection for multiple videos.

Reuses src/space_detector.py (Hough-line + cluster pipeline) with a
multi-frame consensus layer on top. Does NOT use the YOLOv8 classifier.

Usage:
    python detect_all_spaces.py --videos-dir car-parking-detection
    python detect_all_spaces.py \\
        --videos car-parking-detection/park1.mp4 car-parking-detection/park2.mp4 \\
        --output-dir config/auto_spaces --sample-count 12 --debug

Manual correction after detection:
    python main.py --source car-parking-detection/park1.mp4 \\
                   --spaces config/auto_spaces/park1_spaces.json --edit-spaces

Do NOT overwrite an existing JSON unless --overwrite is passed.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

# Add script dir and CWD so `src/` resolves whether run from project root
# or via full path from another directory.
for _p in (Path(__file__).parent, Path.cwd()):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

from src.space_detector import detect_parking_spaces

logger = logging.getLogger(__name__)


# ── ID / geometry helpers ─────────────────────────────────────────────────────

def _auto_id(index: int) -> str:
    letter = chr(ord("A") + index // 99)
    num = (index % 99) + 1
    return f"{letter}{num:02d}"


def _poly_bbox(poly: list[list[int]]) -> tuple[int, int, int, int]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _poly_centroid(poly: list[list[int]]) -> tuple[float, float]:
    return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)


def _poly_area(poly: list[list[int]]) -> float:
    x1, y1, x2, y2 = _poly_bbox(poly)
    return float((x2 - x1) * (y2 - y1))


def _rect_iou(a: list[list[int]], b: list[list[int]]) -> float:
    ax1, ay1, ax2, ay2 = _poly_bbox(a)
    bx1, by1, bx2, by2 = _poly_bbox(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1.0)


# ── Frame sampling ────────────────────────────────────────────────────────────

def _sample_frames(video_path: str, sample_count: int, debug: bool = False) -> list[np.ndarray]:
    """
    Sample up to sample_count frames spread evenly across the video.
    Skips first/last 5% (often intro/outro black frames).
    Returns frames sorted by edge density descending so the clearest
    frames are processed first by the caller.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(fps * 60)  # assume 60 s

    margin = max(1, int(total * 0.05))
    step = max(1, (total - 2 * margin) // max(sample_count, 1))
    indices = list(range(margin, total - margin, step))[:sample_count]

    scored: list[tuple[float, np.ndarray]] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        score = float(np.count_nonzero(edges)) / max(gray.size, 1)
        scored.append((score, frame))

    cap.release()

    if debug and scored:
        scores = [s for s, _ in scored]
        logger.debug("Edge scores: min=%.4f max=%.4f mean=%.4f",
                     min(scores), max(scores), sum(scores) / len(scores))

    # Best frames first — detector has better results on high-contrast frames
    scored.sort(key=lambda x: -x[0])
    return [f for _, f in scored]


# ── Multi-frame consensus ─────────────────────────────────────────────────────

def _cluster_polygons(
    all_polys: list[list[list[int]]],
    cluster_dist: float,
    min_votes: int,
) -> list[list[list[int]]]:
    """
    Greedy centroid clustering: polygons within cluster_dist pixels get merged.
    Only clusters with >= min_votes members are kept.
    Returns the median-closest polygon per surviving cluster.
    """
    if not all_polys:
        return []

    # Sort by y then x for deterministic order
    items = sorted(all_polys, key=lambda p: (_poly_centroid(p)[1], _poly_centroid(p)[0]))

    cluster_members: list[list[list[list[int]]]] = []
    cluster_cx: list[float] = []
    cluster_cy: list[float] = []

    for poly in items:
        cx, cy = _poly_centroid(poly)
        best_i, best_d = -1, cluster_dist + 1.0
        for i, (ccx, ccy) in enumerate(zip(cluster_cx, cluster_cy)):
            d = ((cx - ccx) ** 2 + (cy - ccy) ** 2) ** 0.5
            if d < best_d:
                best_d, best_i = d, i

        if best_i >= 0 and best_d <= cluster_dist:
            cluster_members[best_i].append(poly)
            n = len(cluster_members[best_i])
            cluster_cx[best_i] = (cluster_cx[best_i] * (n - 1) + cx) / n
            cluster_cy[best_i] = (cluster_cy[best_i] * (n - 1) + cy) / n
        else:
            cluster_members.append([poly])
            cluster_cx.append(cx)
            cluster_cy.append(cy)

    result: list[list[list[int]]] = []
    for members, mcx, mcy in zip(cluster_members, cluster_cx, cluster_cy):
        if len(members) < min_votes:
            continue
        representative = min(
            members,
            key=lambda p: (_poly_centroid(p)[0] - mcx) ** 2 + (_poly_centroid(p)[1] - mcy) ** 2,
        )
        result.append(representative)

    return result


def _nms(
    polys: list[list[list[int]]],
    iou_thresh: float,
) -> list[list[list[int]]]:
    """Greedy NMS: keep larger polygon when two overlap above iou_thresh."""
    by_area = sorted(polys, key=_poly_area, reverse=True)
    kept: list[list[list[int]]] = []
    for poly in by_area:
        if all(_rect_iou(poly, k) <= iou_thresh for k in kept):
            kept.append(poly)
    return kept


def _sort_spaces(polys: list[list[list[int]]]) -> list[list[list[int]]]:
    """
    Sort polygons into visual rows (top-to-bottom) then columns (left-to-right).
    Row membership: centroids within half a median-height of each other.
    """
    if not polys:
        return []

    heights = [_poly_bbox(p)[3] - _poly_bbox(p)[1] for p in polys]
    tol = sorted(heights)[len(heights) // 2] * 0.55

    by_y = sorted(polys, key=lambda p: _poly_centroid(p)[1])
    rows: list[list[list[list[int]]]] = []
    row_y = _poly_centroid(by_y[0])[1]
    current: list[list[list[int]]] = []

    for poly in by_y:
        cy = _poly_centroid(poly)[1]
        if abs(cy - row_y) <= tol:
            current.append(poly)
        else:
            rows.append(sorted(current, key=lambda p: _poly_centroid(p)[0]))
            current = [poly]
            row_y = cy
    if current:
        rows.append(sorted(current, key=lambda p: _poly_centroid(p)[0]))

    return [p for row in rows for p in row]


# ── Per-video pipeline ────────────────────────────────────────────────────────

def detect_spaces_for_video(
    video_path: str,
    sample_count: int = 10,
    min_area: int = 1200,
    max_area: int = 120_000,
    overlap_threshold: float = 0.3,
    debug: bool = False,
) -> list[list[list[int]]]:
    """
    Detect parking-space polygons from a video using multi-frame consensus.

    Steps:
    1. Sample sample_count frames spread evenly across the video.
    2. Run detect_parking_spaces() on each frame.
    3. Cluster detections across frames (consensus).
    4. Filter by area and video bounds.
    5. Remove overlapping duplicates (NMS).
    6. Sort left→right, top→bottom.

    Returns list of 4-point polygons [[x,y], ...].
    """
    # Get video dimensions
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    # Sample frames
    frames = _sample_frames(video_path, sample_count, debug=debug)
    if not frames:
        raise RuntimeError(f"No frames sampled from {video_path}")

    logger.info("Sampled %d frames from %s (%dx%d)", len(frames), Path(video_path).name, vid_w, vid_h)

    # Detect on each frame
    all_candidates: list[list[list[int]]] = []
    frame_counts: list[int] = []
    for i, frame in enumerate(frames):
        polys = detect_parking_spaces(frame, min_area=min_area, max_area=max_area)
        frame_counts.append(len(polys))
        all_candidates.extend(polys)
        if debug:
            logger.debug("  frame %02d: %d candidates", i, len(polys))

    logger.info("Total candidates across all frames: %d (avg %.1f/frame)",
                len(all_candidates), sum(frame_counts) / max(len(frame_counts), 1))

    # Multi-frame consensus: require at least ceil(frames/4) votes, minimum 2
    min_votes = max(2, (len(frames) + 3) // 4)

    # Cluster distance: ~15% of shorter video dimension
    cluster_dist = min(vid_w, vid_h) * 0.08

    clustered = _cluster_polygons(all_candidates, cluster_dist=cluster_dist, min_votes=min_votes)
    logger.info("After clustering (min_votes=%d, dist=%.1f): %d polygons",
                min_votes, cluster_dist, len(clustered))

    # Filter: area bounds + must be inside frame
    valid = []
    for poly in clustered:
        area = _poly_area(poly)
        if area < min_area or area > max_area:
            if debug:
                logger.debug("  reject area=%.0f poly=%s", area, poly)
            continue
        x1, y1, x2, y2 = _poly_bbox(poly)
        if x1 < 0 or y1 < 0 or x2 > vid_w or y2 > vid_h:
            if debug:
                logger.debug("  reject out-of-frame bbox=(%d,%d,%d,%d)", x1, y1, x2, y2)
            continue
        valid.append(poly)
    logger.info("After area/bounds filter: %d polygons", len(valid))

    # NMS
    deduped = _nms(valid, iou_thresh=overlap_threshold)
    logger.info("After NMS (iou=%.2f): %d polygons", overlap_threshold, len(deduped))

    return _sort_spaces(deduped)


# ── Output ────────────────────────────────────────────────────────────────────

def _save_json(polys: list[list[list[int]]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "spaces": [
            {"id": _auto_id(i), "polygon": poly}
            for i, poly in enumerate(polys)
        ]
    }
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("JSON saved: %s", out_path)


def _validate_json(path: Path, vid_w: int, vid_h: int) -> list[str]:
    """Return list of validation error strings (empty = OK)."""
    errors: list[str] = []
    try:
        data = json.loads(path.read_text())
    except Exception as e:
        return [f"JSON parse error: {e}"]

    spaces = data.get("spaces", [])
    if not spaces:
        return ["No spaces in JSON"]

    seen_ids: set[str] = set()
    for s in spaces:
        sid = s.get("id", "")
        if sid in seen_ids:
            errors.append(f"Duplicate id: {sid}")
        seen_ids.add(sid)
        poly = s.get("polygon", [])
        if len(poly) < 3:
            errors.append(f"{sid}: polygon has <3 points")
        for pt in poly:
            if len(pt) != 2:
                errors.append(f"{sid}: bad point {pt}")
                continue
            x, y = pt
            if not (0 <= x <= vid_w and 0 <= y <= vid_h):
                errors.append(f"{sid}: point {pt} outside frame {vid_w}x{vid_h}")
    return errors


def _save_preview(video_path: str, polys: list[list[list[int]]], out_path: Path) -> None:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(max(total // 2, 0)))
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        logger.warning("Cannot read mid-frame for preview: %s", video_path)
        return

    preview = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, poly in enumerate(polys):
        pts = np.array(poly, dtype=np.int32)
        cv2.polylines(preview, [pts], True, (0, 255, 0), 2)
        cx = int(sum(p[0] for p in poly) / len(poly))
        cy = int(sum(p[1] for p in poly) / len(poly))
        cv2.putText(preview, _auto_id(i), (cx - 14, cy + 5),
                    font, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), preview)
    logger.info("Preview saved: %s", out_path)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Auto-detect parking-space polygons from videos (multi-frame consensus)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--videos", nargs="+", metavar="VIDEO",
                     help="One or more video paths")
    src.add_argument("--videos-dir", metavar="DIR",
                     help="Directory containing park*.mp4 files")
    p.add_argument("--output-dir", default="config/auto_spaces",
                   help="Directory for output JSON files")
    p.add_argument("--preview-dir", default="runs/space_detection",
                   help="Directory for preview JPEG images")
    p.add_argument("--sample-count", type=int, default=10,
                   help="Frames to sample per video")
    p.add_argument("--min-area", type=int, default=1200,
                   help="Minimum space area in pixels²")
    p.add_argument("--max-area", type=int, default=120_000,
                   help="Maximum space area in pixels²")
    p.add_argument("--overlap-threshold", type=float, default=0.3,
                   help="IoU threshold for duplicate removal (0–1)")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing JSON files (without this, existing files are skipped)")
    p.add_argument("--debug", action="store_true",
                   help="Verbose debug logging")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    # Resolve video list
    videos: list[Path] = []
    if args.videos:
        videos = [Path(v) for v in args.videos]
    elif args.videos_dir:
        videos = sorted(Path(args.videos_dir).glob("park*.mp4"))
    else:
        default = Path("car-parking-detection")
        videos = sorted(default.glob("park*.mp4"))

    if not videos:
        logger.error("No videos found. Use --videos or --videos-dir.")
        sys.exit(1)

    missing = [v for v in videos if not v.exists()]
    if missing:
        logger.error("Videos not found: %s", [str(v) for v in missing])
        sys.exit(1)

    out_dir = Path(args.output_dir)
    preview_dir = Path(args.preview_dir)
    summary_lines: list[str] = []

    for video_path in videos:
        stem = video_path.stem
        json_out = out_dir / f"{stem}_spaces.json"
        preview_out = preview_dir / f"{stem}_preview.jpg"

        if json_out.exists() and not args.overwrite:
            print(f"{video_path.name}: SKIPPED — {json_out} exists (use --overwrite to replace)")
            summary_lines.append(f"{video_path.name}: skipped")
            continue

        print(f"\n=== {video_path.name} ===")
        try:
            polys = detect_spaces_for_video(
                str(video_path),
                sample_count=args.sample_count,
                min_area=args.min_area,
                max_area=args.max_area,
                overlap_threshold=args.overlap_threshold,
                debug=args.debug,
            )
        except Exception as e:
            logger.error("Failed: %s — %s", video_path.name, e, exc_info=args.debug)
            summary_lines.append(f"{video_path.name}: ERROR — {e}")
            continue

        _save_json(polys, json_out)
        _save_preview(str(video_path), polys, preview_out)

        # Validate
        cap = cv2.VideoCapture(str(video_path))
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        errors = _validate_json(json_out, vid_w, vid_h)
        if errors:
            for err in errors:
                logger.warning("  Validation: %s", err)

        n = len(polys)
        warn = " ⚠ manual correction recommended" if n < 5 else ""
        summary_lines.append(f"{video_path.name}: {n} spaces detected{warn}")

    print("\n--- Detection Summary ---")
    for line in summary_lines:
        print(line)
    print()
    print("Manual correction:")
    for video_path in videos:
        stem = video_path.stem
        json_out = out_dir / f"{stem}_spaces.json"
        print(f"  python main.py --source {video_path} --spaces {json_out} --edit-spaces")


if __name__ == "__main__":
    main()
