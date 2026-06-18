"""
Parking Space Occupancy Detection System — Main Pipeline.

Usage:
    python main.py --source <image|video|webcam_index|rtsp://...> [options]
    python main.py --source parking.jpg --edit-spaces
    python main.py --source parking.mp4 --show --web
    python main.py --source 0 --web --web-port 8080 --no-show
"""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
import time
from pathlib import Path

import cv2

from src.classifier import YOLOParkingClassifier
from src.logger_manager import ParkingEventLogger
from src.occupancy_manager import OccupancyManager
from src.parking_space import ParkingSpace, ParkingStatus, load_parking_spaces, save_parking_spaces
from src.pipeline import InferencePipeline
from src.timer_manager import get_current_duration
from src.utils import build_output_path, configure_logging
from src.video_source import VideoSource
from src.visualizer import draw_hud, draw_spaces


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Parking Space Occupancy Detection System")
    # Source — mutually exclusive with --cameras
    src_group = p.add_mutually_exclusive_group()
    src_group.add_argument("--source",
                   help="Image path, video path, webcam index, or rtsp:// URL")
    src_group.add_argument("--cameras", default=None,
                   help="Path to cameras.json for multi-camera mode (e.g. config/cameras.json)")
    p.add_argument("--model", default="models/best.pt",
                   help="Path to trained YOLOv8 classification model")
    p.add_argument("--spaces", default="config/parking_spaces.json",
                   help="Path to parking spaces JSON config")
    p.add_argument("--cls-conf", type=float, default=0.50,
                   help="Minimum classifier confidence (default: 0.50)")
    p.add_argument("--stable-frames", type=int, default=5,
                   help="Frames needed to confirm status change (default: 5)")
    p.add_argument("--crop-mode", choices=["bbox", "warp"], default="bbox",
                   help="Polygon crop method (default: bbox)")
    p.add_argument("--unknown-policy",
                   choices=["keep_previous", "treat_empty", "treat_unknown"],
                   default="keep_previous",
                   help="How to handle UNKNOWN classifier results")
    p.add_argument("--show", action="store_true",
                   help="Display OpenCV window")
    p.add_argument("--no-show", action="store_true",
                   help="Force headless mode even if --show is set")
    p.add_argument("--save-output", action="store_true",
                   help="Save annotated output to runs/")
    p.add_argument("--edit-spaces", action="store_true",
                   help="Open interactive polygon editor, then exit")
    p.add_argument("--log-file", default="logs/parking_events.csv",
                   help="CSV log file path")
    p.add_argument("--db", action="store_true",
                   help="Enable SQLite event database (logs/parking.db)")
    p.add_argument("--web", action="store_true",
                   help="Start web dashboard server")
    p.add_argument("--web-port", type=int, default=8080,
                   help="Web dashboard port (default: 8080)")
    p.add_argument("--web-host", default="0.0.0.0",
                   help="Web dashboard bind address (default: 0.0.0.0)")
    p.add_argument("--snapshot-interval", type=float, default=5.0,
                   help="Seconds between DB occupancy snapshots (default: 5)")
    p.add_argument("--loop", action="store_true",
                   help="Loop video file indefinitely (useful for web mode with short clips)")
    p.add_argument("--window-name", default="Parking Space Occupancy System")
    p.add_argument("--device", default=None,
                   help="Compute device: mps, cpu, 0 (CUDA). Default: auto-detect")
    p.add_argument("--debug", action="store_true")
    return p.parse_args()


def run_editor(args: argparse.Namespace) -> None:
    """Open polygon editor and save spaces, then exit."""
    from src.polygon_editor import run_polygon_editor

    spaces_path = Path(args.spaces)
    existing = None
    if spaces_path.exists():
        try:
            existing = load_parking_spaces(spaces_path)
            logging.info("Loaded %d existing spaces from %s", len(existing), spaces_path)
        except Exception as e:
            logging.warning("Could not load existing spaces: %s", e)

    try:
        with VideoSource(args.source) as src:
            frame = src.read_first_frame()
    except Exception as e:
        logging.error("Cannot open source for editor: %s", e)
        sys.exit(1)

    if frame is None:
        logging.error("Could not read first frame from source: %s", args.source)
        sys.exit(1)

    spaces = run_polygon_editor(frame, spaces_path, existing, window_name=args.window_name)
    if spaces:
        save_parking_spaces(spaces, spaces_path)
        print(f"Saved {len(spaces)} parking spaces to {spaces_path}")
    else:
        print("No spaces defined.")


def _space_to_dict(space: ParkingSpace, results: dict, now: float) -> dict:
    """Serialize one ParkingSpace to a dict for web/API."""
    from src.timer_manager import get_current_duration_str
    result = results.get(space.id)
    conf = round(result.confidence * 100) if result and result.confidence > 0 else None
    return {
        "id": space.id,
        "status": space.current_status.value,
        "duration": get_current_duration_str(space, now),
        "confidence": conf,
    }


def run_inference(args: argparse.Namespace) -> None:
    """Main inference pipeline — threaded for video/webcam, sync for images."""

    # ── Load config ────────────────────────────────────────────────────
    spaces_path = Path(args.spaces)
    try:
        spaces = load_parking_spaces(spaces_path)
    except FileNotFoundError:
        logging.error("Parking spaces config not found: %s", spaces_path)
        logging.error("Create with: python main.py --source <...> --edit-spaces")
        sys.exit(1)
    except ValueError as e:
        logging.error("Invalid parking spaces config: %s", e)
        sys.exit(1)

    # ── Load model ─────────────────────────────────────────────────────
    model_path = Path(args.model)
    try:
        classifier = YOLOParkingClassifier(
            model_path,
            conf_threshold=args.cls_conf,
            device=args.device,
        )
    except FileNotFoundError:
        logging.error("Model not found: %s", model_path)
        logging.error("Train with: python train.py --data data/processed/cnrpark_yolo_cls")
        sys.exit(1)
    except RuntimeError as e:
        logging.error("Model load error: %s", e)
        sys.exit(1)

    manager = OccupancyManager(
        stable_frames=args.stable_frames,
        unknown_policy=args.unknown_policy,
    )
    event_logger = ParkingEventLogger(Path(args.log_file))

    # ── Optional alerts ────────────────────────────────────────────────
    alert_engine = None
    try:
        from src.alerts import AlertEngine
        alert_engine = AlertEngine("config/alerts.json")
    except Exception as e:
        logging.warning("Alert engine init failed: %s", e)

    # ── Keyframe output dir ────────────────────────────────────────────
    keyframe_dir = Path("runs/events")
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    # ── Optional DB ────────────────────────────────────────────────────
    db = None
    if args.db:
        try:
            from src.database import ParkingDatabase
            db = ParkingDatabase("logs/parking.db")
        except Exception as e:
            logging.warning("Database init failed: %s. Continuing without DB.", e)

    # ── Optional web server ────────────────────────────────────────────
    web_state = None
    if args.web:
        try:
            from src.web_server import WebState, start_web_server
            web_state = WebState()
            start_web_server(web_state, db=db, host=args.web_host, port=args.web_port)
            time.sleep(0.3)  # give uvicorn a moment to bind
        except Exception as e:
            logging.error("Web server failed to start: %s", e)
            web_state = None

    show = args.show and not args.no_show

    # ── Source ─────────────────────────────────────────────────────────
    try:
        src = VideoSource(args.source)
        src.open()
    except Exception as e:
        logging.error("Cannot open source: %s", e)
        sys.exit(1)

    source_type = src.source_type
    is_image = source_type == "image"

    # ── Output writer ──────────────────────────────────────────────────
    writer = None
    output_path = None
    if args.save_output and not is_image:
        from src.utils import ensure_dir
        ext = ".mp4"
        output_path = build_output_path(Path("runs"), "output", ext)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_path), fourcc, src.fps, src.frame_size,
        )
        logging.info("Saving output to: %s", output_path)

    last_snapshot = time.time()

    # ──────────────────────────────────────────────────────────────────
    # IMAGE path — single inference, then display loop
    # ──────────────────────────────────────────────────────────────────
    if is_image:
        _run_image(
            src, spaces, classifier, manager, event_logger, db, web_state,
            args, show, output_path,
        )
        src.release()
        if show:
            cv2.destroyAllWindows()
        return

    # ──────────────────────────────────────────────────────────────────
    # VIDEO / WEBCAM path — threaded pipeline
    # ──────────────────────────────────────────────────────────────────
    # For video files: throttle to source FPS so playback is real-time.
    # For webcam: source drives its own pace (no throttle needed).
    throttle_fps = src.fps if source_type == "video" else 0.0

    pipeline = InferencePipeline(
        classifier=classifier,
        spaces=spaces,
        manager=manager,
        crop_mode=args.crop_mode,
        source_type=source_type,
        model_path=str(model_path),
        source_fps=throttle_fps,
    )

    pipeline.start(src.frames(loop=args.loop))

    if show:
        cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            try:
                result = pipeline.result_queue.get(timeout=0.5)
            except queue.Empty:
                if not pipeline.is_running():
                    break
                # Still poll window events
                if show:
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        logging.info("User quit.")
                        break
                    try:
                        if cv2.getWindowProperty(args.window_name, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                continue

            if result is None:
                break  # pipeline finished

            now = result.timestamp

            # ── Log confirmed changes + save keyframes ─────────────
            for change in result.changes:
                dur = result.durations_before.get(change.space_id, 0.0)
                event_logger.log_change(change, dur)
                if db is not None:
                    db.record_event(change, dur)
                # Save annotated keyframe for this event
                from datetime import datetime
                ts_str = datetime.fromtimestamp(now).strftime("%Y%m%d_%H%M%S")
                kf_path = keyframe_dir / f"{ts_str}_{change.space_id}_{change.new_status.value}.jpg"
                try:
                    cv2.imwrite(str(kf_path), result.annotated)
                except Exception:
                    pass

            # ── DB snapshot ────────────────────────────────────────
            if db is not None and (now - last_snapshot) >= args.snapshot_interval:
                db.record_snapshot(result.occupied, result.empty, result.unknown, result.total)
                last_snapshot = now

            # ── Alert check (every 5 s to avoid spam) ─────────────
            new_alerts: list[dict] = []
            if alert_engine is not None and (now - last_snapshot) >= args.snapshot_interval:
                fired = alert_engine.check(spaces, result.occupied, result.total)
                new_alerts = [
                    {"type": a.type, "message": a.message, "space_id": a.space_id}
                    for a in fired
                ]
                if web_state is not None:
                    for ad in new_alerts:
                        web_state.push_alert(ad)

            # ── Web state ──────────────────────────────────────────
            if web_state is not None:
                space_data = [_space_to_dict(s, result.results, now) for s in spaces]
                stats = {
                    "occupied": result.occupied,
                    "empty": result.empty,
                    "unknown": result.unknown,
                    "total": result.total,
                    "fps": result.fps,
                    "source_type": source_type,
                }
                new_events = []
                if result.changes:
                    new_events = db.recent_events(len(result.changes)) if db else []
                web_state.update(result.annotated, space_data, stats, new_events, new_alerts)

            # ── OpenCV display ─────────────────────────────────────
            if show:
                cv2.imshow(args.window_name, result.annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    logging.info("User quit.")
                    break
                try:
                    if cv2.getWindowProperty(args.window_name, cv2.WND_PROP_VISIBLE) < 1:
                        logging.info("Window closed.")
                        break
                except cv2.error:
                    break

            # ── Video writer ───────────────────────────────────────
            if writer is not None:
                writer.write(result.annotated)

    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
    except Exception as e:
        logging.error("Unexpected error: %s", e, exc_info=True)
    finally:
        pipeline.stop()
        pipeline.join()
        src.release()
        if writer is not None:
            writer.release()
            logging.info("Saved video output: %s", output_path)
        if show:
            cv2.destroyAllWindows()
        if web_state is not None and args.web:
            logging.info("Web dashboard still running at http://localhost:%d (Ctrl+C to stop)", args.web_port)
            # Keep process alive for headless web mode
            if not show:
                try:
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    pass


def _run_image(
    src, spaces, classifier, manager, event_logger, db, web_state,
    args, show, output_path,
) -> None:
    """Single-frame inference for image sources, then display loop."""
    frame = src.read_first_frame()
    if frame is None:
        logging.error("Cannot read image: %s", args.source)
        return

    now = time.time()

    # Crop + batch classify
    crops: list = []
    for space in spaces:
        try:
            from src.polygon_cropper import crop_parking_space
            crop = crop_parking_space(frame, space.polygon, mode=args.crop_mode)
            crops.append(crop if (crop is not None and crop.size > 0) else None)
        except Exception as e:
            logging.warning("Crop error space %s: %s", space.id, e)
            crops.append(None)

    batch = classifier.classify_batch(crops)

    results: dict = {}
    for space, result in zip(spaces, batch):
        results[space.id] = result
        dur = get_current_duration(space, now)
        change = manager.update(space, result)
        if change is not None:
            event_logger.log_change(change, dur)
            if db is not None:
                db.record_event(change, dur)

    occupied = sum(1 for s in spaces if s.current_status == ParkingStatus.OCCUPIED)
    empty = sum(1 for s in spaces if s.current_status == ParkingStatus.EMPTY)
    unknown = sum(1 for s in spaces if s.current_status == ParkingStatus.UNKNOWN)

    annotated = frame.copy()
    annotated = draw_spaces(annotated, spaces, results, manager, now)
    annotated = draw_hud(annotated, spaces, 0.0, "image", str(args.model)[:40])

    if args.save_output:
        out = build_output_path(Path("runs"), "output", ".jpg")
        cv2.imwrite(str(out), annotated)
        logging.info("Saved image output: %s", out)

    if web_state is not None:
        space_data = [_space_to_dict(s, results, now) for s in spaces]
        stats = {
            "occupied": occupied, "empty": empty,
            "unknown": unknown, "total": len(spaces),
            "fps": 0.0, "source_type": "image",
        }
        web_state.update(annotated, space_data, stats, [])

    if show:
        cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
        while True:
            cv2.imshow(args.window_name, annotated)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            try:
                if cv2.getWindowProperty(args.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
    elif web_state is not None:
        # Headless web mode for images — keep alive
        logging.info("Web dashboard: http://localhost:%d", args.web_port)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


def run_multi_camera(args: argparse.Namespace) -> None:
    """
    Multi-camera pipeline.

    Reads config/cameras.json (or --cameras path), starts one InferencePipeline
    per camera, shares a single YOLOv8 model, and serves all feeds through the
    web dashboard with camera-selector tabs.

    cameras.json format:
    {
      "cameras": [
        {"id": "cam1", "name": "North Lot",  "source": "videos/north.mp4",
         "spaces": "config/north_spaces.json", "loop": true},
        {"id": "cam2", "name": "South Lot",  "source": "rtsp://...",
         "spaces": "config/south_spaces.json", "loop": false}
      ]
    }
    """
    import json as _json
    from src.camera_hub import CameraHub

    cameras_path = Path(args.cameras)
    if not cameras_path.exists():
        logging.error("cameras.json not found: %s", cameras_path)
        logging.error("Create it with the format shown in the README.")
        sys.exit(1)

    try:
        cam_configs = _json.loads(cameras_path.read_text())["cameras"]
    except Exception as e:
        logging.error("Invalid cameras.json: %s", e)
        sys.exit(1)

    if not cam_configs:
        logging.error("cameras.json has no cameras defined.")
        sys.exit(1)

    # Load shared model once
    model_path = Path(args.model)
    try:
        classifier = YOLOParkingClassifier(
            model_path, conf_threshold=args.cls_conf, device=args.device,
        )
    except (FileNotFoundError, RuntimeError) as e:
        logging.error("Model load error: %s", e)
        sys.exit(1)

    db = None
    if args.db:
        try:
            from src.database import ParkingDatabase
            db = ParkingDatabase("logs/parking.db")
        except Exception as e:
            logging.warning("Database init failed: %s", e)

    hub = CameraHub()
    pipelines: list[tuple[InferencePipeline, list, str]] = []  # (pipeline, spaces, cam_id)

    for cfg in cam_configs:
        cam_id = cfg.get("id", f"cam{len(pipelines)+1}")
        cam_name = cfg.get("name", cam_id)
        source = cfg.get("source", "0")
        spaces_file = cfg.get("spaces", args.spaces)
        loop_video = cfg.get("loop", args.loop)

        # Load spaces
        try:
            spaces = load_parking_spaces(Path(spaces_file))
        except Exception as e:
            logging.error("[%s] Spaces load error: %s — skipping camera", cam_id, e)
            continue

        # Open source
        try:
            src = VideoSource(source)
            src.open()
        except Exception as e:
            logging.error("[%s] Source open error: %s — skipping camera", cam_id, e)
            continue

        manager = OccupancyManager(
            stable_frames=args.stable_frames, unknown_policy=args.unknown_policy,
        )
        throttle = src.fps if src.source_type == "video" else 0.0
        pipeline = InferencePipeline(
            classifier=classifier, spaces=spaces, manager=manager,
            crop_mode=args.crop_mode, source_type=src.source_type,
            model_path=str(model_path), source_fps=throttle,
        )
        pipeline.start(src.frames(loop=loop_video))

        state = hub.register(cam_id, cam_name)
        pipelines.append((pipeline, spaces, cam_id, src, manager, state))
        logging.info("[%s] Camera started: %s", cam_id, source)

    if not pipelines:
        logging.error("No cameras could be started. Exiting.")
        sys.exit(1)

    # Start web server with hub
    if args.web:
        try:
            from src.web_server import start_web_server
            start_web_server(hub, db=db, host=args.web_host, port=args.web_port)
            time.sleep(0.3)
        except Exception as e:
            logging.error("Web server failed: %s", e)

    event_logger = ParkingEventLogger(Path(args.log_file))
    keyframe_dir = Path("runs/events")
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    # One result-consumer thread per camera
    def _consume(pipeline, spaces, cam_id, src, manager, web_state):
        last_snap = time.time()
        alert_engine = None
        try:
            from src.alerts import AlertEngine
            alert_engine = AlertEngine("config/alerts.json")
        except Exception:
            pass

        while True:
            try:
                result = pipeline.result_queue.get(timeout=0.5)
            except queue.Empty:
                if not pipeline.is_running():
                    break
                continue

            if result is None:
                break

            now = result.timestamp

            for change in result.changes:
                dur = result.durations_before.get(change.space_id, 0.0)
                event_logger.log_change(change, dur)
                if db:
                    db.record_event(change, dur)

            if db and (now - last_snap) >= args.snapshot_interval:
                db.record_snapshot(result.occupied, result.empty, result.unknown, result.total)
                last_snap = now

            new_alerts: list[dict] = []
            if alert_engine and (now - last_snap) >= args.snapshot_interval:
                fired = alert_engine.check(spaces, result.occupied, result.total)
                new_alerts = [{"type": a.type, "message": a.message, "space_id": a.space_id} for a in fired]

            space_data = [_space_to_dict(s, result.results, now) for s in spaces]
            stats = {
                "occupied": result.occupied, "empty": result.empty,
                "unknown": result.unknown, "total": result.total,
                "fps": result.fps, "source_type": src.source_type,
            }
            events_for_ws = db.recent_events(len(result.changes)) if (db and result.changes) else []
            web_state.update(result.annotated, space_data, stats, events_for_ws, new_alerts)

        pipeline.stop()
        pipeline.join()
        src.release()
        logging.info("[%s] Camera pipeline stopped.", cam_id)

    threads = []
    for item in pipelines:
        t = threading.Thread(target=_consume, args=item, daemon=True, name=f"Consumer-{item[2]}")
        t.start()
        threads.append(t)

    logging.info("Multi-camera mode active (%d cameras). Press Ctrl+C to stop.", len(pipelines))
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("Shutting down multi-camera system...")
        for pipeline, *_ in pipelines:
            pipeline.stop()


def main() -> None:
    args = parse_args()
    level = logging.DEBUG if args.debug else logging.INFO
    configure_logging(level)

    if args.edit_spaces:
        if not args.source:
            logging.error("--edit-spaces requires --source")
            sys.exit(1)
        run_editor(args)
    elif args.cameras:
        run_multi_camera(args)
    else:
        if not args.source:
            logging.error("Either --source or --cameras is required")
            sys.exit(1)
        run_inference(args)


if __name__ == "__main__":
    main()
