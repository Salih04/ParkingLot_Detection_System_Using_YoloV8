from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import AsyncGenerator, Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    import uvicorn
    from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
    from fastapi.responses import (
        HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse,
    )
    _FASTAPI_AVAILABLE = True
except ImportError:
    _FASTAPI_AVAILABLE = False

# Re-export for backward compatibility (main.py does: from src.web_server import WebState)
from src.camera_hub import CameraHub, WebState  # noqa: F401

_TPL_DIR = Path(__file__).parent.parent / "templates"
_MAIN_TPL = _TPL_DIR / "index.html"
_ANALYTICS_TPL = _TPL_DIR / "analytics.html"
_EDITOR_TPL = _TPL_DIR / "editor.html"


def _ensure_hub(state_or_hub) -> CameraHub:
    """Accept WebState (legacy) or CameraHub; always return a CameraHub."""
    if isinstance(state_or_hub, CameraHub):
        return state_or_hub
    if isinstance(state_or_hub, WebState):
        hub = CameraHub()
        cam_id = getattr(state_or_hub, "cam_id", "default")
        cam_name = getattr(state_or_hub, "cam_name", cam_id)
        hub._cameras[cam_id] = {"state": state_or_hub, "name": cam_name}
        state_or_hub._hub = hub
        return hub
    raise TypeError(f"Expected WebState or CameraHub, got {type(state_or_hub)}")


def create_app(
    state_or_hub,
    db=None,
    spaces_path: str | Path = "config/parking_spaces.json",
) -> "FastAPI":
    """
    Create the FastAPI application.

    Args:
        state_or_hub: WebState (single-cam, legacy) or CameraHub (multi-cam)
        db: Optional ParkingDatabase for analytics / events
        spaces_path: Path to parking_spaces.json used by the browser editor
    """
    hub = _ensure_hub(state_or_hub)
    _sp_path = Path(spaces_path)
    app = FastAPI(title="Parking Monitor", docs_url=None, redoc_url=None)

    @app.on_event("startup")
    async def _on_start() -> None:
        loop = asyncio.get_running_loop()
        hub._loop = loop
        for state in hub.all_states():
            state._loop = loop
        logger.info(
            "Web server ready. Cameras: %s",
            [c["id"] for c in hub.camera_list()],
        )

    # ── Pages ─────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    async def dashboard():
        if _MAIN_TPL.exists():
            return HTMLResponse(_MAIN_TPL.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>templates/index.html not found</h1>")

    @app.get("/analytics", response_class=HTMLResponse)
    async def analytics_page():
        if _ANALYTICS_TPL.exists():
            return HTMLResponse(_ANALYTICS_TPL.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>templates/analytics.html not found</h1><p><a href='/'>← Back</a></p>")

    @app.get("/editor", response_class=HTMLResponse)
    async def editor_page():
        if _EDITOR_TPL.exists():
            return HTMLResponse(_EDITOR_TPL.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>templates/editor.html not found</h1><p><a href='/'>← Back</a></p>")

    # ── PWA manifest ──────────────────────────────────────────────────

    @app.get("/manifest.json")
    async def pwa_manifest():
        return JSONResponse({
            "name": "Parking Monitor",
            "short_name": "ParkMon",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0d1117",
            "theme_color": "#58a6ff",
            "icons": [
                {"src": "/static/icon-192.png", "sizes": "192x192", "type": "image/png"},
                {"src": "/static/icon-512.png", "sizes": "512x512", "type": "image/png"},
            ],
        })

    # ── MJPEG streams ─────────────────────────────────────────────────

    async def _gen_stream(state: WebState) -> AsyncGenerator[bytes, None]:
        while True:
            with state._lock:
                jpeg = state.latest_jpeg
            if jpeg:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            await asyncio.sleep(0.033)

    @app.get("/stream")
    async def mjpeg_default():
        cam_id = hub.first_cam_id()
        state = hub.get_state(cam_id) if cam_id else None
        if not state:
            return PlainTextResponse("No cameras available", status_code=503)
        return StreamingResponse(
            _gen_stream(state),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store"},
        )

    @app.get("/stream/{cam_id}")
    async def mjpeg_camera(cam_id: str):
        state = hub.get_state(cam_id)
        if not state:
            return PlainTextResponse(f"Camera '{cam_id}' not found", status_code=404)
        return StreamingResponse(
            _gen_stream(state),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store"},
        )

    # ── WebSocket ─────────────────────────────────────────────────────

    @app.websocket("/ws")
    async def ws_handler(ws: WebSocket):
        await ws.accept()
        q = hub.subscribe()
        try:
            # Send camera registry first
            await ws.send_text(json.dumps({"type": "cameras", "data": hub.camera_list()}))
            # Send current state for each camera
            for state in hub.all_states():
                with state._lock:
                    initial = json.dumps({
                        "type": "status",
                        "camera_id": state.cam_id,
                        "data": {
                            **state.stats,
                            "spaces": state.space_data,
                            "events": [],
                            "alerts": [],
                        },
                    })
                await ws.send_text(initial)
            # Message loop with heartbeat
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=10.0)
                    await ws.send_text(msg)
                except asyncio.TimeoutError:
                    await ws.send_text(json.dumps({"type": "ping", "ts": time.time()}))
        except (WebSocketDisconnect, Exception):
            pass
        finally:
            hub.unsubscribe(q)

    # ── REST API ──────────────────────────────────────────────────────

    @app.get("/api/cameras")
    async def api_cameras():
        return {"cameras": hub.camera_list()}

    @app.get("/api/status")
    async def api_status(cam: Optional[str] = None):
        if cam:
            state = hub.get_state(cam)
            if not state:
                return JSONResponse({"error": f"Camera '{cam}' not found"}, status_code=404)
            with state._lock:
                return {"camera_id": state.cam_id, **state.stats, "spaces": state.space_data}
        # Return all cameras
        result = []
        for state in hub.all_states():
            with state._lock:
                result.append({
                    "camera_id": state.cam_id,
                    "name": state.cam_name,
                    **state.stats,
                    "spaces": state.space_data,
                })
        return {"cameras": result}

    @app.get("/api/events")
    async def api_events(limit: int = 50, cam: Optional[str] = None):
        if db is not None:
            return {"events": db.recent_events(limit)}
        cam_id = cam or hub.first_cam_id()
        state = hub.get_state(cam_id) if cam_id else None
        if state:
            with state._lock:
                return {"events": state.pending_events}
        return {"events": []}

    @app.get("/api/analytics")
    async def api_analytics():
        if db is not None:
            return db.summary()
        return {"error": "Start with --db to enable analytics."}

    @app.get("/api/analytics/hourly")
    async def api_hourly(days: int = 7):
        if db is not None:
            return {"hourly": db.hourly_breakdown(days)}
        return {"hourly": [{"hour": h, "avg_occupied": 0} for h in range(24)]}

    @app.get("/api/predictions")
    async def api_predictions():
        if db is not None:
            return db.predict_next_hour()
        return {"error": "Start with --db to enable predictions."}

    # ── Space editor API ──────────────────────────────────────────────

    @app.get("/api/spaces")
    async def get_spaces():
        """Return current parking_spaces.json as JSON."""
        try:
            if _sp_path.exists():
                return JSONResponse(json.loads(_sp_path.read_text(encoding="utf-8")))
            return JSONResponse({"spaces": []})
        except Exception as e:
            logger.error("get_spaces error: %s", e)
            return JSONResponse({"error": str(e)}, status_code=500)

    @app.post("/api/spaces")
    async def save_spaces(request: Request):
        """Save parking spaces from the browser editor."""
        try:
            data = await request.json()
            spaces = data.get("spaces", [])
            # Basic validation
            for sp in spaces:
                if not sp.get("id"):
                    return JSONResponse({"error": "Space missing 'id'"}, status_code=400)
                if len(sp.get("polygon", [])) < 3:
                    return JSONResponse(
                        {"error": f"Space {sp['id']} needs ≥3 polygon points"},
                        status_code=400,
                    )
            _sp_path.parent.mkdir(parents=True, exist_ok=True)
            _sp_path.write_text(
                json.dumps({"spaces": spaces}, indent=2), encoding="utf-8"
            )
            logger.info("Saved %d spaces via browser editor → %s", len(spaces), _sp_path)
            return JSONResponse({"status": "saved", "count": len(spaces)})
        except Exception as e:
            logger.error("save_spaces error: %s", e)
            return JSONResponse({"error": str(e)}, status_code=500)

    # ── CV space detector ─────────────────────────────────────────────

    @app.get("/api/detect-spaces")
    async def api_detect_spaces(cam: Optional[str] = None):
        cam_id = cam or hub.first_cam_id()
        state = hub.get_state(cam_id) if cam_id else None
        if not state:
            return {"polygons": [], "error": "No camera available"}
        with state._lock:
            frame = state.latest_frame
        if frame is None:
            return {"polygons": [], "error": "No frame available yet"}
        try:
            from src.space_detector import detect_parking_spaces
            polygons = detect_parking_spaces(frame)
            return {"polygons": polygons, "count": len(polygons)}
        except Exception as e:
            logger.error("detect_spaces error: %s", e)
            return {"polygons": [], "error": str(e)}

    # ── Export ────────────────────────────────────────────────────────

    @app.get("/api/export/csv")
    async def export_csv(hours: float = 24.0):
        if db is None:
            return PlainTextResponse("Database not enabled. Start with --db.", status_code=503)
        return PlainTextResponse(
            db.export_events_csv(hours),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=parking_events.csv"},
        )

    @app.get("/api/export/json")
    async def export_json(hours: float = 24.0, limit: int = 1000):
        if db is None:
            return JSONResponse({"error": "Database not enabled."}, status_code=503)
        return JSONResponse(
            {"events": db.recent_events(limit), "exported_at": time.time()},
            headers={"Content-Disposition": "attachment; filename=parking_events.json"},
        )

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "ts": time.time(), "cameras": len(hub.camera_list())}

    return app


def start_web_server(
    state_or_hub,
    db=None,
    host: str = "0.0.0.0",
    port: int = 8080,
    spaces_path: str | Path = "config/parking_spaces.json",
) -> threading.Thread:
    if not _FASTAPI_AVAILABLE:
        raise RuntimeError(
            "fastapi and uvicorn required.\n"
            "Install: python -m pip install fastapi 'uvicorn[standard]'"
        )
    app = create_app(state_or_hub, db, spaces_path)

    def _run():
        uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)

    t = threading.Thread(target=_run, daemon=True, name="WebServer")
    t.start()
    _h = "localhost" if host == "0.0.0.0" else host
    logger.info("Dashboard:    http://%s:%d", _h, port)
    logger.info("Analytics:    http://%s:%d/analytics", _h, port)
    logger.info("Space editor: http://%s:%d/editor", _h, port)
    return t
