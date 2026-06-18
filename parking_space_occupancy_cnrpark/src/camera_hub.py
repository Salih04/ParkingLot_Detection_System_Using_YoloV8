from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class WebState:
    """
    Thread-safe shared state for ONE camera: inference pipeline → web handlers.

    For single-camera setups, create directly.
    For multi-camera setups, obtain via CameraHub.register().
    """

    def __init__(
        self,
        cam_id: str = "default",
        cam_name: str = "",
        hub: "CameraHub | None" = None,
    ) -> None:
        self.cam_id = cam_id
        self.cam_name = cam_name or cam_id
        self.latest_jpeg: bytes = b""
        self.latest_frame: Optional[np.ndarray] = None
        self.space_data: list[dict] = []
        self.stats: dict = {
            "occupied": 0, "empty": 0, "unknown": 0,
            "total": 0, "fps": 0.0, "source_type": "",
        }
        self.pending_events: list[dict] = []
        self.pending_alerts: list[dict] = []

        self._lock = threading.Lock()
        self._hub: Optional[CameraHub] = hub

        # Legacy single-cam WS pool (used when hub is None)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_queues: list[asyncio.Queue] = []

    # Inference thread → WebState
    def update(
        self,
        annotated: np.ndarray,
        space_data: list[dict],
        stats: dict,
        new_events: list[dict],
        new_alerts: Optional[list[dict]] = None,
    ) -> None:
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpeg = buf.tobytes() if ok else b""

        with self._lock:
            self.latest_jpeg = jpeg
            self.latest_frame = annotated
            self.space_data = space_data
            self.stats = stats
            self.pending_events = new_events
            self.pending_alerts = new_alerts or []

        msg = json.dumps({
            "type": "status",
            "camera_id": self.cam_id,
            "data": {
                **stats,
                "spaces": space_data,
                "events": new_events,
                "alerts": new_alerts or [],
            },
        })
        self._broadcast(msg)

    def push_alert(self, alert_dict: dict) -> None:
        """Push an alert message to all connected WebSocket clients."""
        msg = json.dumps({"type": "alert", "camera_id": self.cam_id, "data": alert_dict})
        self._broadcast(msg)

    def _broadcast(self, msg: str) -> None:
        if self._hub is not None:
            self._hub.broadcast(msg)
        elif self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._broadcast_nowait_legacy, msg)

    # Legacy single-cam helpers (no hub)
    def _broadcast_nowait_legacy(self, msg: str) -> None:
        for q in list(self._ws_queues):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def subscribe(self) -> "asyncio.Queue[str]":
        if self._hub is not None:
            return self._hub.subscribe()
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=20)
        self._ws_queues.append(q)
        return q

    def unsubscribe(self, q: "asyncio.Queue[str]") -> None:
        if self._hub is not None:
            self._hub.unsubscribe(q)
        else:
            try:
                self._ws_queues.remove(q)
            except ValueError:
                pass


class CameraHub:
    """
    Manages multiple camera WebState objects.
    All cameras share one WebSocket pool — every message is tagged camera_id.
    """

    def __init__(self) -> None:
        self._cameras: dict[str, dict] = {}  # cam_id → {"state": WebState, "name": str}
        self._ws_queues: list[asyncio.Queue] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # ------------------------------------------------------------------
    # Camera management
    # ------------------------------------------------------------------

    def register(self, cam_id: str, name: str = "") -> WebState:
        """Create and register a WebState for a camera. Returns the state."""
        state = WebState(cam_id=cam_id, cam_name=name or cam_id, hub=self)
        self._cameras[cam_id] = {"state": state, "name": name or cam_id}
        logger.info("Camera registered: %s (%s)", cam_id, name or cam_id)
        return state

    def get_state(self, cam_id: str) -> Optional[WebState]:
        cam = self._cameras.get(cam_id)
        return cam["state"] if cam else None

    def camera_list(self) -> list[dict]:
        return [{"id": k, "name": v["name"]} for k, v in self._cameras.items()]

    def first_cam_id(self) -> Optional[str]:
        return next(iter(self._cameras), None)

    def all_states(self) -> list[WebState]:
        return [v["state"] for v in self._cameras.values()]

    # ------------------------------------------------------------------
    # Shared WebSocket pool
    # ------------------------------------------------------------------

    def broadcast(self, msg: str) -> None:
        if self._loop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._broadcast_nowait, msg)

    def _broadcast_nowait(self, msg: str) -> None:
        for q in list(self._ws_queues):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    def subscribe(self) -> "asyncio.Queue[str]":
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=20)
        self._ws_queues.append(q)
        return q

    def unsubscribe(self, q: "asyncio.Queue[str]") -> None:
        try:
            self._ws_queues.remove(q)
        except ValueError:
            pass
