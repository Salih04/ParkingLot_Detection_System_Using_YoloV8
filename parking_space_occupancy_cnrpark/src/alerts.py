from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.parking_space import ParkingSpace, ParkingStatus

logger = logging.getLogger(__name__)

_DEFAULTS: dict = {
    "enabled": True,
    "lot_full_pct": 90.0,
    "overstay_hours": 2.0,
    "cooldown_seconds": 300,
    "webhooks": {
        "lot_full": "",
        "lot_empty": "",
        "overstay": "",
        "any_alert": "",
    },
}


@dataclass
class Alert:
    type: str  # "lot_full" | "lot_empty" | "overstay"
    message: str
    space_id: Optional[str] = None
    pct: float = 0.0
    timestamp: float = field(default_factory=time.time)


class AlertEngine:
    def __init__(self, config_path: Path | str = "config/alerts.json") -> None:
        self._cfg = dict(_DEFAULTS)
        self._cfg["webhooks"] = dict(_DEFAULTS["webhooks"])
        self._load(Path(config_path))
        self._last_fired: dict[str, float] = {}
        self._overstay_alerted: set[str] = set()  # space IDs already alerted this session

    def _load(self, path: Path) -> None:
        if not path.exists():
            logger.info("No alerts config at %s — using defaults (alerts disabled)", path)
            self._cfg["enabled"] = False
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self._cfg.update({k: v for k, v in data.items() if k != "webhooks"})
            if "webhooks" in data:
                self._cfg["webhooks"].update(data["webhooks"])
            logger.info("Alerts config loaded: %s", path)
        except Exception as e:
            logger.warning("Alerts config load error: %s", e)

    def check(
        self,
        spaces: list[ParkingSpace],
        occupied: int,
        total: int,
    ) -> list[Alert]:
        if not self._cfg.get("enabled", False):
            return []

        alerts: list[Alert] = []
        now = time.time()
        pct = (occupied / total * 100) if total > 0 else 0.0

        # ── Lot full ──────────────────────────────────────────────────
        threshold = float(self._cfg.get("lot_full_pct", 90))
        if pct >= threshold and self._cooldown_ok("lot_full", now):
            a = Alert(
                type="lot_full",
                message=f"Parking lot {pct:.0f}% full ({occupied}/{total} spaces occupied)",
                pct=pct,
            )
            alerts.append(a)
            self._record("lot_full", now)
            logger.warning("ALERT [lot_full] %s", a.message)

        # ── Lot empty ─────────────────────────────────────────────────
        if occupied == 0 and total > 0 and self._cooldown_ok("lot_empty", now):
            a = Alert(type="lot_empty", message="Parking lot is completely empty", pct=0.0)
            alerts.append(a)
            self._record("lot_empty", now)

        # ── Overstay ──────────────────────────────────────────────────
        limit_s = float(self._cfg.get("overstay_hours", 2.0)) * 3600
        for space in spaces:
            if space.current_status != ParkingStatus.OCCUPIED:
                self._overstay_alerted.discard(space.id)
                continue
            duration = now - space.current_status_started_at
            if duration >= limit_s and space.id not in self._overstay_alerted:
                h = duration / 3600
                a = Alert(
                    type="overstay",
                    message=(
                        f"Space {space.id} has been occupied for {h:.1f}h "
                        f"(limit: {self._cfg['overstay_hours']}h)"
                    ),
                    space_id=space.id,
                )
                alerts.append(a)
                self._overstay_alerted.add(space.id)
                logger.warning("ALERT [overstay] %s", a.message)

        for alert in alerts:
            threading.Thread(
                target=self._dispatch_webhooks,
                args=(alert,),
                daemon=True,
            ).start()

        return alerts

    # ------------------------------------------------------------------

    def _cooldown_ok(self, alert_type: str, now: float) -> bool:
        cooldown = float(self._cfg.get("cooldown_seconds", 300))
        return (now - self._last_fired.get(alert_type, 0)) >= cooldown

    def _record(self, alert_type: str, now: float) -> None:
        self._last_fired[alert_type] = now

    def _dispatch_webhooks(self, alert: Alert) -> None:
        hooks: dict = self._cfg.get("webhooks", {})
        urls = set()
        if hooks.get(alert.type):
            urls.add(hooks[alert.type])
        if hooks.get("any_alert"):
            urls.add(hooks["any_alert"])
        for url in urls:
            self._post(url, alert)

    @staticmethod
    def _post(url: str, alert: Alert) -> None:
        payload = json.dumps({
            "type": alert.type,
            "message": alert.message,
            "space_id": alert.space_id,
            "pct": alert.pct,
            "timestamp": alert.timestamp,
        }).encode()
        try:
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                logger.info("Webhook OK [%s] → HTTP %d", alert.type, r.status)
        except Exception as e:
            logger.warning("Webhook failed [%s] %s: %s", alert.type, url, e)
