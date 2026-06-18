from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.parking_space import ParkingStatus
from src.utils import get_best_device

logger = logging.getLogger(__name__)

_EMPTY_LABELS = {"empty", "vacant", "free", "negative", "0"}
_OCCUPIED_LABELS = {"occupied", "busy", "full", "positive", "1"}


def _normalize_label(raw: str) -> Optional[ParkingStatus]:
    lower = raw.lower().strip()
    if lower in _EMPTY_LABELS:
        return ParkingStatus.EMPTY
    if lower in _OCCUPIED_LABELS:
        return ParkingStatus.OCCUPIED
    return None


@dataclass
class ClassificationResult:
    status: ParkingStatus
    confidence: float
    raw_class_name: str
    probabilities: dict[str, float] = field(default_factory=dict)


_UNKNOWN_RESULT = ClassificationResult(ParkingStatus.UNKNOWN, 0.0, "unknown")


class YOLOParkingClassifier:
    """Wraps a YOLOv8 classification model for parking occupancy inference."""

    def __init__(
        self,
        model_path: Path | str,
        conf_threshold: float = 0.50,
        device: str | None = None,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.device = device if device is not None else get_best_device()
        self._model = None
        self._class_names: list[str] = []
        self._consecutive_failures = 0
        self._fatal_error: str | None = None
        self._load_model(Path(model_path))

    def _load_model(self, model_path: Path) -> None:
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        try:
            from ultralytics import YOLO
            self._model = YOLO(str(model_path))
            self._model.to(self.device)
            if hasattr(self._model, "names") and self._model.names:
                self._class_names = list(self._model.names.values())
            logger.info("Loaded classifier model from %s on device=%s", model_path, self.device)
            logger.info("Model classes: %s", self._class_names)
        except Exception as e:
            raise RuntimeError(f"Failed to load model {model_path}: {e}") from e

    def _parse_result(self, result) -> ClassificationResult:
        """Parse one ultralytics result object into ClassificationResult."""
        probs = result.probs
        if probs is None:
            return ClassificationResult(ParkingStatus.UNKNOWN, 0.0, "no_probs")

        top1_idx = int(probs.top1)
        top1_conf = float(probs.top1conf)
        names = result.names if result.names else {}
        raw_class = names.get(top1_idx, str(top1_idx))

        prob_data: dict[str, float] = {}
        if probs.data is not None:
            for idx, conf in enumerate(probs.data.tolist()):
                prob_data[names.get(idx, str(idx))] = float(conf)

        if top1_conf < self.conf_threshold:
            return ClassificationResult(ParkingStatus.UNKNOWN, top1_conf, raw_class, prob_data)

        status = _normalize_label(raw_class)
        if status is None:
            logger.warning("Unknown class name '%s'; returning UNKNOWN", raw_class)
            status = ParkingStatus.UNKNOWN

        return ClassificationResult(status, top1_conf, raw_class, prob_data)

    def classify_batch(self, crops: list[np.ndarray | None]) -> list[ClassificationResult]:
        """
        Classify all crops in ONE model call instead of N separate calls.

        Invalid/None crops get UNKNOWN automatically.
        Returns list of ClassificationResult aligned with input crops list.
        """
        n = len(crops)
        output: list[ClassificationResult] = [
            ClassificationResult(ParkingStatus.UNKNOWN, 0.0, "invalid")
            for _ in range(n)
        ]

        if self._fatal_error is not None:
            return output

        # Collect valid crops and remember their original indices
        valid_indices: list[int] = []
        valid_rgb: list[np.ndarray] = []

        for i, crop in enumerate(crops):
            if crop is not None and crop.size > 0 and crop.ndim == 3:
                valid_indices.append(i)
                # BGR → RGB required by torchvision transforms inside YOLOv8
                valid_rgb.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

        if not valid_rgb:
            return output

        try:
            # Single model call for all crops — main speedup
            batch_results = self._model(valid_rgb, verbose=False)
            self._consecutive_failures = 0
        except Exception as e:
            self._consecutive_failures += 1
            err_str = str(e)
            if self._consecutive_failures == 1:
                logger.warning("Classifier batch inference failed: %s", err_str)
            if self._consecutive_failures >= 5:
                self._fatal_error = err_str
                logger.error(
                    "FATAL: Classifier failing repeatedly. "
                    "Wrong conda/venv environment? Error: %s", err_str,
                )
            return output

        for orig_idx, result in zip(valid_indices, batch_results):
            output[orig_idx] = self._parse_result(result)

        return output

    def classify(self, crop: np.ndarray) -> ClassificationResult:
        """Classify single crop. Use classify_batch() for multiple spaces."""
        return self.classify_batch([crop])[0]
