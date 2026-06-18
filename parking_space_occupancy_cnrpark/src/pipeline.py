from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.classifier import ClassificationResult, YOLOParkingClassifier
from src.occupancy_manager import OccupancyManager, StatusChange
from src.parking_space import ParkingSpace, ParkingStatus
from src.polygon_cropper import crop_parking_space
from src.timer_manager import get_current_duration
from src.visualizer import draw_hud, draw_spaces

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    annotated: np.ndarray
    results: dict[str, ClassificationResult]
    changes: list[StatusChange]
    durations_before: dict[str, float]
    fps: float
    timestamp: float
    occupied: int
    empty: int
    unknown: int
    total: int


class InferencePipeline:
    """
    FrameGrabber + InferenceWorker in separate daemon threads.

    Call `start(frame_iter)` to begin. Read from `result_queue` in the
    main thread to get annotated frames and status change events.

    When the source is exhausted, a sentinel `None` is placed on
    result_queue to signal completion.
    """

    def __init__(
        self,
        classifier: YOLOParkingClassifier,
        spaces: list[ParkingSpace],
        manager: OccupancyManager,
        crop_mode: str = "bbox",
        source_type: str = "video",
        model_path: str = "",
        source_fps: float = 0.0,
        frame_queue_size: int = 2,
        result_queue_size: int = 4,
    ) -> None:
        self.classifier = classifier
        self.spaces = spaces
        self.manager = manager
        self.crop_mode = crop_mode
        self.source_type = source_type
        self.model_path = model_path
        # Throttle grabber to this FPS so video plays at real-time speed.
        # 0 = no throttle (webcam drives its own pace).
        self._frame_interval = (1.0 / source_fps) if source_fps > 0 else 0.0

        self._stop = threading.Event()
        self._frame_q: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=frame_queue_size)
        self.result_queue: queue.Queue[Optional[InferenceResult]] = queue.Queue(maxsize=result_queue_size)

        self._grabber: Optional[threading.Thread] = None
        self._worker: Optional[threading.Thread] = None

        self._fps_counter = 0
        self._fps_start = time.time()
        self._fps = 0.0
        self._fps_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, frame_iter) -> None:
        """Start both threads. frame_iter is any iterable of np.ndarray."""
        self._stop.clear()
        self._grabber = threading.Thread(
            target=self._grabber_loop, args=(frame_iter,),
            daemon=True, name="FrameGrabber",
        )
        self._worker = threading.Thread(
            target=self._worker_loop,
            daemon=True, name="InferenceWorker",
        )
        self._grabber.start()
        self._worker.start()

    def stop(self) -> None:
        """Signal both threads to exit."""
        self._stop.set()
        try:
            self._frame_q.put_nowait(None)  # unblock worker
        except queue.Full:
            pass

    def join(self, timeout: float = 5.0) -> None:
        for t in (self._worker, self._grabber):
            if t and t.is_alive():
                t.join(timeout)

    def is_running(self) -> bool:
        return bool(self._worker and self._worker.is_alive())

    # ------------------------------------------------------------------
    # Thread loops
    # ------------------------------------------------------------------

    def _grabber_loop(self, frame_iter) -> None:
        try:
            for frame in frame_iter:
                if self._stop.is_set():
                    break

                # Real-time throttle: sleep so video plays at source FPS, not full CPU speed.
                if self._frame_interval > 0:
                    time.sleep(self._frame_interval)

                # Drop stale frames to prevent queue build-up when inference is slower than FPS
                if self._frame_q.full():
                    try:
                        self._frame_q.get_nowait()
                    except queue.Empty:
                        pass
                self._frame_q.put(frame)
        except Exception as e:
            logger.error("FrameGrabber error: %s", e, exc_info=True)
        finally:
            self._frame_q.put(None)  # sentinel

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._frame_q.get(timeout=1.0)
            except queue.Empty:
                continue

            if frame is None:
                break  # grabber finished

            now = time.time()

            # FPS tracking
            with self._fps_lock:
                self._fps_counter += 1
                elapsed = now - self._fps_start
                if elapsed >= 1.0:
                    self._fps = self._fps_counter / elapsed
                    self._fps_counter = 0
                    self._fps_start = now
                fps_snap = self._fps

            # Crop every space
            crops: list = []
            for space in self.spaces:
                try:
                    crop = crop_parking_space(frame, space.polygon, mode=self.crop_mode)
                    crops.append(crop if (crop is not None and crop.size > 0) else None)
                except Exception as e:
                    logger.warning("Crop error space %s: %s", space.id, e)
                    crops.append(None)

            # Single batch model call
            batch = self.classifier.classify_batch(crops)

            # Update occupancy state and collect changes
            clf_results: dict[str, ClassificationResult] = {}
            changes: list[StatusChange] = []
            durations_before: dict[str, float] = {}

            for space, result in zip(self.spaces, batch):
                clf_results[space.id] = result
                durations_before[space.id] = get_current_duration(space, now)
                change = self.manager.update(space, result)
                if change is not None:
                    changes.append(change)

            occ = sum(1 for s in self.spaces if s.current_status == ParkingStatus.OCCUPIED)
            emp = sum(1 for s in self.spaces if s.current_status == ParkingStatus.EMPTY)
            unk = sum(1 for s in self.spaces if s.current_status == ParkingStatus.UNKNOWN)

            # Draw visualization
            annotated = frame.copy()
            annotated = draw_spaces(annotated, self.spaces, clf_results, self.manager, now)
            annotated = draw_hud(annotated, self.spaces, fps_snap, self.source_type, self.model_path[:40])

            inf_result = InferenceResult(
                annotated=annotated,
                results=clf_results,
                changes=changes,
                durations_before=durations_before,
                fps=fps_snap,
                timestamp=now,
                occupied=occ,
                empty=emp,
                unknown=unk,
                total=len(self.spaces),
            )

            # Non-blocking put — drop oldest result if consumer is slow
            if self.result_queue.full():
                try:
                    self.result_queue.get_nowait()
                except queue.Empty:
                    pass
            self.result_queue.put(inf_result)

        self.result_queue.put(None)  # signal end to consumer
