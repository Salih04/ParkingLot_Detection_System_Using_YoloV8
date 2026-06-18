from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator, Literal, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

SourceType = Literal["image", "video", "webcam"]

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".webm", ".flv"}
_STREAM_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://")


def detect_source_type(source: str) -> SourceType:
    """Determine whether source is image, video, RTSP/HTTP stream, or webcam index."""
    # RTSP / HTTP streams
    if any(source.startswith(p) for p in _STREAM_PREFIXES):
        return "video"

    # Webcam index
    try:
        int(source)
        return "webcam"
    except ValueError:
        pass

    suffix = Path(source).suffix.lower()
    if suffix in _IMAGE_EXTS:
        return "image"
    if suffix in _VIDEO_EXTS:
        return "video"
    raise ValueError(f"Unsupported source: {source!r}. Expected image/video path, webcam index, or rtsp:// URL.")


class VideoSource:

    def __init__(self, source: str) -> None:
        self.source = source
        self.source_type: SourceType = detect_source_type(source)
        self.fps: float = 25.0
        self.frame_size: Tuple[int, int] = (1280, 720)  # (w, h)
        self._cap: Optional[cv2.VideoCapture] = None
        self._image: Optional[np.ndarray] = None

    def open(self) -> None:
        if self.source_type == "image":
            self._image = cv2.imread(self.source)
            if self._image is None:
                raise FileNotFoundError(f"Cannot read image: {self.source}")
            h, w = self._image.shape[:2]
            self.frame_size = (w, h)
            self.fps = 1.0
            logger.info("Opened image source: %s (%dx%d)", self.source, w, h)

        elif self.source_type in ("video", "webcam"):
            # Webcam: integer index; RTSP/file: pass as string
            if self.source_type == "webcam":
                idx = int(self.source)
            else:
                idx = self.source
            self._cap = cv2.VideoCapture(idx)
            # For RTSP: use TCP transport to reduce packet loss
            if isinstance(idx, str) and idx.startswith("rtsp://"):
                self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {self.source}")
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = self._cap.get(cv2.CAP_PROP_FPS)
            self.frame_size = (w, h)
            self.fps = fps if fps > 0 else 25.0
            logger.info(
                "Opened %s source: %s (%dx%d @ %.1f fps)",
                self.source_type, self.source, w, h, self.fps,
            )

    def __enter__(self) -> "VideoSource":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.release()

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def frames(self, loop: bool = False) -> Iterator[np.ndarray]:
        """Yield frames. Set loop=True to rewind and repeat a video file indefinitely."""
        if self.source_type == "image":
            if self._image is not None:
                if loop:
                    while True:
                        yield self._image.copy()
                else:
                    yield self._image.copy()
            return

        if self._cap is None:
            raise RuntimeError("Source not opened. Call open() first.")

        while True:
            ret, frame = self._cap.read()
            if not ret:
                if loop and self.source_type == "video":
                    logger.debug("Video looped: %s", self.source)
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.info("Video source exhausted: %s", self.source)
                break
            yield frame

    def read_first_frame(self) -> Optional[np.ndarray]:
        """Read only the first frame (for polygon editor preview)."""
        if self.source_type == "image":
            return self._image.copy() if self._image is not None else None
        if self._cap is not None:
            ret, frame = self._cap.read()
            if ret:
                # Rewind for later iteration
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return frame
        return None
