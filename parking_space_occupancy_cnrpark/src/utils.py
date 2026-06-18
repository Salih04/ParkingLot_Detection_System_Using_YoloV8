
from __future__ import annotations

import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


def get_best_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            logger.info("Device: MPS (Apple Silicon GPU)")
            return "mps"
        if torch.cuda.is_available():
            logger.info("Device: CUDA GPU %s", torch.cuda.get_device_name(0))
            return "0"
    except Exception as e:
        logger.warning("Device detection error: %s", e)
    logger.info("Device: CPU")
    return "cpu"


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_output_path(base_dir: Path, name: str, ext: str) -> Path:
    """Generate timestamped output path, e.g. runs/output_20260531_184210.mp4"""
    from datetime import datetime
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_dir = ensure_dir(base_dir)
    return base_dir / f"{name}_{ts}{ext}"
