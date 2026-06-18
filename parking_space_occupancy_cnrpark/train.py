"""Train YOLOv8 classification model on CNRPark+EXT dataset."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.utils import get_best_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

REQUIRED_SPLITS = ["train", "val"]
REQUIRED_CLASSES = ["empty", "occupied"]


def validate_dataset(data_dir: Path) -> None:
    """Ensure dataset has correct YOLOv8 classification structure."""
    for split in REQUIRED_SPLITS:
        for cls in REQUIRED_CLASSES:
            cls_dir = data_dir / split / cls
            if not cls_dir.exists():
                raise FileNotFoundError(
                    f"Missing required directory: {cls_dir}\n"
                    f"Run prepare_dataset.py first."
                )
            images = list(cls_dir.glob("*"))
            if not images:
                raise ValueError(f"Directory is empty: {cls_dir}")
            logger.info("  %s/%s: %d images", split, cls, len(images))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 classifier on parking dataset")
    parser.add_argument("--data", required=True, type=Path,
                        help="Path to processed dataset (data/processed/cnrpark_yolo_cls)")
    parser.add_argument("--model", default="yolov8n-cls.pt",
                        help="YOLOv8 classification model (default: yolov8n-cls.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--project", default="runs/classify")
    parser.add_argument("--name", default="cnrpark_yolov8n_cls")
    parser.add_argument("--device", default=None,
                        help="Device: cpu, 0, 0,1, mps (default: auto)")
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience (default: 10)")
    args = parser.parse_args()

    # Validate dataset
    data_dir = Path(args.data)
    if not data_dir.exists():
        logger.error("Dataset directory not found: %s", data_dir)
        sys.exit(1)

    logger.info("Validating dataset at: %s", data_dir)
    try:
        validate_dataset(data_dir)
    except (FileNotFoundError, ValueError) as e:
        logger.error("Dataset validation failed: %s", e)
        sys.exit(1)

    # Import ultralytics
    try:
        from ultralytics import YOLO
    except ImportError:
        logger.error("ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    logger.info("Loading model: %s", args.model)
    try:
        model = YOLO(args.model)
    except Exception as e:
        logger.error("Failed to load model '%s': %s", args.model, e)
        sys.exit(1)

    logger.info("Starting training...")
    logger.info("  Data:    %s", data_dir)
    logger.info("  Epochs:  %d", args.epochs)
    logger.info("  Imgsz:   %d", args.imgsz)
    logger.info("  Batch:   %d", args.batch)
    logger.info("  Project: %s  Name: %s", args.project, args.name)

    # Resolve device: explicit flag → auto-detect (MPS on M1, CUDA on Nvidia, else CPU)
    device = args.device if args.device is not None else get_best_device()
    logger.info("Training device: %s", device)

    train_kwargs: dict = {
        "data": str(data_dir),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": args.project,
        "name": args.name,
        "patience": args.patience,
        "device": device,
        "exist_ok": True,
    }

    try:
        results = model.train(**train_kwargs)
    except Exception as e:
        logger.error("Training failed: %s", e)
        sys.exit(1)

    # Locate best.pt — ultralytics 8.4+ may nest project under runs/{task}/
    # so we search by glob rather than assuming a fixed path.
    best_pt = Path(args.project) / args.name / "weights" / "best.pt"
    if not best_pt.exists():
        candidates = sorted(Path(".").rglob(f"{args.name}/weights/best.pt"))
        if candidates:
            best_pt = candidates[-1]  # most recent

    if best_pt.exists():
        logger.info("=" * 50)
        logger.info("Training complete!")
        logger.info("Best model: %s", best_pt.resolve())
        logger.info("=" * 50)
        print(f"\nBest model: {best_pt.resolve()}")
        print(f"\nRun inference with:")
        print(f"  python main.py --source <video_or_image> --model \"{best_pt}\" --show")
    else:
        logger.warning("best.pt not found. Search manually under: %s/", args.project)
        logger.info("Run: find runs/ -name best.pt")


if __name__ == "__main__":
    main()
