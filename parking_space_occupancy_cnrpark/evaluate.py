"""Evaluate a YOLOv8 classification model on the parking test split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

EMPTY_LABELS = {"empty", "vacant", "free", "negative", "0"}
OCCUPIED_LABELS = {"occupied", "busy", "full", "positive", "1"}


def normalize_label(label: str) -> str | None:
    lower = label.lower().strip()
    if lower in EMPTY_LABELS:
        return "empty"
    if lower in OCCUPIED_LABELS:
        return "occupied"
    return None


def image_files(paths: Iterable[Path]) -> list[Path]:
    images: list[Path] = []
    for path in paths:
        images.extend(
            sorted(
                p
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
        )
    return images


def collect_test_samples(data_dir: Path) -> tuple[list[Path], list[int]]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Test dataset not found: {data_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Test dataset is not a directory: {data_dir}")

    empty_dirs: list[Path] = []
    occupied_dirs: list[Path] = []

    for child in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        label = normalize_label(child.name)
        if label == "empty":
            empty_dirs.append(child)
        elif label == "occupied":
            occupied_dirs.append(child)

    if not empty_dirs or not occupied_dirs:
        raise ValueError(
            "Test dataset must contain EMPTY and OCCUPIED class directories"
        )

    empty_images = image_files(empty_dirs)
    occupied_images = image_files(occupied_dirs)

    if not empty_images or not occupied_images:
        raise ValueError("Test dataset must contain images for both classes")

    paths = empty_images + occupied_images
    y_true = [0] * len(empty_images) + [1] * len(occupied_images)
    return paths, y_true


def model_class_ids(names: dict[int, str] | list[str]) -> tuple[int, int]:
    if isinstance(names, dict):
        items = names.items()
    else:
        items = enumerate(names)

    empty_id: int | None = None
    occupied_id: int | None = None

    for raw_idx, raw_name in items:
        idx = int(raw_idx)
        label = normalize_label(str(raw_name))
        if label == "empty":
            empty_id = idx
        elif label == "occupied":
            occupied_id = idx

    if empty_id is None or occupied_id is None:
        raise ValueError(
            f"Model names must include EMPTY and OCCUPIED classes, got: {names}"
        )

    return empty_id, occupied_id


def predict_labels(
    model,
    image_paths: list[Path],
    empty_id: int,
    occupied_id: int,
    batch_size: int,
    imgsz: int,
    device: str | None,
) -> list[int]:
    y_pred: list[int] = []

    for start in range(0, len(image_paths), batch_size):
        batch = [str(path) for path in image_paths[start:start + batch_size]]
        results = model.predict(
            batch,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        for result in results:
            if result.probs is None:
                raise RuntimeError("Model returned no classification probabilities")

            top1 = int(result.probs.top1)
            if top1 == empty_id:
                y_pred.append(0)
            elif top1 == occupied_id:
                y_pred.append(1)
            else:
                name = result.names.get(top1, str(top1)) if result.names else str(top1)
                raise RuntimeError(f"Unexpected predicted class: {top1} ({name})")

    return y_pred


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv8 parking-space classifier on test split"
    )
    parser.add_argument("--model", required=True, type=Path, help="Path to best.pt")
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="Path to test split, e.g. data/processed/cnrpark_yolo_cls/test",
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--device", default="cpu", help="Device override: cpu, mps, 0")
    args = parser.parse_args()

    if args.batch < 1:
        print("Error: --batch must be >= 1", file=sys.stderr)
        sys.exit(1)

    if not args.model.exists():
        print(f"Error: model not found: {args.model}", file=sys.stderr)
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: ultralytics not installed. Run: pip install ultralytics", file=sys.stderr)
        sys.exit(1)

    try:
        model = YOLO(str(args.model))
        empty_id, occupied_id = model_class_ids(model.names)
        image_paths, y_true = collect_test_samples(args.data)
        y_pred = predict_labels(
            model=model,
            image_paths=image_paths,
            empty_id=empty_id,
            occupied_id=occupied_id,
            batch_size=args.batch,
            imgsz=args.imgsz,
            device=args.device,
        )

        from sklearn.metrics import (
            accuracy_score,
            confusion_matrix,
            f1_score,
            precision_score,
            recall_score,
        )

        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-Score : {f1:.4f}")
    print("Confusion Matrix:")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")


if __name__ == "__main__":
    main()
