"""
Prepare CNRPark+EXT dataset into YOLOv8 classification format.

Handles two dataset sub-structures automatically:

1. CNRPark-Patches-150x150  — label from parent folder name (busy/free)
   Structure: <camera>/busy|free/<image>

2. CNR-EXT-Patches-150x150  — label from LABELS/all.txt (0=empty, 1=occupied)
   Structure: PATCHES/<WEATHER>/<DATE>/<CAMERA>/<image> + LABELS/all.txt

Usage:
    python prepare_dataset.py \\
        --raw-dir /path/to/dataset \\
        --output-dir data/processed/cnrpark_yolo_cls \\
        --train-ratio 0.7 --val-ratio 0.15 --test-ratio 0.15 \\
        --seed 42
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# Folder-name → label mappings
EMPTY_NAMES = {"empty", "vacant", "free", "negative", "0"}
OCCUPIED_NAMES = {"occupied", "busy", "full", "positive", "1"}


def infer_label_from_path(path: Path) -> str | None:
    """Walk ancestors to find a folder name that indicates empty/occupied."""
    for part in reversed(path.parts):
        lower = part.lower().strip()
        if lower in EMPTY_NAMES:
            return "empty"
        if lower in OCCUPIED_NAMES:
            return "occupied"
    return None


def collect_cnrpark_patches(raw_dir: Path) -> list[tuple[Path, str]]:
    """
    Collect from CNRPark-Patches-150x150.
    Structure: <cam>/busy|free/<image.jpg>
    """
    results: list[tuple[Path, str]] = []
    skipped = 0
    for img_path in raw_dir.rglob("*"):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        label = infer_label_from_path(img_path)
        if label is None:
            logger.debug("Cannot infer label for: %s", img_path)
            skipped += 1
            continue
        results.append((img_path, label))
    if skipped:
        logger.warning("CNRPark-Patches: skipped %d files with unknown labels", skipped)
    return results


def collect_cnrext_patches(raw_dir: Path) -> list[tuple[Path, str]]:
    """
    Collect from CNR-EXT-Patches-150x150 using LABELS/all.txt.
    Label file format: WEATHER/DATE/CAMERA/image.jpg 0|1
    0 = empty, 1 = occupied
    """
    patches_dir = raw_dir / "PATCHES"
    labels_file = raw_dir / "LABELS" / "all.txt"

    if not labels_file.exists():
        logger.warning("LABELS/all.txt not found in %s; falling back to folder names", raw_dir)
        return collect_cnrpark_patches(patches_dir)

    results: list[tuple[Path, str]] = []
    skipped = 0

    with labels_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                skipped += 1
                continue
            rel_path_str = parts[0]
            label_int = parts[1]

            if label_int == "0":
                label = "empty"
            elif label_int == "1":
                label = "occupied"
            else:
                skipped += 1
                continue

            img_path = patches_dir / rel_path_str
            if not img_path.exists():
                logger.debug("Image not found: %s", img_path)
                skipped += 1
                continue

            results.append((img_path, label))

    if skipped:
        logger.warning("CNR-EXT-Patches: skipped %d entries", skipped)
    return results


def collect_all_images(raw_dir: Path) -> list[tuple[Path, str]]:
    """
    Auto-detect sub-dataset type and collect all labelled images.
    Searches for both CNRPark-Patches and CNR-EXT-Patches sub-dirs.
    """
    all_samples: list[tuple[Path, str]] = []

    # Look for known sub-directories
    cnrpark_dir = raw_dir / "CNRPark-Patches-150x150"
    cnrext_dir = raw_dir / "CNR-EXT-Patches-150x150"

    found_any = False

    if cnrpark_dir.exists():
        logger.info("Found CNRPark-Patches-150x150 at %s", cnrpark_dir)
        samples = collect_cnrpark_patches(cnrpark_dir)
        logger.info("  → %d labelled images", len(samples))
        all_samples.extend(samples)
        found_any = True

    if cnrext_dir.exists():
        logger.info("Found CNR-EXT-Patches-150x150 at %s", cnrext_dir)
        samples = collect_cnrext_patches(cnrext_dir)
        logger.info("  → %d labelled images", len(samples))
        all_samples.extend(samples)
        found_any = True

    if not found_any:
        # Fallback: treat raw_dir itself as a flat directory with folder-based labels
        logger.info("No known sub-directories found; scanning %s for folder-labelled images", raw_dir)
        for img_path in raw_dir.rglob("*"):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label = infer_label_from_path(img_path)
            if label is None:
                continue
            all_samples.append((img_path, label))

    return all_samples


def split_samples(
    samples: list[tuple[Path, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[list, list, list]:
    """Shuffle and split while keeping both labels represented in each split."""
    rng = random.Random(seed)

    by_label: dict[str, list] = defaultdict(list)
    for item in samples:
        by_label[item[1]].append(item)

    train, val, test = [], [], []
    for label, items in by_label.items():
        rng.shuffle(items)
        n = len(items)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:])

    return train, val, test


def copy_split(
    split_items: list[tuple[Path, str]],
    split_name: str,
    output_dir: Path,
) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for src_path, label in split_items:
        dest_dir = output_dir / split_name / label
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / src_path.name
        # Avoid filename collisions by prefixing with source hash
        if dest_path.exists():
            stem = src_path.stem
            suffix = src_path.suffix
            dest_path = dest_dir / f"{stem}_{abs(hash(str(src_path)))}{suffix}"
        shutil.copy2(src_path, dest_path)
        counts[label] += 1
    return counts


def validate_ratios(train: float, val: float, test: float) -> None:
    if not (0 < train < 1 and 0 < val < 1 and 0 < test < 1):
        raise ValueError("All ratios must be between 0 and 1")
    total = train + val + test
    if abs(total - 1.0) > 0.01:
        raise ValueError(f"Ratios must sum to ~1.0, got {total:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CNRPark+EXT for YOLOv8 classification")
    parser.add_argument("--raw-dir", required=True, type=Path,
                        help="Root of the raw CNRPark+EXT dataset")
    parser.add_argument("--output-dir", default="data/processed/cnrpark_yolo_cls", type=Path,
                        help="Output directory for YOLOv8 classification dataset")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Validate
    if not args.raw_dir.exists():
        logger.error("Raw directory does not exist: %s", args.raw_dir)
        sys.exit(1)

    try:
        validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)
    except ValueError as e:
        logger.error("Invalid ratios: %s", e)
        sys.exit(1)

    # Collect
    logger.info("Scanning dataset at: %s", args.raw_dir)
    samples = collect_all_images(args.raw_dir)

    if not samples:
        logger.error("No labelled images found in %s", args.raw_dir)
        sys.exit(1)

    empty_count = sum(1 for _, lbl in samples if lbl == "empty")
    occupied_count = sum(1 for _, lbl in samples if lbl == "occupied")
    logger.info("Found %d total images: %d empty, %d occupied", len(samples), empty_count, occupied_count)

    # Split
    train, val, test = split_samples(
        samples, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
    )
    logger.info("Split: train=%d  val=%d  test=%d", len(train), len(val), len(test))

    # Copy
    logger.info("Copying to %s ...", args.output_dir)
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.error("Cannot create output directory: %s", e)
        sys.exit(1)

    train_counts = copy_split(train, "train", args.output_dir)
    val_counts = copy_split(val, "val", args.output_dir)
    test_counts = copy_split(test, "test", args.output_dir)

    # Summary
    print("\n" + "=" * 50)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 50)
    print(f"Output:          {args.output_dir.resolve()}")
    print(f"Total images:    {len(samples)}")
    print(f"  Empty:         {empty_count}")
    print(f"  Occupied:      {occupied_count}")
    print(f"Train ({args.train_ratio:.0%}):   {len(train)}  {dict(train_counts)}")
    print(f"Val   ({args.val_ratio:.0%}):   {len(val)}   {dict(val_counts)}")
    print(f"Test  ({args.test_ratio:.0%}):   {len(test)}  {dict(test_counts)}")
    print("=" * 50)


if __name__ == "__main__":
    main()
