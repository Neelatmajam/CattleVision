"""Build metadata for the cattle attribute experiments.

The original notebook infers labels from filenames and pairs every RGB image
with its annotation mask. This script keeps that logic, but makes the dataset
root and output path configurable for Kaggle or local runs.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def parse_filename(filename: str) -> tuple[str, float, str] | None:
    """Return (view, weight, gender) parsed from a dataset image filename."""
    parts = filename.split("_")

    try:
        if len(parts) == 5:
            if "b4" in parts[1].lower():
                view = parts[2].lower()
                weight = float(parts[3])
                gender = Path(parts[4]).stem
            else:
                view = parts[1].lower()
                weight = float(parts[2])
                gender = Path(parts[4]).stem
        elif len(parts) == 4:
            view = parts[1].lower()
            weight = float(parts[2])
            gender = Path(parts[3]).stem
        else:
            return None
    except (TypeError, ValueError):
        return None

    gender = gender.upper()
    if weight <= 0 or weight > 2000:
        return None
    if view not in {"s", "r"}:
        return None
    if gender not in {"F", "M"}:
        return None

    return view, weight, gender


def iter_image_files(dataset_dir: Path) -> Iterable[Path]:
    """Yield image files only from directories named `images`."""
    for root, _, files in os.walk(dataset_dir):
        root_path = Path(root)
        if root_path.name.lower() != "images":
            continue

        for filename in files:
            image_path = root_path / filename
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                yield image_path


def build_metadata(dataset_dir: Path, side_only: bool = False) -> tuple[pd.DataFrame, int]:
    """Create the metadata dataframe used by the training scripts."""
    rows: list[tuple[str, str, float, str, str]] = []
    skipped = 0

    for image_path in iter_image_files(dataset_dir):
        parsed = parse_filename(image_path.name)
        if parsed is None:
            skipped += 1
            continue

        view, weight, gender = parsed
        if side_only and view != "s":
            continue

        annotation_path = image_path.parent.with_name("annotations") / f"{image_path.name}___fuse.png"
        if not annotation_path.exists():
            skipped += 1
            continue

        rows.append((str(image_path), str(annotation_path), weight, view, gender))

    df = pd.DataFrame(rows, columns=["image_path", "mask_path", "weight", "view", "gender"])
    return df, skipped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create cattle image metadata from the raw dataset.")
    parser.add_argument("--dataset-dir", required=True, type=Path, help="Root dataset directory, usually the Pixel folder.")
    parser.add_argument("--output", required=True, type=Path, help="CSV path to write metadata.")
    parser.add_argument("--side-only", action="store_true", help="Keep only side-view images where view == 's'.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df, skipped = build_metadata(args.dataset_dir, side_only=args.side_only)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Valid image-mask pairs: {len(df)}")
    print(f"Skipped files: {skipped}")
    print(f"Saved metadata: {args.output}")

    if not df.empty:
        print(f"Weight range: {df['weight'].min():.1f} - {df['weight'].max():.1f} kg")
        print(f"Mean weight: {df['weight'].mean():.1f} kg")
        print("View counts:")
        print(df["view"].value_counts())
        print("Gender counts:")
        print(df["gender"].value_counts())


if __name__ == "__main__":
    main()
