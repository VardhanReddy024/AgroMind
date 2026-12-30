"""Dataset ingestion and EDA statistics utility for PlantVillage-style folders."""

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".ppm",
    ".bmp",
    ".pgm",
    ".tif",
    ".tiff",
    ".webp",
)


def _compute_dimension_stats(values: list[int]) -> Optional[dict[str, Union[int, float]]]:
    """Compute min, max, mean, and standard deviation for image pixel dimensions."""
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": round(float(arr.mean()), 2),
        "std": round(float(arr.std(ddof=0)), 2),
    }


def analyze_dataset(data_dir: Union[str, Path]) -> dict[str, Any]:
    """Scan an ImageFolder root, validate readability, and compute EDA statistics.

    Args:
        data_dir: Root directory containing one subdirectory per crop-disease class.

    Returns:
        Structured dictionary with class counts, imbalance ratio, dimension stats,
        top-5 largest/smallest classes, and corrupted image details.

    Raises:
        FileNotFoundError: If ``data_dir`` does not exist or is not a directory.
        ValueError: If no class subdirectories are found under ``data_dir``.
    """
    root = Path(data_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    class_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not class_dirs:
        raise ValueError(f"No class subdirectories found under: {data_dir}")

    class_counts: dict[str, int] = {}
    widths: list[int] = []
    heights: list[int] = []
    color_modes: dict[str, int] = {}
    corrupted_files: list[str] = []

    for class_dir in class_dirs:
        valid_count = 0
        image_files = sorted(
            p
            for p in class_dir.rglob("*")
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_files:
            try:
                with Image.open(img_path) as img:
                    img.load()
                    width, height = img.size
                    mode = str(img.mode)
                widths.append(int(width))
                heights.append(int(height))
                color_modes[mode] = color_modes.get(mode, 0) + 1
                valid_count += 1
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
                corrupted_files.append(str(img_path.relative_to(root).as_posix()))

        class_counts[class_dir.name] = valid_count

    total_images = sum(class_counts.values())
    counts_only = list(class_counts.values())
    nonzero_counts = [c for c in counts_only if c > 0]
    imbalance_ratio: Optional[float] = None
    if nonzero_counts:
        imbalance_ratio = round(max(counts_only) / min(nonzero_counts), 4)

    sorted_desc = sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    sorted_asc = sorted(class_counts.items(), key=lambda kv: (kv[1], kv[0]))

    top_5_largest = [
        {"class_name": name, "count": count} for name, count in sorted_desc[:5]
    ]
    top_5_smallest = [
        {"class_name": name, "count": count} for name, count in sorted_asc[:5]
    ]

    return {
        "data_dir": str(root.as_posix()),
        "num_classes": len(class_counts),
        "total_files_scanned": total_images + len(corrupted_files),
        "total_images": total_images,
        "corrupted_count": len(corrupted_files),
        "corrupted_files": corrupted_files,
        "imbalance_ratio": imbalance_ratio,
        "class_counts": class_counts,
        "top_5_largest": top_5_largest,
        "top_5_smallest": top_5_smallest,
        "dimensions": {
            "width": _compute_dimension_stats(widths),
            "height": _compute_dimension_stats(heights),
            "color_modes": dict(sorted(color_modes.items())),
        },
    }


def save_eda_summary(summary: dict[str, Any], out_path: Union[str, Path]) -> Path:
    """Persist the EDA summary dictionary to a JSON file."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return target


def format_eda_summary(summary: dict[str, Any]) -> str:
    """Format an EDA summary dictionary as a readable terminal report table."""
    lines: list[str] = [
        "=== AgroMind PlantVillage EDA Summary ===",
        f"Dataset Root     : {summary['data_dir']}",
        f"Classes Found    : {summary['num_classes']}",
        f"Readable Images  : {summary['total_images']}",
        f"Corrupted Files  : {summary['corrupted_count']}",
        f"Imbalance Ratio  : {summary['imbalance_ratio']}",
    ]

    width_stats = summary["dimensions"]["width"]
    height_stats = summary["dimensions"]["height"]
    if width_stats and height_stats:
        lines.append(
            f"Width (px)       : min={width_stats['min']}, max={width_stats['max']}, "
            f"mean={width_stats['mean']}, std={width_stats['std']}"
        )
        lines.append(
            f"Height (px)      : min={height_stats['min']}, max={height_stats['max']}, "
            f"mean={height_stats['mean']}, std={height_stats['std']}"
        )

    lines.append("")
    lines.append("Top-5 Largest Classes:")
    lines.append(f"  {'Class':<45} {'Count':>8}")
    lines.append(f"  {'-' * 45} {'-' * 8}")
    for entry in summary["top_5_largest"]:
        lines.append(f"  {entry['class_name']:<45} {entry['count']:>8}")

    lines.append("")
    lines.append("Top-5 Smallest Classes:")
    lines.append(f"  {'Class':<45} {'Count':>8}")
    lines.append(f"  {'-' * 45} {'-' * 8}")
    for entry in summary["top_5_smallest"]:
        lines.append(f"  {entry['class_name']:<45} {entry['count']:>8}")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for PlantVillage dataset inspection."""
    parser = argparse.ArgumentParser(
        description="Scan PlantVillage ImageFolder directory and generate EDA JSON summary."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/raw",
        help="Path to PlantVillage ImageFolder directory.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="reports/eda_summary.json",
        help="Output path for the JSON summary report.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    summary = analyze_dataset(args.data_dir)
    out_file = save_eda_summary(summary, args.out)
    print(format_eda_summary(summary))
    print(f"\nSaved EDA summary JSON to: {out_file.as_posix()}")


if __name__ == "__main__":
    main()
