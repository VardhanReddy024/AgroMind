"""Data loading, EDA inspection, transformations, and stratified splitting utilities."""

from src.data.eda_stats import analyze_dataset, format_eda_summary, save_eda_summary

try:
    from src.data.pipeline import IMAGENET_MEAN, IMAGENET_STD, build_dataloaders, get_transforms
except ModuleNotFoundError:
    # Allow lightweight EDA utilities and tests to import when PyTorch is absent.
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    build_dataloaders = None  # type: ignore[assignment]
    get_transforms = None  # type: ignore[assignment]

__all__ = [
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "analyze_dataset",
    "build_dataloaders",
    "format_eda_summary",
    "get_transforms",
    "save_eda_summary",
]
