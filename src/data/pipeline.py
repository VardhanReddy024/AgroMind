"""Data pipeline for PlantVillage image transforms, split manifests, and DataLoaders."""

import csv
from pathlib import Path
from typing import Optional

from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Create training and evaluation torchvision transform pipelines.

    Args:
        img_size: Target square image size in pixels.

    Returns:
        A tuple of ``(train_tf, eval_tf)`` Compose transforms.
    """
    if img_size <= 0:
        raise ValueError(f"img_size must be positive, got {img_size}")

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    return train_tf, eval_tf


def _validate_split_ratios(split_ratios: tuple[float, float, float]) -> tuple[float, float, float]:
    """Validate that train/val/test ratios are positive and sum to 1.0."""
    if len(split_ratios) != 3:
        raise ValueError(f"split_ratios must have 3 elements, got {len(split_ratios)}")
    train_ratio, val_ratio, test_ratio = split_ratios
    if any(r <= 0.0 for r in split_ratios):
        raise ValueError(f"All split ratios must be > 0, got {split_ratios}")
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split_ratios must sum to 1.0, got {total:.6f}")
    return train_ratio, val_ratio, test_ratio


def _save_split_manifests(
    samples: list[tuple[str, int]],
    classes: list[str],
    split_indices: dict[str, list[int]],
    splits_dir: str,
) -> None:
    """Persist stratified train/val/test CSV manifests for zero-leakage auditing."""
    out_dir = Path(splits_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, indices in split_indices.items():
        csv_path = out_dir / f"{split_name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["filepath", "label", "class_name"],
                lineterminator="\n",
            )
            writer.writeheader()
            for idx in indices:
                filepath, label = samples[idx]
                writer.writerow(
                    {
                        "filepath": Path(filepath).as_posix(),
                        "label": label,
                        "class_name": classes[label],
                    }
                )


def build_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    img_size: int = 224,
    num_workers: int = 2,
    seed: int = 42,
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    splits_dir: str = "data/splits",
    save_splits: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Build stratified train, validation, and test DataLoaders from an ImageFolder root.

    Uses separate ``ImageFolder`` instances for training and evaluation so validation
    and test subsets never inherit training augmentations.

    Args:
        data_dir: Path to root directory organized into class subdirectories.
        batch_size: Mini-batch size for all DataLoaders.
        img_size: Target image height and width in pixels.
        num_workers: Number of DataLoader worker processes.
        seed: Random seed for reproducible stratified splitting.
        split_ratios: Tuple of ``(train_ratio, val_ratio, test_ratio)`` summing to 1.0.
        splits_dir: Directory where ``train.csv``, ``val.csv``, and ``test.csv`` are saved.
        save_splits: When ``True``, writes stratified split manifests to ``splits_dir``.

    Returns:
        ``(train_loader, val_loader, test_loader, classes)`` where ``classes`` is the
        sorted list of class folder names.
    """
    root_path = Path(data_dir)
    if not root_path.exists() or not root_path.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    _, val_ratio, test_ratio = _validate_split_ratios(split_ratios)
    train_tf, eval_tf = get_transforms(img_size=img_size)

    # Instantiate separate ImageFolder objects so val/test Subsets stay augmentation-free.
    train_dataset = datasets.ImageFolder(root=str(root_path), transform=train_tf)
    eval_dataset = datasets.ImageFolder(root=str(root_path), transform=eval_tf)

    if len(train_dataset) == 0:
        raise ValueError(f"No images found under dataset directory: {data_dir}")

    targets: list[int] = train_dataset.targets
    indices: list[int] = list(range(len(targets)))

    holdout_ratio = val_ratio + test_ratio
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=holdout_ratio,
        stratify=targets,
        random_state=seed,
    )

    temp_targets = [targets[i] for i in temp_idx]
    relative_test_ratio = test_ratio / holdout_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        stratify=temp_targets,
        random_state=seed,
    )

    if save_splits:
        _save_split_manifests(
            samples=train_dataset.samples,
            classes=list(train_dataset.classes),
            split_indices={"train": train_idx, "val": val_idx, "test": test_idx},
            splits_dir=splits_dir,
        )

    train_subset: Subset = Subset(train_dataset, train_idx)
    val_subset: Subset = Subset(eval_dataset, val_idx)
    test_subset: Subset = Subset(eval_dataset, test_idx)

    pin_memory: bool = torch.cuda.is_available()
    generator: Optional[torch.Generator] = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader, list(train_dataset.classes)
