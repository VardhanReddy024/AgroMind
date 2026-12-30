"""Two-phase PyTorch training pipeline for AgroMind crop disease CNN models."""

import argparse
import importlib.util
import logging
from pathlib import Path
import random
import sys
from typing import Any, Optional

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agromind.train")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train AgroMind PlantVillage CNN classifier (two-phase transfer learning)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to YAML training configuration file.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=["efficientnet_b0", "resnet18"],
        help="Optional backbone architecture override (defaults to config model.primary_arch).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="Directory where best_<arch>.pt checkpoints are saved.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a 1-epoch synthetic tensor smoke test (or print execution plan if torch is absent).",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict[str, Any]:
    """Load and validate required top-level keys from the YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    required_sections = ("dataset", "dataloader", "model", "training")
    missing = [section for section in required_sections if section not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {', '.join(missing)}")

    return config


def _torch_available() -> bool:
    """Return True when both PyTorch and torchvision are importable."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("torchvision") is not None
    )


def _set_deterministic_seed(seed: int, torch_module: Optional[Any] = None) -> None:
    """Seed Python, NumPy, and optionally PyTorch PRNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    if torch_module is not None:
        torch_module.manual_seed(seed)
        if torch_module.cuda.is_available():
            torch_module.cuda.manual_seed_all(seed)


def _train_one_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    optimizer: Any,
    device: Any,
) -> tuple[float, float]:
    """Run one training epoch and return ``(avg_loss, top1_accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += int(batch_size)

    avg_loss = running_loss / max(total, 1)
    top1_acc = correct / max(total, 1)
    return avg_loss, top1_acc


def _evaluate_epoch(
    model: Any,
    loader: Any,
    criterion: Any,
    device: Any,
    torch_module: Any,
    f1_fn: Any,
) -> tuple[float, float, float]:
    """Evaluate one validation epoch and return ``(avg_loss, top1_accuracy, macro_f1)``."""
    model.eval()
    running_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    with torch_module.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(labels.cpu().tolist())

    total = max(len(all_targets), 1)
    correct = sum(int(p == t) for p, t in zip(all_preds, all_targets))
    avg_loss = running_loss / total
    top1_acc = correct / total
    macro_f1 = float(f1_fn(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, top1_acc, macro_f1


def _run_phase(
    phase_name: str,
    model: Any,
    arch: str,
    backbone_trainable: bool,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    train_loader: Any,
    val_loader: Any,
    criterion: Any,
    device: Any,
    torch_module: Any,
    f1_fn: Any,
    set_backbone_fn: Any,
    best_macro_f1: float,
    checkpoint_path: Optional[Path],
    classes: list[str],
    img_size: int,
) -> tuple[float, list[dict[str, Any]]]:
    """Execute one training phase with AdamW and validation Macro-F1 early stopping."""
    set_backbone_fn(model, arch=arch, trainable=backbone_trainable)
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch_module.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    history: list[dict[str, Any]] = []
    epochs_no_improve = 0

    logger.info(
        "Starting %s | backbone_trainable=%s | epochs=%d | lr=%.6g | trainable_tensors=%d",
        phase_name,
        backbone_trainable,
        epochs,
        lr,
        len(trainable_params),
    )

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_macro_f1 = _evaluate_epoch(
            model, val_loader, criterion, device, torch_module, f1_fn
        )

        record = {
            "phase": phase_name,
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
        }
        history.append(record)
        logger.info(
            "%s Epoch %d/%d | train_loss=%.4f train_acc=%.4f | "
            "val_loss=%.4f val_acc=%.4f val_macro_f1=%.4f",
            phase_name,
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_macro_f1,
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            epochs_no_improve = 0
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch_module.save(
                    {
                        "arch": arch,
                        "classes": classes,
                        "num_classes": len(classes),
                        "img_size": img_size,
                        "val_macro_f1": val_macro_f1,
                        "val_top1_acc": val_acc,
                        "phase": phase_name,
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                    },
                    checkpoint_path,
                )
                logger.info(
                    "Saved best checkpoint to %s (val_macro_f1=%.4f)",
                    checkpoint_path.as_posix(),
                    best_macro_f1,
                )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "Early stopping %s after %d epochs without Macro-F1 improvement.",
                    phase_name,
                    patience,
                )
                break

    return best_macro_f1, history


def _log_dry_run_plan(config: dict[str, Any], arch: str, output_dir: str) -> None:
    """Print the exact two-phase training execution plan when PyTorch is unavailable."""
    dataset_cfg = config["dataset"]
    dataloader_cfg = config["dataloader"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    checkpoint_target = Path(output_dir) / f"best_{arch}.pt"
    plan_lines = [
        "=== AgroMind Training Dry-Run Plan (torch unavailable locally) ===",
        f"Dataset          : {dataset_cfg['name']} ({dataset_cfg['num_classes']} classes, "
        f"{dataset_cfg['img_size']}x{dataset_cfg['img_size']})",
        f"Splits           : {dataset_cfg['train_ratio']}/{dataset_cfg['val_ratio']}/"
        f"{dataset_cfg['test_ratio']} (seed={dataset_cfg['seed']}) -> {dataset_cfg['splits_dir']}",
        f"DataLoader       : batch_size={dataloader_cfg['batch_size']}, "
        f"num_workers={dataloader_cfg['num_workers']}",
        f"Model            : arch={arch}, pretrained={model_cfg['pretrained']}, "
        f"dropout={model_cfg['dropout']}",
        f"Phase 1 (Warmup) : frozen backbone, epochs={training_cfg['epochs_head']}, "
        f"AdamW lr={float(training_cfg['lr_head'])}, CrossEntropyLoss",
        f"Phase 2 (Finetune): unfrozen backbone, epochs={training_cfg['epochs_finetune']}, "
        f"AdamW lr={float(training_cfg['lr_finetune'])}, "
        f"weight_decay={float(training_cfg['weight_decay'])}",
        f"Early Stopping   : monitor=val_macro_f1, patience={training_cfg['early_stopping_patience']}",
        f"Best Checkpoint  : {checkpoint_target.as_posix()}",
    ]
    print("\n".join(plan_lines))


def run_training(
    config: dict[str, Any],
    arch_override: Optional[str] = None,
    output_dir: str = "models",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute two-phase transfer learning training or synthetic dry-run verification."""
    dataset_cfg = config["dataset"]
    dataloader_cfg = config["dataloader"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    arch = arch_override or str(model_cfg["primary_arch"])
    num_classes = int(dataset_cfg["num_classes"])
    img_size = int(dataset_cfg["img_size"])
    seed = int(dataset_cfg["seed"])
    dropout = float(model_cfg["dropout"])
    pretrained = bool(model_cfg["pretrained"])
    epochs_head = int(training_cfg["epochs_head"])
    epochs_finetune = int(training_cfg["epochs_finetune"])
    lr_head = float(training_cfg["lr_head"])
    lr_finetune = float(training_cfg["lr_finetune"])
    weight_decay = float(training_cfg["weight_decay"])
    patience = int(training_cfg["early_stopping_patience"])

    logger.info(
        "Training config loaded | arch=%s | dataset=%s (%d classes, %dx%d) | dry_run=%s",
        arch,
        dataset_cfg["name"],
        num_classes,
        img_size,
        img_size,
        dry_run,
    )

    if not _torch_available():
        if dry_run:
            _set_deterministic_seed(seed)
            _log_dry_run_plan(config, arch=arch, output_dir=output_dir)
            return {
                "mode": "dry_run_no_torch",
                "arch": arch,
                "torch_available": False,
                "history": [],
            }
        raise RuntimeError(
            "PyTorch and torchvision are required for full training. "
            "Install requirements.txt or pass --dry-run to inspect the execution plan."
        )

    from sklearn.metrics import f1_score
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    from src.data.pipeline import build_dataloaders
    from src.models.transfer_cnn import build_model, set_backbone_trainable

    _set_deterministic_seed(seed, torch_module=torch)
    device = torch.device("cpu" if dry_run else ("cuda" if torch.cuda.is_available() else "cpu"))
    criterion = nn.CrossEntropyLoss()

    if dry_run:
        train_x = torch.randn(16, 3, img_size, img_size)
        train_y = torch.arange(16) % num_classes
        val_x = torch.randn(8, 3, img_size, img_size)
        val_y = torch.arange(8) % num_classes

        train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=4, shuffle=True)
        val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=4, shuffle=False)
        classes = [f"Class_{i}" for i in range(num_classes)]
        model = build_model(
            arch=arch, num_classes=num_classes, dropout=dropout, pretrained=False
        ).to(device)
        checkpoint_path: Optional[Path] = None
        phase1_epochs = 1
        phase2_epochs = 1
    else:
        split_ratios = (
            float(dataset_cfg["train_ratio"]),
            float(dataset_cfg["val_ratio"]),
            float(dataset_cfg["test_ratio"]),
        )
        train_loader, val_loader, _, classes = build_dataloaders(
            data_dir=str(dataset_cfg["raw_dir"]),
            batch_size=int(dataloader_cfg["batch_size"]),
            img_size=img_size,
            num_workers=int(dataloader_cfg["num_workers"]),
            seed=seed,
            split_ratios=split_ratios,
            splits_dir=str(dataset_cfg["splits_dir"]),
            save_splits=True,
        )
        model = build_model(
            arch=arch,
            num_classes=len(classes),
            dropout=dropout,
            pretrained=pretrained,
        ).to(device)
        checkpoint_path = Path(output_dir) / f"best_{arch}.pt"
        phase1_epochs = epochs_head
        phase2_epochs = epochs_finetune

    best_macro_f1 = -1.0
    history: list[dict[str, Any]] = []

    best_macro_f1, phase1_history = _run_phase(
        phase_name="Phase1_HeadWarmup",
        model=model,
        arch=arch,
        backbone_trainable=False,
        epochs=phase1_epochs,
        lr=lr_head,
        weight_decay=weight_decay,
        patience=patience,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        torch_module=torch,
        f1_fn=f1_score,
        set_backbone_fn=set_backbone_trainable,
        best_macro_f1=best_macro_f1,
        checkpoint_path=checkpoint_path,
        classes=classes,
        img_size=img_size,
    )
    history.extend(phase1_history)

    best_macro_f1, phase2_history = _run_phase(
        phase_name="Phase2_FullFineTune",
        model=model,
        arch=arch,
        backbone_trainable=True,
        epochs=phase2_epochs,
        lr=lr_finetune,
        weight_decay=weight_decay,
        patience=patience,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        device=device,
        torch_module=torch,
        f1_fn=f1_score,
        set_backbone_fn=set_backbone_trainable,
        best_macro_f1=best_macro_f1,
        checkpoint_path=checkpoint_path,
        classes=classes,
        img_size=img_size,
    )
    history.extend(phase2_history)

    return {
        "mode": "dry_run_synthetic" if dry_run else "full_training",
        "arch": arch,
        "torch_available": True,
        "best_val_macro_f1": round(best_macro_f1, 4),
        "checkpoint": checkpoint_path.as_posix() if checkpoint_path is not None else None,
        "history": history,
    }


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    config = load_config(args.config)
    run_training(
        config,
        arch_override=args.arch,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
