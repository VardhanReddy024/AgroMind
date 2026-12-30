"""Evaluation and CPU latency benchmark pipeline for AgroMind crop disease CNNs."""

import argparse
import importlib.util
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agromind.eval")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model evaluation and latency benchmarking."""
    parser = argparse.ArgumentParser(
        description="Evaluate AgroMind PlantVillage CNN classifier and write baseline metrics JSON."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to YAML training/evaluation configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to trained PyTorch checkpoint (.pt). Defaults to models/best_<arch>.pt.",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=["efficientnet_b0", "resnet18"],
        help="Optional backbone architecture override (defaults to config model.primary_arch).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="reports/baseline_metrics.json",
        help="Output path for JSON evaluation report.",
    )
    parser.add_argument(
        "--latency-runs",
        type=int,
        default=50,
        help="Number of single-image CPU inference passes to benchmark latency.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run verification mode with synthetic predictions/tensors and write JSON report.",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict[str, Any]:
    """Load and validate required top-level keys from the YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation config not found: {config_path}")

    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    required_sections = ("dataset", "dataloader", "model")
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


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Compute Top-1 accuracy, Macro-F1, precision/recall, per-class breakdown, and confusion matrix."""
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty lists of equal length.")

    labels = sorted(set(y_true) | set(y_pred))
    if class_names is not None:
        labels = list(range(len(class_names)))
    else:
        class_names = [f"class_{idx}" for idx in labels]

    top1_accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    macro_precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_recall = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class: dict[str, dict[str, Any]] = {}
    for idx, label_id in enumerate(labels):
        name = class_names[label_id] if label_id < len(class_names) else f"class_{label_id}"
        per_class[name] = {
            "precision": round(float(prec_arr[idx]), 4),
            "recall": round(float(rec_arr[idx]), 4),
            "f1": round(float(f1_arr[idx]), 4),
            "support": int(sup_arr[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "top1_accuracy": round(top1_accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "num_samples": len(y_true),
        "num_classes": len(labels),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def benchmark_cpu_latency(
    model: Any,
    torch_module: Any,
    img_size: int = 224,
    num_runs: int = 50,
    warmup_runs: int = 10,
) -> dict[str, float]:
    """Measure single-image CPU inference latency in milliseconds."""
    cpu_device = torch_module.device("cpu")
    model.to(cpu_device)
    model.eval()
    sample = torch_module.randn(1, 3, img_size, img_size, device=cpu_device)

    with torch_module.inference_mode():
        for _ in range(max(warmup_runs, 0)):
            _ = model(sample)

        timings_ms: list[float] = []
        for _ in range(max(num_runs, 1)):
            start = time.perf_counter()
            _ = model(sample)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            timings_ms.append(elapsed_ms)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "runs": int(len(timings_ms)),
        "mean_ms": round(float(arr.mean()), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def save_metrics_report(report: dict[str, Any], out_path: str) -> Path:
    """Persist evaluation metrics and confusion matrix report to JSON."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return target


def run_evaluation(
    config: dict[str, Any],
    checkpoint_path: Optional[str] = None,
    arch_override: Optional[str] = None,
    out_path: str = "reports/baseline_metrics.json",
    latency_runs: int = 50,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate a trained CNN checkpoint on the held-out test split or run dry-run checks."""
    dataset_cfg = config["dataset"]
    dataloader_cfg = config["dataloader"]
    model_cfg = config["model"]

    arch = arch_override or str(model_cfg["primary_arch"])
    num_classes = int(dataset_cfg["num_classes"])
    img_size = int(dataset_cfg["img_size"])
    seed = int(dataset_cfg["seed"])
    resolved_checkpoint = checkpoint_path or f"models/best_{arch}.pt"

    if not _torch_available():
        if not dry_run:
            raise RuntimeError(
                "PyTorch and torchvision are required for checkpoint evaluation. "
                "Install requirements.txt or pass --dry-run to verify metrics reporting."
            )

        rng = np.random.default_rng(seed)
        class_names = [f"Class_{idx:02d}" for idx in range(num_classes)]
        y_true = [idx for idx in range(num_classes) for _ in range(2)]
        y_pred = [
            idx if rng.random() > 0.25 else int(rng.integers(0, num_classes))
            for idx in y_true
        ]
        metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
        report: dict[str, Any] = {
            "mode": "dry_run_no_torch",
            "is_synthetic_dry_run": True,
            "torch_available": False,
            "arch": arch,
            "checkpoint": resolved_checkpoint,
            "acceptance_target_top1": 0.88,
            "meets_acceptance_target": False,
            "cpu_latency_ms": None,
            "note": (
                "Synthetic dry-run verification without PyTorch; "
                "metrics reflect deterministic mock arrays only."
            ),
            **metrics,
        }
        saved_path = save_metrics_report(report, out_path)
        logger.info(
            "Dry-run evaluation (no torch) completed | synthetic top1=%.4f macro_f1=%.4f | saved=%s",
            report["top1_accuracy"],
            report["macro_f1"],
            saved_path.as_posix(),
        )
        return report

    import torch

    from src.data.pipeline import build_dataloaders
    from src.models.transfer_cnn import build_model

    if dry_run:
        torch.manual_seed(seed)
        class_names = [f"Class_{idx:02d}" for idx in range(num_classes)]
        model = build_model(
            arch=arch,
            num_classes=num_classes,
            dropout=float(model_cfg["dropout"]),
            pretrained=False,
        )
        model.eval()
        inputs = torch.randn(16, 3, img_size, img_size)
        y_true = (torch.arange(16) % num_classes).tolist()
        with torch.inference_mode():
            y_pred = model(inputs).argmax(dim=1).tolist()

        metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
        latency = benchmark_cpu_latency(
            model, torch, img_size=img_size, num_runs=min(latency_runs, 10), warmup_runs=2
        )
        report = {
            "mode": "dry_run_synthetic",
            "is_synthetic_dry_run": True,
            "torch_available": True,
            "arch": arch,
            "checkpoint": resolved_checkpoint,
            "acceptance_target_top1": 0.88,
            "meets_acceptance_target": False,
            "cpu_latency_ms": latency,
            "note": "Synthetic tensor dry-run verification; not trained PlantVillage evaluation.",
            **metrics,
        }
        saved_path = save_metrics_report(report, out_path)
        logger.info(
            "Dry-run evaluation (synthetic torch) completed | cpu_mean_ms=%.3f | saved=%s",
            latency["mean_ms"],
            saved_path.as_posix(),
        )
        return report

    ckpt_file = Path(resolved_checkpoint)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {resolved_checkpoint}")

    split_ratios = (
        float(dataset_cfg["train_ratio"]),
        float(dataset_cfg["val_ratio"]),
        float(dataset_cfg["test_ratio"]),
    )
    _, _, test_loader, classes = build_dataloaders(
        data_dir=str(dataset_cfg["raw_dir"]),
        batch_size=int(dataloader_cfg["batch_size"]),
        img_size=img_size,
        num_workers=int(dataloader_cfg["num_workers"]),
        seed=seed,
        split_ratios=split_ratios,
        splits_dir=str(dataset_cfg["splits_dir"]),
        save_splits=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_file, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

    model = build_model(
        arch=arch,
        num_classes=len(classes),
        dropout=float(model_cfg["dropout"]),
        pretrained=False,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    y_true_list: list[int] = []
    y_pred_list: list[int] = []
    with torch.inference_mode():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred_list.extend(preds)
            y_true_list.extend(labels.tolist())

    metrics = compute_classification_metrics(y_true_list, y_pred_list, class_names=classes)
    latency = benchmark_cpu_latency(
        model, torch, img_size=img_size, num_runs=latency_runs, warmup_runs=10
    )

    report = {
        "mode": "full_evaluation",
        "is_synthetic_dry_run": False,
        "torch_available": True,
        "arch": arch,
        "checkpoint": ckpt_file.as_posix(),
        "acceptance_target_top1": 0.88,
        "meets_acceptance_target": metrics["top1_accuracy"] >= 0.88,
        "cpu_latency_ms": latency,
        **metrics,
    }
    saved_path = save_metrics_report(report, out_path)
    logger.info(
        "Evaluation complete | arch=%s | top1=%.4f | macro_f1=%.4f | cpu_mean_ms=%.3f | saved=%s",
        arch,
        report["top1_accuracy"],
        report["macro_f1"],
        latency["mean_ms"],
        saved_path.as_posix(),
    )
    return report


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    config = load_config(args.config)
    run_evaluation(
        config,
        checkpoint_path=args.checkpoint,
        arch_override=args.arch,
        out_path=args.out,
        latency_runs=args.latency_runs,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
