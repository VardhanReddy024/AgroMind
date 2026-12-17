"""Evaluation entrypoint skeleton for AgroMind crop disease CNN models."""

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agromind.eval")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model evaluation and latency benchmarking."""
    parser = argparse.ArgumentParser(
        description="Evaluate AgroMind PlantVillage CNN classifier (Week 1 skeleton)."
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
        help="Path to trained PyTorch model checkpoint (.pt / .pth).",
    )
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=["efficientnet_b0", "resnet18"],
        help="Optional backbone architecture override (defaults to config model.primary_arch).",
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


def run_evaluation(
    config: dict[str, Any],
    checkpoint_path: Optional[str] = None,
    arch_override: Optional[str] = None,
) -> None:
    """Execute the evaluation pipeline skeleton from loaded YAML configuration."""
    dataset_cfg = config["dataset"]
    model_cfg = config["model"]

    arch = arch_override or str(model_cfg["primary_arch"])
    num_classes = int(dataset_cfg["num_classes"])

    logger.info(
        "Evaluation config loaded | arch=%s | num_classes=%d | checkpoint=%s | target_top1>=0.88",
        arch,
        num_classes,
        checkpoint_path or "<not_provided>",
    )

    # TODO: Week 2 - Build test_loader via src.data.pipeline.build_dataloaders(...) with identical seed.
    # TODO: Week 3 - Instantiate model via src.models.transfer_cnn.build_model(arch=arch, pretrained=False)
    #       and load weights from checkpoint_path in eval mode.
    # TODO: Week 3 - Compute Top-1 Test Accuracy (acceptance >= 88%), Macro-F1, and per-class Precision/Recall.
    # TODO: Week 3 - Generate 38-class confusion matrix heatmap and export error analysis summary.
    # TODO: Week 3 - Run CPU single-image inference latency benchmark (warmup + timed ms/image).
    logger.info("Week 1 evaluation skeleton ready. Implement Week 2/3 evaluation TODOs next.")


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    config = load_config(args.config)
    run_evaluation(config, checkpoint_path=args.checkpoint, arch_override=args.arch)


if __name__ == "__main__":
    main()
