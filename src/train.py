"""Training entrypoint skeleton for AgroMind crop disease CNN models."""

import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("agromind.train")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model training."""
    parser = argparse.ArgumentParser(
        description="Train AgroMind PlantVillage CNN classifier (Week 1 skeleton)."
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


def run_training(config: dict[str, Any], arch_override: Optional[str] = None) -> None:
    """Execute the training pipeline skeleton from loaded YAML configuration."""
    dataset_cfg = config["dataset"]
    dataloader_cfg = config["dataloader"]
    model_cfg = config["model"]
    training_cfg = config["training"]

    arch = arch_override or str(model_cfg["primary_arch"])
    num_classes = int(dataset_cfg["num_classes"])
    img_size = int(dataset_cfg["img_size"])
    seed = int(dataset_cfg["seed"])

    logger.info("Loaded config for dataset=%s (%d classes, %dx%d)", dataset_cfg["name"], num_classes, img_size, img_size)
    logger.info(
        "Model=%s | batch_size=%d | epochs_head=%d | epochs_finetune=%d | lr_head=%s | lr_finetune=%s | patience=%d | seed=%d",
        arch,
        int(dataloader_cfg["batch_size"]),
        int(training_cfg["epochs_head"]),
        int(training_cfg["epochs_finetune"]),
        float(training_cfg["lr_head"]),
        float(training_cfg["lr_finetune"]),
        int(training_cfg["early_stopping_patience"]),
        seed,
    )

    # TODO: Week 2 - Set deterministic random seeds (random, numpy, torch) and select device (cuda/cpu).
    # TODO: Week 2 - Build stratified 70/15/15 DataLoaders via src.data.pipeline.build_dataloaders(...).
    # TODO: Week 2 - Build CNN model via src.models.transfer_cnn.build_model(arch=arch, num_classes=num_classes, ...).
    # TODO: Week 2 - Phase 1 Head Warmup:
    #       Call set_backbone_trainable(model, arch, trainable=False), optimize with AdamW(lr=lr_head)
    #       and CrossEntropyLoss for training.epochs_head epochs.
    # TODO: Week 3 - Phase 2 Full Fine-Tuning:
    #       Call set_backbone_trainable(model, arch, trainable=True), fine-tune with AdamW(lr=lr_finetune,
    #       weight_decay=weight_decay) for training.epochs_finetune epochs.
    # TODO: Week 3 - Track validation Top-1 accuracy and Macro-F1 per epoch; apply early stopping
    #       (patience=early_stopping_patience) and save best checkpoint (*.pt).
    # TODO: Week 3 - Log parameters, epoch metrics, and best checkpoint artifact to MLflow.
    logger.info("Week 1 training skeleton ready. Implement Week 2/3 training loop TODOs next.")


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    config = load_config(args.config)
    run_training(config, arch_override=args.arch)


if __name__ == "__main__":
    main()
