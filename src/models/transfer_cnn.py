"""Transfer learning CNN architectures for AgroMind crop disease detection."""

from torch import nn
from torchvision import models

SUPPORTED_ARCHS: tuple[str, ...] = ("efficientnet_b0", "resnet18")


def _normalize_arch(arch: str) -> str:
    """Normalize and validate supported model architecture names."""
    normalized = arch.strip().lower()
    if normalized not in SUPPORTED_ARCHS:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Expected one of: {', '.join(SUPPORTED_ARCHS)}."
        )
    return normalized


def _get_classifier_head(model: nn.Module, arch: str) -> nn.Module:
    """Return the classifier head module for the specified architecture."""
    normalized = _normalize_arch(arch)
    if normalized == "efficientnet_b0":
        return model.classifier
    return model.fc


def build_model(
    arch: str = "efficientnet_b0",
    num_classes: int = 38,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    """Build a torchvision CNN with a custom Dropout + Linear classification head.

    Args:
        arch: Model architecture name (``"efficientnet_b0"`` or ``"resnet18"``).
        num_classes: Number of target disease classes (38 for PlantVillage).
        dropout: Dropout probability before the final linear classifier layer.
        pretrained: Whether to load ImageNet pretrained backbone weights.

    Returns:
        Configured PyTorch ``nn.Module`` ready for training or inference.

    Raises:
        ValueError: If ``arch`` is not supported or ``num_classes <= 0``.
    """
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

    normalized = _normalize_arch(arch)

    if normalized == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """Freeze or unfreeze backbone layers while keeping the classifier head trainable.

    Used to toggle between Phase 1 (head warmup with frozen backbone) and
    Phase 2 (full network fine-tuning).

    Args:
        model: Model created by ``build_model``.
        arch: Architecture name (``"efficientnet_b0"`` or ``"resnet18"``).
        trainable: If ``False``, freezes backbone parameters; if ``True``, unfreezes all.
    """
    head = _get_classifier_head(model, arch)

    for param in model.parameters():
        param.requires_grad = trainable

    # Always keep the classification head trainable across both training phases.
    for param in head.parameters():
        param.requires_grad = True
