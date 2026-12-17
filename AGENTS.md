# AGENTS.md — AgroMind Crop Disease Detection Project Rules

These rules apply across the entire repository for all contributors and AI coding agents.

## Environment & Language
- **Python 3.11 strictly**: Do not use Python 3.12+ syntax or standard library features (e.g., `type` statement aliases, `batched` from `itertools`, etc.). Use standard Python 3.11 typing (`tuple[...]`, `list[...]`, `dict[...]`, `Optional[...]`, `Union[...]`).
- **ML Stack**: PyTorch + `torchvision` (ImageNet transfer learning), `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`.
- **Backend Stack**: FastAPI + `uvicorn` with Pydantic response schemas (`pydantic` v2 compatible).

## Architecture & Modeling Standards
- **Primary Model**: `efficientnet_b0` (EfficientNet-B0 with ImageNet pretrained weights).
- **Baseline Comparison Model**: `resnet18` (ResNet-18 with ImageNet pretrained weights).
- **Acceptance Target**: **>= 88% Top-1 Test Accuracy** on the PlantVillage dataset (38 classes), plus Macro-F1, per-class precision/recall, confusion matrix, and CPU inference latency metrics.
- **Data Integrity**: Always use stratified 70/15/15 train/val/test splits (`seed=42`) and ensure validation/test subsets never inherit training data augmentations.

## Repository Hygiene & Security
- **Never commit raw datasets or checkpoints**: Keep `data/raw/*` (except `.gitkeep`), `*.pt`, `*.pth`, and `*.onnx` ignored via `.gitignore`.
- **Modular Code**: Place all application, data, model, advisory, training, and evaluation logic under `src/` with explicit Python type hints and clear docstrings.
- **Testing**: Keep unit and smoke tests under `tests/` and validate syntax/imports after every change.
