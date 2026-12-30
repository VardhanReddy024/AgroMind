# AgroMind — Crop Disease Detection & Treatment Advisory

**Client:** AgroMind AgriTech (Hyderabad — seed-funded AgriTech serving 50,000 farmers)  
**Dataset:** PlantVillage (38 crop-disease classes, 54,000+ leaf images)  
**Models:** EfficientNet-B0 (Primary) vs. ResNet-18 (Baseline) via ImageNet transfer learning  

## Acceptance Criteria
- **Model Quality:** **>= 88% Top-1 Accuracy** on the held-out PlantVillage test split.
- **Inference API:** Local **FastAPI** service (`POST /predict`) accepting a leaf image upload and returning structured JSON (`crop`, `disease`, `confidence`, `severity_risk`, `treatment_advisory`, `needs_expert_review`).
- **Agronomic Rule Engine:** Deterministic mapping from predicted class and confidence score to farmer-actionable treatment guidance (with `< 0.60` confidence flagged for expert review).
- **Local Deployment:** Reproducible Python 3.11 + `uvicorn` local serving stack.

---

## System Architecture

```mermaid
flowchart LR
    A["Leaf Photo"] --> B["FastAPI /predict"]
    B --> C["Preprocessing (224x224)"]
    C --> D["EfficientNet-B0"]
    D --> E["Rule Engine"]
    E --> F["JSON Advisory"]
```

---

## Evaluation Metrics Plan

| Metric | Target / Purpose | Notes |
| :--- | :--- | :--- |
| **Top-1 Accuracy** | **>= 88%** (Acceptance Gate) | Primary test-set benchmark comparing EfficientNet-B0 vs. ResNet-18 |
| **Macro-F1 Score** | Balanced per-class quality | Prevents majority-class bias across all 38 PlantVillage classes |
| **Per-Class Precision / Recall** | Disease-level reliability | Flags high-risk blight/rot misclassifications |
| **Confusion Matrix (38x38)** | Error pattern diagnostics | Identifies visually similar intra-crop disease confusion |
| **CPU Inference Latency** | **ms / image** | Single-leaf CPU latency benchmark for local edge/FastAPI serving |

---

## Configuration Reference (`configs/train_config.yaml`)

All pipeline, training, and serving defaults are centralized in [train_config.yaml](configs/train_config.yaml):

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `dataset` | `name` | `plantvillage` | Dataset identifier used in logging and experiment tracking |
| `dataset` | `num_classes` | `38` | Number of target crop-disease/healthy classes |
| `dataset` | `img_size` | `224` | Square height/width (`224x224`) for CNN preprocessing |
| `dataset` | `raw_dir` | `data/raw` | Local directory containing class-subdivided raw leaf images |
| `dataset` | `splits_dir` | `data/splits` | Output directory for saved split indices/manifests |
| `dataset` | `train_ratio` | `0.70` | Stratified training split fraction |
| `dataset` | `val_ratio` | `0.15` | Stratified validation split fraction |
| `dataset` | `test_ratio` | `0.15` | Stratified test split fraction |
| `dataset` | `seed` | `42` | Random seed ensuring deterministic splits and DataLoader shuffling |
| `dataloader` | `batch_size` | `32` | Mini-batch size for train/val/test DataLoaders |
| `dataloader` | `num_workers` | `2` | Worker processes for PyTorch image loading |
| `model` | `primary_arch` | `efficientnet_b0` | Primary CNN backbone architecture |
| `model` | `baseline_arch` | `resnet18` | Baseline CNN backbone architecture for controlled comparison |
| `model` | `dropout` | `0.3` | Dropout probability in the custom classification head |
| `model` | `pretrained` | `true` | Whether to initialize backbones with ImageNet-1K pretrained weights |
| `training` | `epochs_head` | `5` | Phase 1 epochs with frozen backbone (classifier head warmup) |
| `training` | `epochs_finetune` | `10` | Phase 2 epochs with unfrozen backbone (full fine-tuning) |
| `training` | `lr_head` | `1.0e-3` | Phase 1 AdamW learning rate |
| `training` | `lr_finetune` | `1.0e-4` | Phase 2 AdamW learning rate |
| `training` | `weight_decay` | `1.0e-4` | AdamW L2 weight decay coefficient |
| `training` | `early_stopping_patience` | `4` | Epochs without validation metric improvement before stopping |
| `serving` | `confidence_threshold` | `0.60` | Minimum confidence before `needs_expert_review` is set to `true` |
| `serving` | `advisory_csv` | `data/provided/agrimind_crop_disease_data.csv` | Path to curated CSV treatment rules (falls back to built-in rules if missing) |

---

## Repository Structure

```text
AgroMind/
├── AGENTS.md
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── train_config.yaml
├── data/
│   ├── provided/
│   │   └── .gitkeep
│   ├── raw/
│   │   └── .gitkeep
│   └── splits/
│       └── .gitkeep
├── docs/
│   ├── research_review.md
│   ├── week2_problem_and_data.md
│   └── week3_baseline_report.md
├── notebooks/
│   └── 01_eda_plantvillage.ipynb
├── reports/
│   └── baseline_metrics.json
├── src/
│   ├── __init__.py
│   ├── train.py
│   ├── eval.py
│   ├── advisory/
│   │   ├── __init__.py
│   │   └── rule_engine.py
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── eda_stats.py
│   │   └── pipeline.py
│   └── models/
│       ├── __init__.py
│       └── transfer_cnn.py
└── tests/
    └── test_pipeline.py
```

---

## Quickstart Setup (Python 3.11)

```powershell
# 1. Create and activate a Python 3.11 virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install project dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify module syntax, dry-run training/eval, and smoke tests
python -m py_compile src/data/eda_stats.py src/data/pipeline.py src/models/transfer_cnn.py src/advisory/rule_engine.py src/api/main.py src/train.py src/eval.py tests/test_pipeline.py
python src/train.py --config configs/train_config.yaml --dry-run
python src/eval.py --config configs/train_config.yaml --dry-run
pytest -v

# 4. Run local FastAPI skeleton server
uvicorn src.api.main:app --reload --port 8000
```

---

## 12-Week / 5-Milestone Delivery Tracker

| Milestone | Weeks | Scope | Status |
| :--- | :--- | :--- | :--- |
| **M1: Research & Skeleton** | Week 1 | Literature review ([research_review.md](docs/research_review.md)), architecture, config, data/model/advisory/API/test skeletons | **Approved** |
| **M2: Problem Definition & Data Understanding** | Week 2 | Multi-class framing, acceptance criteria plan, class-balance & risk analysis ([week2_problem_and_data.md](docs/week2_problem_and_data.md)), config docs, FastAPI edge-case tests | **Approved (70/100)** |
| **M3: Data Pipeline & Baseline Model** | Week 3 | EDA ingestion script (`eda_stats.py`), stratified split manifests, two-phase `train.py`/`eval.py` with `--dry-run`, baseline report ([week3_baseline_report.md](docs/week3_baseline_report.md)), synthetic ingestion tests | **Completed** |
| **M4: Primary Model & Evaluation** | Weeks 4–8 | Colab/GPU ResNet-18 vs. EfficientNet-B0 training, >= 88% Top-1 gate, 38-class confusion matrix, CPU latency benchmark | Pending |
| **M5: API Integration & Handoff** | Weeks 9–12 | Full CSV advisory rules, wire trained checkpoint into FastAPI `/predict`, end-to-end integration tests, local deployment docs | Pending |
