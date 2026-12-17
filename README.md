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
│   └── research_review.md
├── notebooks/
│   └── 01_eda_plantvillage.ipynb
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

# 3. Verify module syntax and smoke tests
python -m py_compile src/data/pipeline.py src/models/transfer_cnn.py src/advisory/rule_engine.py src/api/main.py src/train.py src/eval.py tests/test_pipeline.py
pytest -v

# 4. Run local FastAPI skeleton server
uvicorn src.api.main:app --reload --port 8000
```

---

## 12-Week / 5-Milestone Delivery Tracker

| Milestone | Weeks | Scope | Status |
| :--- | :--- | :--- | :--- |
| **M1: Research & Skeleton** | Week 1 | Literature review (`docs/research_review.md`), architecture, config, data/model/advisory/API/test skeletons | **Completed** |
| **M2: EDA & Baseline** | Weeks 2–3 | PlantVillage EDA + leakage audit, ResNet-18 baseline training & validation | Pending |
| **M3: Primary Model & Tuning** | Weeks 4–6 | EfficientNet-B0 two-phase transfer learning, Macro-F1 early stopping, >= 88% Top-1 check | Pending |
| **M4: Evaluation & Advisory** | Weeks 7–9 | 38-class confusion matrix, Grad-CAM audit, CPU latency benchmark, full CSV advisory rules | Pending |
| **M5: API Integration & Handoff** | Weeks 10–12 | Wire trained checkpoint into FastAPI `/predict`, end-to-end integration tests, local deployment docs | Pending |
