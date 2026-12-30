# AgroMind — Week 4: Model Refinement, Validation & Acceptance Report

**Client:** AgroMind AgriTech (Hyderabad — seed-funded AgriTech serving 50,000 farmers)  
**Target Milestone:** Validate readiness against **>= 88% Top-1 Test Accuracy** on PlantVillage (38 classes), Macro-F1 >= 0.85, CPU inference latency < 250 ms/image, and FastAPI `/predict` contract compliance.

---

## 1. Metric Comparison Table (Baseline vs. Tuned Primary vs. Acceptance Threshold)

> **Environment Transparency Note:** Because PyTorch (`torch`/`torchvision`) and the 54,306-image PlantVillage archive are excluded from this lightweight local CPU environment (per `AGENTS.md` repository rules), **full PlantVillage GPU numbers below are target/expected benchmark ranges** ready for execution via [notebooks/02_train_and_validate_colab.ipynb](../notebooks/02_train_and_validate_colab.ipynb), while **local validation metrics** are directly observed from `src/eval.py --dry-run` and `src/validate_acceptance.py` on `reports/baseline_metrics.json`.

| Metric | Acceptance Threshold | Local Observed (`dry_run_no_torch`) | ResNet-18 Phase 1 Baseline *(Target GPU Range)* | EfficientNet-B0 Phase 2 Primary *(Target GPU Range)* | Automated Gate / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Top-1 Test Accuracy** | **>= 88.0%** (`0.88`) | `75.00%` (`0.7500`, synthetic) — `FAIL` | `~82%–89%` | **`~96%–99%`** | `src/validate_acceptance.py` (`--strict`) |
| **Macro-F1 Score** | **>= 0.85** | `0.7079` (synthetic) — `FAIL` | `~0.79–0.86` | **`~0.95–0.98`** | `src/eval.py` + `src/validate_acceptance.py` |
| **Macro Precision** | Track per class | `0.7061` (synthetic) | `~0.80–0.87` | **`~0.95–0.98`** | `src/eval.py` (`per_class`) |
| **Macro Recall** | Track minority classes | `0.7500` (synthetic) | `~0.79–0.86` | **`~0.95–0.98`** | `src/eval.py` (`per_class`) |
| **CPU Inference Latency (mean)** | **< 250 ms/image** | `Not measured` (`torch` absent) — `FAIL` | `~35–65 ms/image` | **`~20–45 ms/image`** | `benchmark_cpu_latency` (`src/eval.py`) |
| **FastAPI `/predict` Contract** | **HTTP 200 + 6 JSON keys** | **`HTTP 200 (6/6 keys)` — `PASS`** | `HTTP 200` (`6/6 keys`) | **`HTTP 200 (6/6 keys)`** | `verify_fastapi_contract()` + `pytest` |

### Key Architectural & Hyperparameter Refinements (Week 3 -> Week 4)
1. **Automated Acceptance Gate (`src/validate_acceptance.py`):** Evaluates every metrics JSON against `Top-1 >= 0.88`, `Macro-F1 >= 0.85`, `CPU Latency < 250 ms/image`, and live FastAPI `/predict` contract compliance, outputting `reports/acceptance_check.json` and supporting `--strict` CI gating.
2. **Expanded Treatment Advisory Lookup (`src/advisory/rule_engine.py`):** Added recognition for `data/provided/p106_treatment_advisory.csv` alongside `data/provided/agrimind_crop_disease_data.csv` with defensive column mapping and built-in fallback rules.
3. **End-to-End Colab GPU Execution (`notebooks/02_train_and_validate_colab.ipynb`):** Packages dataset inspection, two-phase ResNet-18 baseline vs. EfficientNet-B0 training, test evaluation, and `--strict` acceptance checks in a single reproducible GPU notebook.

---

## 2. Error Analysis & Misclassification Patterns

### 2.1 Confusion Matrix Inspection Workflow
`src/eval.py` exports the full `38 x 38` confusion matrix and per-class precision/recall/F1 to `reports/*.json`. `src/validate_acceptance.py` (`extract_top_misclassifications`) scans off-diagonal cells `cm[true_idx][pred_idx] > 0` and ranks the highest-frequency error pairs so agronomists and ML engineers can target specific failure modes before deployment.

*Observed Local Dry-Run Note:* On the synthetic 38-class dry-run report (`reports/baseline_metrics.json`), `extract_top_misclassifications` extracted the top 10 off-diagonal synthetic confusion pairs (count `1` each across `Class_02 -> Class_20`, `Class_03 -> Class_37`, etc.), confirming end-to-end confusion-pair ranking in `reports/acceptance_check.json`.

### 2.2 Known PlantVillage Misclassification Patterns & Mitigations

| Failure Mode / Confused Pair | Visual Root Cause | Mitigation Applied in AgroMind |
| :--- | :--- | :--- |
| **`Tomato___Early_blight` vs. `Tomato___Late_blight`** | Both show dark brown necrotic foliar lesions; early concentric target rings can blur at lower image resolution or dim lighting. | `RandomResizedCrop(224, scale=(0.8, 1.0))` + Phase 2 full fine-tuning (`lr=1e-4`) lets EfficientNet-B0 MBConv layers sharpen fine lesion-edge features. |
| **`Tomato___Septoria_leaf_spot` vs. `Tomato___Target_spot` / `Tomato___Bacterial_spot`** | Small circular speckled spots with dark borders look similar across bacterial vs. fungal pathogens. | `ColorJitter(0.2, 0.2, 0.2)` + `RandomRotation(15)` reduces sensitivity to hue shifts; `Macro-F1` early stopping penalizes intra-crop confusion. |
| **`Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` vs. `Northern_Leaf_Blight`** | Elongated tan/gray lesions differ mainly by margin geometry and lesion length. | `224x224` compound-scaled receptive fields in `EfficientNet-B0` preserve aspect context; stratified splits ensure balanced validation representation. |
| **Background & Illumination Shift (Shadows / Warm Sunlight)** | Studio gray/black backdrops vs. bright outdoor leaves shift RGB channel distributions. | ImageNet normalization + `ColorJitter` during training; predictions with `confidence < 0.60` trigger `needs_expert_review=True` and a clear retake prompt. |

---

## 3. Limitations & Production Risks

1. **Controlled PlantVillage Backgrounds vs. Real-Field Photos:** PlantVillage images were captured in laboratory conditions on uniform backgrounds. Uncropped smartphone photos with soil, fingers, weeds, or overlapping foliage may cause accuracy degradation outside controlled splits; field-photo fine-tuning and crop/leaf segmentation remain important post-MVP upgrades.
2. **Single-Leaf Framing Assumption:** The `224x224` classifier assumes one dominant symptomatic leaf per photo. Whole-canopy or multi-plant wide shots dilute lesion pixels and reduce softmax confidence.
3. **Class Imbalance (~36:1 Ratio):** PlantVillage ranges from ~5,507 images (`Orange___Haunglongbing`) down to ~152 images (`Potato___healthy`). Even with stratified `70/15/15` splits and `Macro-F1` monitoring, rare classes have smaller test support (~23 test images) and wider confidence intervals.
4. **Chemical Advisory Versioning & Local Compliance:** Pesticide/fungicide guidance in `data/provided/agrimind_crop_disease_data.csv` and `data/provided/p106_treatment_advisory.csv` must stay decoupled from model weights and receive periodic review from licensed Telangana/Andhra Pradesh agronomists.
5. **Local Week 4 Mock Inference Hook:** `src/api/main.py` retains `# TODO: Week 3 - wire trained model checkpoint` until the Colab-trained `models/best_efficientnet_b0.pt` checkpoint is exported and mounted in Week 5+ API integration.

---

## 4. Self-Review & Acceptance Proof Checklist

| # | AgroMind Acceptance Requirement | Proof Artifact / Automated Check | Expected / Observed Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Top-1 Test Accuracy >= 88%** | `src/eval.py` + `src/validate_acceptance.py --strict` | Threshold `>= 0.88` enforced programmatically; dry-run synthetic `0.7500` flagged `FAIL`, Colab notebook ready for GPU verification | Gate implemented; GPU run pending |
| **2** | **Macro-F1 >= 0.85 & Confusion Error Analysis** | `src/eval.py` (`compute_classification_metrics`) + `src/validate_acceptance.py` (`extract_top_misclassifications`) | Extracts `macro_f1`, `per_class`, `38x38` confusion matrix, and top-10 off-diagonal error pairs into `reports/acceptance_check.json` | **Verified locally** (unit tests + dry-run JSON) |
| **3** | **CPU Inference Latency < 250 ms/image** | `src/eval.py` (`benchmark_cpu_latency`) + `src/validate_acceptance.py` | Measures `mean_ms`, `p50_ms`, `p95_ms` over 50 CPU passes; fails strict gate when unmeasured or `>= 250 ms` | Gate implemented; checkpoint run pending |
| **4** | **FastAPI `/predict` & `/health` JSON Contract** | `src/api/main.py` + `verify_fastapi_contract()` + `tests/test_pipeline.py` | `POST /predict` returns HTTP `200` with all 6 Pydantic keys; rejects invalid/empty/corrupt uploads with HTTP `400` | **Verified locally** (`PASS` in `acceptance_check.json` & `pytest`) |
| **5** | **Deterministic Rule Engine & Safe Review Flag** | `src/advisory/rule_engine.py` + `tests/test_pipeline.py` | Loads `agrimind_crop_disease_data.csv` & `p106_treatment_advisory.csv`; sets `needs_expert_review=True` below `0.60` | **Verified locally** (`pytest` passing) |
| **6** | **Data Pipeline Integrity & Zero Leakage** | `src/data/eda_stats.py`, `src/data/pipeline.py` (`save_splits=True`), `tests/test_pipeline.py` | Stratified `70/15/15` splits (`seed=42`), isolated eval transforms, corrupt image detection | **Verified locally** (`pytest` passing) |
