# AgroMind — Week 2: Problem Definition & Data Understanding

**Client:** AgroMind AgriTech (Hyderabad — seed-funded AgriTech serving 50,000 farmers)  
**Scope:** End-to-end crop leaf disease identification and deterministic treatment advisory  
**Acceptance Target:** >= 88% Top-1 Test Accuracy on PlantVillage (38 classes), local FastAPI JSON serving, rule-based treatment advisory

---

## 1. Problem Framing & ML Task Type

AgroMind's core vision task is **multi-class supervised image classification** over **38 mutually exclusive crop-disease and healthy leaf classes** from the PlantVillage dataset, paired downstream with a **deterministic rule-based treatment advisory engine**.

- **Why Multi-Class Supervised Classification (and NOT Regression or Clustering):**
  - **Not Regression:** Each input leaf image maps to a discrete, unordered categorical diagnosis (`Crop___Disease`, e.g., `Tomato___Late_blight` vs. `Tomato___Early_blight`), not a continuous numerical quantity. Although the CNN outputs calibrated softmax probabilities (`confidence` in `[0.0, 1.0]`), optimization minimizes multi-class **Cross-Entropy Loss** over discrete class labels rather than continuous error (MSE/MAE).
  - **Not Unsupervised Clustering:** PlantVillage provides verified ground-truth `Crop___Disease` labels for every training image, and AgroMind's clinical/agronomic requirement demands high-precision disease identification (**>= 88% Top-1 accuracy**) tied directly to specific fungicide/management recommendations. Unsupervised clustering cannot guarantee exact crop-disease label alignment or enforce safety thresholds against misdiagnosis.

---

## 2. Approach Note (Acceptance Criteria Mapping)

| # | Acceptance Criterion | Concrete Engineering Plan | Target Module / Artifact |
| :--- | :--- | :--- | :--- |
| **1** | **>= 88% Top-1 Test Accuracy** | Stratified `70/15/15` split (`seed=42`) with strict train-only augmentations (`RandomResizedCrop`, horizontal flip, ±15° rotation, `ColorJitter`) and isolated `224x224` ImageNet-normalized eval transforms. Train **ResNet-18** baseline and **EfficientNet-B0** primary via two-phase transfer learning (Phase 1 frozen backbone warmup `epochs_head=5`, `lr=1e-3`; Phase 2 full fine-tuning `epochs_finetune=10`, `lr=1e-4`, AdamW, early stopping `patience=4`). Gate promotion on Top-1 Accuracy >= 88%, Macro-F1, and 38x38 confusion matrix diagnostics. | `src/data/pipeline.py`, `src/models/transfer_cnn.py`, `src/train.py`, `src/eval.py` |
| **2** | **FastAPI Image Upload -> Structured JSON** | Expose `POST /predict` accepting `multipart/form-data` image uploads (`UploadFile`). Validate MIME content type (`image/*`), reject empty or corrupt payloads with HTTP `400`, decode to RGB with Pillow, resize/normalize to `224x224`, run CNN inference, and serialize outputs with Pydantic v2 `PredictionResponse` (`crop`, `disease`, `confidence`, `severity_risk`, `treatment_advisory`, `needs_expert_review`). Expose `GET /health` for readiness checks. | `src/api/main.py`, `tests/test_pipeline.py` |
| **3** | **Deterministic Rule-Based Advisory** | Map predicted `Crop___Disease` class and confidence score through `TreatmentRuleEngine`. Load curated agronomic rules from `data/provided/agrimind_crop_disease_data.csv` with defensive column mapping and built-in fallback rules. Automatically flag predictions with `confidence < 0.60` (`needs_expert_review=True`) with safe photo-retake and agronomist-escalation wording. | `src/advisory/rule_engine.py` |
| **4** | **Deployed Locally** | Pin minimal, compatible Python 3.11 dependencies (`requirements.txt`), externalize all hyperparameters (`configs/train_config.yaml`), serve locally via `uvicorn src.api.main:app`, benchmark single-image CPU inference latency (ms/image), and verify end-to-end health/predict edge cases via `pytest`. | `requirements.txt`, `configs/train_config.yaml`, `README.md` |

---

## 3. Feature Types & Data Understanding

### 3.1 Primary Visual Input & Supervised Target

| Component | Representation / Shape | Preprocessing / Schema Details |
| :--- | :--- | :--- |
| **Raw Input Image** | RGB leaf photograph (`H x W x 3`, `uint8`, JPEG/PNG) | PlantVillage color images are typically `256 x 256`; farmer smartphone uploads vary in resolution and lighting. Decoded to RGB via Pillow (`Image.convert("RGB")`). |
| **Model Input Tensor** | `torch.FloatTensor` of shape `(B, 3, 224, 224)` | **Train**: `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip()`, `RandomRotation(15)`, `ColorJitter(0.2, 0.2, 0.2)`, `ToTensor()`, ImageNet `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`.<br>**Val / Test / Serving**: deterministic `Resize((224, 224))`, `ToTensor()`, ImageNet `Normalize(...)`. |
| **Target Label (`y`)** | Categorical integer `0..37` | Sorted folder names from `torchvision.datasets.ImageFolder` formatted as `Crop___Disease` (e.g., `Tomato___Late_blight`, `Apple___Apple_scab`, `Potato___healthy`). |

### 3.2 Tabular & JSON Provided Assets (`data/provided/`)

**Current Workspace Inspection:** Listing `data/provided/` shows only `.gitkeep` at Week 2; the client tabular/JSON files have not yet been dropped into the repository. Below is the expected schema and integration plan once provided:

1. **`agrimind_crop_disease_data.csv`** *(Expected Primary Advisory Table)*
   - **Expected Columns:** `class_name` (or `crop` + `disease` pair), `severity_risk` (`Low` / `Medium` / `High`), `treatment_advisory` (recommended chemical/organic intervention, dosage guidance, preventive cultural practices), plus optional regional metadata (`crop_stage`, `active_ingredient`, `wait_days`).
   - **Current Integration:** `TreatmentRuleEngine._load_csv_rules()` already inspects `configs/train_config.yaml` (`serving.advisory_csv`) and maps common column-name variants defensively, falling back to `FALLBACK_ADVISORY_RULES` when absent.
2. **`agrimind_market_prices.csv`** *(Expected Economic Context Table)*
   - **Expected Columns:** `crop`, `market` / `mandi` (e.g., Hyderabad / Telangana regional hubs), `variety`, `unit` (e.g., `INR/quintal`), `modal_price`, `min_price`, `max_price`, `price_date`.
   - **Planned Role:** Post-MVP advisory enrichment (contextualizing potential yield-loss value vs. spray cost for farmers); not consumed by the CNN classifier.
3. **`agrimind_test_cases.json`** *(Expected QA / Validation Suite)*
   - **Expected Schema:** List of test-case objects containing `case_id`, `image_path` (or `sample_class`), `expected_crop`, `expected_disease`, `expected_severity_risk`, and optional `min_confidence` / `expected_needs_expert_review`.
   - **Planned Role:** Automated regression checks against `/predict` and `TreatmentRuleEngine` during Week 4–6 verification.

---

## 4. Class Balance Analysis (PlantVillage 38-Class Benchmark)

Per Mohanty et al. (2016) and the standard PlantVillage color dataset (**~54,306 leaf images across 14 crop species, 26 diseases, and 12 healthy classes**), the class distribution is **substantially imbalanced** (~36:1 max-to-min ratio):

- **Majority Classes (Largest Representation):**
  - `Orange___Haunglongbing_(Citrus_greening)`: ~5,507 images (~10.1% of dataset)
  - `Tomato___Tomato_Yellow_Leaf_Curl_Virus`: ~5,357 images (~9.9%)
  - `Soybean___healthy`: ~5,090 images (~9.4%)
- **Mid-Range Classes:** Typical tomato/grape/corn/apple foliar categories contain ~1,000–2,100 images each (e.g., `Tomato___Late_blight` ~1,909; `Potato___Late_blight` ~1,000; `Tomato___Early_blight` ~1,000).
- **Minority Classes (Smallest Representation):**
  - `Potato___healthy`: ~152 images (~0.28%)
  - `Apple___Cedar_apple_rust`: ~275 images (~0.51%)
  - `Peach___healthy`: ~360 images (~0.66%)
  - `Strawberry___healthy`: ~456 images (~0.84%)

### Why This Matters & Mitigation Strategy

Because the three largest classes account for nearly ~30% of all samples, optimizing or gating purely on overall Top-1 accuracy risks hiding poor recall on minority classes such as `Potato___healthy` (~23 test images in a 15% split) or `Apple___Cedar_apple_rust`.

1. **Stratified 70/15/15 Splitting (`seed=42`):** Enforced in `src/data/pipeline.py` via `sklearn.model_selection.train_test_split(..., stratify=targets)` so every minority class maintains exact representation across train/val/test subsets.
2. **Macro-F1 Tracking & Early Stopping:** Evaluate **Macro-F1** alongside Top-1 accuracy per epoch so minority-class regressions directly surface during model selection and patience (`early_stopping_patience=4`).
3. **Class-Weighted Loss / Oversampling Ablation:** Compare unweighted `CrossEntropyLoss` against inverse-frequency (or square-root-smoothed) class weights computed strictly on the training fold during Week 3–4 experiments; verify on the held-out test set that minority recall improves without degrading Top-1 accuracy below the **>= 88%** gate.

---

## 5. Candidate Modelling Approaches

| Criterion | 1. EfficientNet-B0 (Primary) | 2. ResNet-18 (Baseline) | 3. MobileNetV3-Small / Custom Shallow CNN |
| :--- | :--- | :--- | :--- |
| **Architecture Principle** | Compound scaling of depth, width, and resolution (`224x224`) with MBConv + Squeeze-and-Excitation blocks | 18-layer residual CNN with skip connections (`3x3` conv blocks) | MobileNetV3: NAS + hard-swish + depthwise separable convs; Custom CNN: 4–6 conv blocks trained from scratch |
| **Pretrained Weights** | ImageNet-1K (`EfficientNet_B0_Weights.DEFAULT`) | ImageNet-1K (`ResNet18_Weights.DEFAULT`) | MobileNetV3: ImageNet-1K; Custom CNN: Random init (no transfer) |
| **Parameter Count** | **~5.3M** total (~4.0M backbone + linear head) | **~11.7M** total | MobileNetV3-Small: **~2.5M**; Custom CNN: ~0.5M–2.0M |
| **CPU Inference Speed** | Fast (~0.39B FLOPs; well-suited for local FastAPI CPU serving) | Fast (~1.8B FLOPs; ~2x heavier than EfficientNet-B0) | Fastest (~0.06B FLOPs), minimal RAM footprint |
| **Expected PlantVillage Accuracy** | **High (~97%–99% controlled; clears >= 88% with strong margin)** | **High (~95%–98% controlled; strong benchmark floor)** | MobileNetV3-Small: moderate-high; Custom from-scratch CNN risks underfitting 152-sample minority classes |
| **Role in AgroMind** | **Selected Primary Model** | **Selected Baseline Model** | **Not selected for MVP** (reserved only if strict sub-10ms mobile/TFLite edge constraints arise) |

**Selection Rationale:**
- **Primary (`efficientnet_b0`)**: Compound scaling paired with Squeeze-and-Excitation attention captures fine-grained foliar lesion textures (blight halos, rust pustules, mosaic mottling) with ~2.2x fewer parameters than ResNet-18 and ~5x fewer than ResNet-50, delivering superior accuracy-per-CPU-millisecond for AgroMind's local FastAPI deployment.
- **Baseline (`resnet18`)**: Simple, fast-converging residual architecture sharing the exact same `224x224` data pipeline and two-phase training schedule, establishing an interpretable performance and latency reference floor.

---

## 6. Risks & Open Questions for AgroMind AgriTech

### 6.1 Key Project Risks & Mitigations

| # | Risk | Severity | Impact | Mitigation Plan |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Lab-to-Field Domain Shift** | High | PlantVillage uses uniform studio backgrounds and single-leaf framing; real farmer smartphone photos contain soil, sky, hands, and mixed sunlight, causing sharp accuracy drops. | Apply photometric/geometric augmentations (`RandomResizedCrop`, `RandomRotation(15)`, `ColorJitter`), flag low-confidence predictions (`< 0.60`), and plan field-photo fine-tuning in post-Week 6 iterations. |
| **2** | **Class Imbalance (36:1 Ratio)** | Medium | Dominant classes (~5,000+ images) can mask poor precision/recall on rare classes (~152–360 images). | Enforce stratified `70/15/15` splits, monitor **Macro-F1** + per-class recall, and benchmark smoothed class-weighted Cross-Entropy loss. |
| **3** | **Blurry, Occluded, or Underexposed Farmer Photos** | High | Motion blur, shadows, or out-of-focus uploads increase false diagnoses and incorrect chemical spraying. | Enforce strict `confidence_threshold=0.60` (`needs_expert_review=True`) with photo-retake guidance in `TreatmentRuleEngine`, and validate image readability in FastAPI `/predict`. |
| **4** | **Leaf Data Leakage Across Splits** | High | Near-duplicate / augmented leaf shots from the same physical plant appearing in both train and test inflate test accuracy artificially. | Perform hash/near-duplicate and filename-group audit in `notebooks/01_eda_plantvillage.ipynb`, and keep `train` vs. `eval` `ImageFolder` instances strictly isolated in `src/data/pipeline.py`. |
| **5** | **Outdated or Missing Chemical Advisory Rules** | High | Recommending banned, mis-dosed, or region-inappropriate pesticides creates regulatory and crop-damage liability. | Keep all advisories decoupled in `data/provided/agrimind_crop_disease_data.csv` for agronomist sign-off without retraining the CNN, and enforce safe fallback wording. |
| **6** | **Offline / Low-Bandwidth Rural Deployment** | Medium | Farmers in low-connectivity zones may struggle to upload full-resolution photos to a remote endpoint. | Keep model compact (`efficientnet_b0`, ~5.3M params), verify fast local CPU inference (ms/image), and maintain clean REST JSON contracts compatible with future ONNX/mobile quantization. |

### 6.2 Open Questions for AgroMind Stakeholders

1. **Regional Crop & Disease Scope:** Which of the 38 PlantVillage crop-disease classes are actively cultivated by AgroMind's 50,000 target farmers in Telangana/Andhra Pradesh, and are key regional crops (e.g., rice, cotton, chili) planned for a Phase 2 dataset expansion?
2. **Delivery of `data/provided/` Assets:** When can AgroMind share the finalized `agrimind_crop_disease_data.csv`, `agrimind_market_prices.csv`, and `agrimind_test_cases.json` files so we can lock down exact CSV column mappings and golden QA cases?
3. **Agronomic & Regulatory Sign-Off:** Have the recommended fungicides, dosages, and organic alternatives in `agrimind_crop_disease_data.csv` been reviewed by a licensed agronomist for local regulatory compliance and multilingual translation (Telugu/Hindi/English)?
4. **Confidence Threshold & Escalation Workflow:** Is `0.60` an acceptable cutoff for `needs_expert_review`, and how will flagged farmer uploads be routed (e.g., AgroMind WhatsApp/call-center agronomist queue vs. immediate in-app photo retake prompt)?
5. **Target Runtime & Latency SLA:** Will local deployment run on CPU-only clinic kiosks/edge laptops or a centralized cloud VM, and what maximum end-to-end `/predict` latency (e.g., `< 200 ms` per image on CPU) and max upload file size limit should FastAPI enforce?
