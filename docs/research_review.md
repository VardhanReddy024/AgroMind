# AgroMind Crop Disease Detection — Literature & Repository Review

## 1. Purpose
This review synthesizes foundational research and open-source PyTorch engineering references to guide the architecture of **AgroMind's** CNN-based crop disease detection and treatment advisory platform (38 PlantVillage classes, >= 88% Top-1 test accuracy target, local FastAPI inference).

---

## 2. Reviewed Sources

### 2.1 Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016)
- **Citation**: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant Disease Detection*. *Frontiers in Plant Science*, 7:1419.
- **Dataset & Mirror**: Introduced the PlantVillage benchmark (**54,306 leaf images** spanning **38 crop-disease classes** across 14 crop species and 26 diseases, plus healthy leaves). Reference mirror: `github.com/spMohanty/PlantVillage-Dataset`.
- **Key Findings**:
  - Achieved **99.35% accuracy** on held-out test splits under controlled laboratory imaging conditions using deep CNNs (AlexNet / GoogLeNet with transfer learning).
  - Demonstrated that **transfer learning** from ImageNet significantly outperforms training from scratch in both convergence speed and accuracy.
  - Highlighted a critical domain-shift pitfall: accuracy drops sharply when models trained on uniform lab backgrounds are evaluated on real-field photos, and duplicate/near-duplicate leaf shots across splits cause **data leakage** if not carefully audited.
- **Takeaways for AgroMind**:
  - Enforce **stratified 70/15/15 splits** with strict isolation between training augmentations and validation/test transforms, plus a dedicated **leakage audit** during EDA.
  - Apply geometric and photometric augmentations (`RandomResizedCrop`, flips, rotation, `ColorJitter`) during training to improve robustness to field lighting and framing variations.

### 2.2 `CharlesWang185/plantvillage-disease-classifier` (GitHub)
- **Focus**: Clean, modular PyTorch classification pipeline benchmarking **ResNet-18** vs. **EfficientNet-B0** on PlantVillage.
- **Key Patterns**:
  - **Two-phase transfer learning**:
    1. *Phase 1 (Head Warmup)*: Freeze convolutional backbone and train only the custom classification head (`Dropout` + `Linear`) with a higher learning rate (`1e-3`).
    2. *Phase 2 (Full Fine-Tuning)*: Unfreeze the backbone and fine-tune end-to-end with a lower learning rate (`1e-4`).
  - Uses **AdamW** optimizer (`weight_decay=1e-4`), **Cross-Entropy loss**, and **early stopping** on validation metrics.
  - Integrates **Grad-CAM** visual saliency overlays to verify that predictions focus on symptomatic leaf lesions rather than background artifacts.
- **Takeaways for AgroMind**:
  - Adopt the two-phase `set_backbone_trainable` workflow in `src/models/transfer_cnn.py` and `src/train.py`.
  - Track both **Top-1 Accuracy** and **Macro-F1** (to catch minority-class degradation across all 38 classes) for early stopping and checkpoint selection.

### 2.3 `TinhNguyen2312/PlantDisease_classification` (GitHub)
- **Focus**: End-to-end plant disease recognition pairing **EfficientNet compound scaling** with a **FastAPI** inference service.
- **Key Findings**:
  - Demonstrates that **EfficientNet-B0** matches ResNet-50-level representational accuracy while using roughly **5x fewer parameters** (~5.3M vs. ~25.6M) and ~0.39B FLOPs.
  - Lightweight footprint enables low-latency **CPU/edge inference** without requiring a dedicated GPU server in production.
  - Clean separation between model inference and HTTP serving via FastAPI `UploadFile` + Pydantic response contracts.
- **Takeaways for AgroMind**:
  - Pair FastAPI (`src/api/main.py`) with a deterministic **Rule-Based Treatment Advisory Engine** (`src/advisory/rule_engine.py`) and a **confidence threshold (`0.60`)** that flags low-confidence predictions (`needs_expert_review=True`) for agronomist verification—essential for serving 50,000 farmers reliably.

---

## 3. Source Comparison Table

| Dimension | Mohanty et al. (2016) | `CharlesWang185/plantvillage-disease-classifier` | `TinhNguyen2312/PlantDisease_classification` | AgroMind Synthesis (Target Design) |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Contribution** | PlantVillage 54,306-image benchmark & transfer learning proof | Modular PyTorch training + Grad-CAM interpretability | EfficientNet + FastAPI serving architecture | Production-ready CNN + Rule Engine + FastAPI API |
| **Backbones** | AlexNet, GoogLeNet | ResNet-18 vs. EfficientNet-B0 | EfficientNet family (B0+) | **EfficientNet-B0** (primary) vs. **ResNet-18** (baseline) |
| **Training Strategy** | Fine-tuning from ImageNet | Two-phase (frozen head -> full fine-tune), AdamW, early stopping | Transfer learning + compound scaling | Two-phase (`epochs_head=5`, `epochs_finetune=10`), AdamW, early stopping |
| **Data Handling** | Multi-split ratios; flagged field-shift & leakage risks | PyTorch `ImageFolder` + augmentations | Resize + ImageNet normalization | Stratified 70/15/15 `Subset` isolation + train-only augmentations |
| **Deployment / Serving** | Offline evaluation (99.35% controlled split) | Notebook / CLI evaluation + Grad-CAM | FastAPI image upload endpoint | FastAPI `/predict` -> EfficientNet-B0 -> Rule Engine + low-confidence flag |
| **Validation Target** | Benchmark accuracy | Accuracy + visual lesion attribution | Inference speed + accuracy | **>= 88% Top-1 Accuracy**, Macro-F1, Confusion Matrix, CPU ms/image |

---

## 4. Architecture Decision: EfficientNet-B0 (Primary) vs. ResNet-18 (Baseline)

1. **Why EfficientNet-B0 as Primary Model**:
   - **Accuracy-to-Compute Efficiency**: Compound scaling balances network depth, width, and input resolution (`224x224`), routinely delivering ResNet-50-grade feature representations (~5.3M parameters) that comfortably clear AgroMind's **>= 88% Top-1 accuracy** threshold on 38-class PlantVillage data.
   - **Fast Local & Edge Serving**: With significantly lower FLOPs and memory footprint than heavier ResNet variants, EfficientNet-B0 achieves low CPU inference latency inside a local FastAPI + uvicorn service.
   - **Clean Classifier Head Swap**: Replacing `model.classifier` with `nn.Sequential(nn.Dropout(p=0.3), nn.Linear(1280, 38))` integrates seamlessly with two-phase transfer learning.

2. **Why ResNet-18 as Baseline Model**:
   - **Strong, Simple Benchmark**: ResNet-18 (~11.7M parameters) is a well-understood residual CNN baseline that trains rapidly and establishes a rigorous performance floor for accuracy, Macro-F1, and CPU latency comparisons.
   - **Controlled Ablation**: Keeping identical data splits (`seed=42`), input size (`224x224`), augmentations, and two-phase training hyperparameters across `resnet18` and `efficientnet_b0` enables a fair, reproducible Week 2–3 model selection benchmark.
