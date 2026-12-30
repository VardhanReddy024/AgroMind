"""Smoke tests for AgroMind data ingestion/EDA, transforms, CNNs, advisory engine, and FastAPI."""

import io
import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.advisory.rule_engine import TreatmentRuleEngine
from src.api.main import app
from src.data.eda_stats import analyze_dataset, save_eda_summary
from src.eval import compute_classification_metrics
from src.validate_acceptance import extract_top_misclassifications, validate_acceptance

EXPECTED_PREDICTION_KEYS: set[str] = {
    "crop",
    "disease",
    "confidence",
    "severity_risk",
    "treatment_advisory",
    "needs_expert_review",
}


def _create_synthetic_plantvillage(root: Path, classes: list[str], images_per_class: int) -> None:
    """Create a tiny ImageFolder directory tree of valid RGB PNG leaves."""
    for class_idx, class_name in enumerate(classes):
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for img_idx in range(images_per_class):
            img = Image.new("RGB", (32 + class_idx * 4, 32), color=(40, 120 + img_idx * 10, 40))
            img.save(class_dir / f"leaf_{img_idx}.png", format="PNG")


def test_eda_stats_scans_synthetic_dataset(tmp_path: Path) -> None:
    """Verify eda_stats scans 3 classes x 4 RGB PNGs, counts 12 images, and writes JSON."""
    dataset_root = tmp_path / "plantvillage_synthetic"
    classes = [
        "Apple___Apple_scab",
        "Potato___Late_blight",
        "Tomato___healthy",
    ]
    _create_synthetic_plantvillage(dataset_root, classes=classes, images_per_class=4)

    summary = analyze_dataset(dataset_root)
    assert summary["num_classes"] == 3
    assert summary["total_images"] == 12
    assert summary["corrupted_count"] == 0
    assert summary["imbalance_ratio"] == pytest.approx(1.0, abs=1e-4)
    assert summary["class_counts"] == {name: 4 for name in classes}
    assert summary["dimensions"]["width"]["min"] == 32
    assert summary["dimensions"]["height"]["min"] == 32

    out_json = tmp_path / "reports" / "eda_summary.json"
    save_eda_summary(summary, out_json)
    assert out_json.exists()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["total_images"] == 12
    assert loaded["num_classes"] == 3


def test_eda_stats_flags_corrupted_image(tmp_path: Path) -> None:
    """Verify eda_stats detects and counts corrupted image files without crashing."""
    dataset_root = tmp_path / "plantvillage_corrupt"
    classes = [
        "Apple___Apple_scab",
        "Potato___Late_blight",
        "Tomato___healthy",
    ]
    _create_synthetic_plantvillage(dataset_root, classes=classes, images_per_class=4)

    corrupt_file = dataset_root / "Tomato___healthy" / "corrupt_leaf.png"
    corrupt_file.write_bytes(b"\x89PNG\r\n\x1a\nnot-a-valid-png-stream")

    summary = analyze_dataset(dataset_root)
    assert summary["num_classes"] == 3
    assert summary["total_images"] == 12
    assert summary["corrupted_count"] == 1
    assert summary["corrupted_files"] == ["Tomato___healthy/corrupt_leaf.png"]


def test_eval_compute_classification_metrics() -> None:
    """Verify classification metric aggregation and confusion matrix shape."""
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 2]
    metrics = compute_classification_metrics(
        y_true, y_pred, class_names=["ClassA", "ClassB", "ClassC"]
    )
    assert metrics["top1_accuracy"] == pytest.approx(5 / 6, abs=1e-4)
    assert 0.0 < metrics["macro_f1"] < 1.0
    assert len(metrics["confusion_matrix"]) == 3
    assert len(metrics["confusion_matrix"][0]) == 3


def test_get_transforms_returns_valid_compose() -> None:
    """Verify get_transforms(224) returns two torchvision Compose pipelines."""
    pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    from src.data.pipeline import get_transforms

    train_tf, eval_tf = get_transforms(224)
    assert isinstance(train_tf, torchvision.transforms.Compose)
    assert isinstance(eval_tf, torchvision.transforms.Compose)
    assert len(train_tf.transforms) >= 5
    assert len(eval_tf.transforms) == 3


def test_build_model_efficientnet_b0_output_shape() -> None:
    """Verify EfficientNet-B0 produces logits of shape (2, 38)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models.transfer_cnn import build_model

    model = build_model("efficientnet_b0", num_classes=38, pretrained=False)
    model.eval()
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (2, 38)


def test_build_model_resnet18_output_shape() -> None:
    """Verify ResNet-18 produces logits of shape (2, 38)."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.models.transfer_cnn import build_model

    model = build_model("resnet18", num_classes=38, pretrained=False)
    model.eval()
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (2, 38)


def test_treatment_rule_engine_high_confidence() -> None:
    """Verify high-confidence prediction returns expected schema keys without review flag."""
    engine = TreatmentRuleEngine()
    result = engine.get_advisory("Tomato___Late_blight", 0.92)

    assert set(result.keys()) == EXPECTED_PREDICTION_KEYS
    assert result["crop"] == "Tomato"
    assert result["disease"] == "Late blight"
    assert result["confidence"] == pytest.approx(0.92, abs=1e-4)
    assert result["severity_risk"] == "High"
    assert isinstance(result["treatment_advisory"], str) and len(result["treatment_advisory"]) > 0
    assert result["needs_expert_review"] is False


def test_treatment_rule_engine_low_confidence_flags_review() -> None:
    """Verify confidence below 0.60 sets needs_expert_review=True."""
    engine = TreatmentRuleEngine()
    result = engine.get_advisory("Tomato___Late_blight", 0.45)

    assert result["needs_expert_review"] is True
    assert result["confidence"] == pytest.approx(0.45, abs=1e-4)
    assert "Low prediction confidence" in result["treatment_advisory"]


def test_api_health_endpoint() -> None:
    """Verify FastAPI /health returns HTTP 200 and expected readiness payload."""
    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {
        "status": "ok",
        "model": "efficientnet_b0",
        "mode": "week1_skeleton",
    }


def test_api_predict_valid_rgb_png_returns_200_with_all_keys() -> None:
    """Verify valid small RGB PNG upload returns HTTP 200 and all PredictionResponse keys."""
    client = TestClient(app)
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), color=(34, 139, 34)).save(buffer, format="PNG")
    buffer.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("leaf.png", buffer, "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert set(payload.keys()) == EXPECTED_PREDICTION_KEYS
    assert isinstance(payload["crop"], str) and payload["crop"] == "Tomato"
    assert isinstance(payload["disease"], str) and len(payload["disease"]) > 0
    assert isinstance(payload["confidence"], float) and 0.0 <= payload["confidence"] <= 1.0
    assert isinstance(payload["severity_risk"], str) and len(payload["severity_risk"]) > 0
    assert isinstance(payload["treatment_advisory"], str) and len(payload["treatment_advisory"]) > 0
    assert isinstance(payload["needs_expert_review"], bool)
    assert payload["needs_expert_review"] is False


def test_api_predict_invalid_content_type_returns_400_or_415() -> None:
    """Verify non-image upload (e.g. text/plain) is rejected with HTTP 400 or 415."""
    client = TestClient(app)

    response = client.post(
        "/predict",
        files={"file": ("notes.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert response.status_code in (400, 415)
    assert "Unsupported media type" in response.json()["detail"]


def test_api_predict_empty_image_bytes_returns_400() -> None:
    """Verify empty upload with image content type returns HTTP 400."""
    client = TestClient(app)

    response = client.post(
        "/predict",
        files={"file": ("empty.png", io.BytesIO(b""), "image/png")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_api_predict_corrupted_image_bytes_returns_400() -> None:
    """Verify corrupted image payload with image content type returns HTTP 400."""
    client = TestClient(app)

    response = client.post(
        "/predict",
        files={"file": ("corrupt.png", io.BytesIO(b"\x89PNG\r\n\x1a\ncorrupted-payload"), "image/png")},
    )
    assert response.status_code == 400
    assert "Invalid image file" in response.json()["detail"]


def test_treatment_rule_engine_recognizes_p106_treatment_advisory_csv(tmp_path: Path) -> None:
    """Verify TreatmentRuleEngine falls back to p106_treatment_advisory.csv in sibling folder."""
    p106_csv = tmp_path / "p106_treatment_advisory.csv"
    p106_csv.write_text(
        "class_name,severity_risk,treatment_advisory\n"
        "Grape___Black_rot,High,Prune mummified berries and apply copper oxychloride.\n",
        encoding="utf-8",
    )

    missing_primary = tmp_path / "agrimind_crop_disease_data.csv"
    engine = TreatmentRuleEngine(csv_path=str(missing_primary))
    result = engine.get_advisory("Grape___Black_rot", 0.94)

    assert any(path.endswith("p106_treatment_advisory.csv") for path in engine.loaded_csv_paths)
    assert result["crop"] == "Grape"
    assert result["disease"] == "Black rot"
    assert "copper oxychloride" in result["treatment_advisory"]


def test_validate_acceptance_passes_when_metrics_meet_target() -> None:
    """Verify validate_acceptance passes when Top-1 >= 0.88, Macro-F1 >= 0.85, and CPU < 250ms."""
    passing_metrics = {
        "mode": "full_evaluation",
        "is_synthetic_dry_run": False,
        "arch": "efficientnet_b0",
        "top1_accuracy": 0.935,
        "macro_f1": 0.912,
        "cpu_latency_ms": {"mean_ms": 41.2, "p50_ms": 39.8, "p95_ms": 48.0},
        "per_class": {"ClassA": {}, "ClassB": {}},
        "confusion_matrix": [[45, 2], [3, 50]],
    }
    report = validate_acceptance(passing_metrics, check_api=True, top_k_errors=5)

    assert report["overall_passed"] is True
    assert all(check["passed"] is True for check in report["checks"])
    assert len(report["top_misclassified_pairs"]) == 2
    assert report["top_misclassified_pairs"][0] == {
        "true_class": "ClassB",
        "predicted_class": "ClassA",
        "count": 3,
    }


def test_validate_acceptance_flags_failure_below_threshold() -> None:
    """Verify validate_acceptance fails when Top-1 accuracy is below 0.88."""
    failing_metrics = {
        "mode": "full_evaluation",
        "is_synthetic_dry_run": False,
        "arch": "resnet18",
        "top1_accuracy": 0.815,
        "macro_f1": 0.79,
        "cpu_latency_ms": {"mean_ms": 55.0},
        "per_class": {"ClassA": {}, "ClassB": {}},
        "confusion_matrix": [[40, 10], [8, 42]],
    }
    report = validate_acceptance(failing_metrics, check_api=True)

    assert report["overall_passed"] is False
    checks_by_name = {item["criterion"]: item for item in report["checks"]}
    assert checks_by_name["Top-1 Accuracy"]["passed"] is False
    assert checks_by_name["Macro-F1"]["passed"] is False
    assert checks_by_name["CPU Inference Latency (mean)"]["passed"] is True


def test_extract_top_misclassifications_ranks_errors() -> None:
    """Verify confusion-matrix error extraction ignores diagonal and sorts descending."""
    cm = [
        [50, 1, 7],
        [4, 40, 0],
        [2, 9, 30],
    ]
    pairs = extract_top_misclassifications(
        cm,
        class_names=["Apple_scab", "Late_blight", "Healthy"],
        top_k=2,
    )
    assert pairs == [
        {"true_class": "Healthy", "predicted_class": "Late_blight", "count": 9},
        {"true_class": "Apple_scab", "predicted_class": "Healthy", "count": 7},
    ]
