"""Smoke tests for AgroMind data transforms, CNN builders, advisory engine, and FastAPI edge cases."""

import io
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

EXPECTED_PREDICTION_KEYS: set[str] = {
    "crop",
    "disease",
    "confidence",
    "severity_risk",
    "treatment_advisory",
    "needs_expert_review",
}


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
