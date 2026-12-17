"""FastAPI backend for AgroMind crop disease detection and treatment advisory."""

import io
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
import yaml

from src.advisory.rule_engine import TreatmentRuleEngine

DEFAULT_CONFIG_PATH = Path("configs/train_config.yaml")


class PredictionResponse(BaseModel):
    """API response schema matching AdvisoryResult fields."""

    crop: str = Field(..., description="Detected crop species.")
    disease: str = Field(..., description="Detected disease or healthy status.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Top-1 confidence score.")
    severity_risk: str = Field(..., description="Disease severity risk tier.")
    treatment_advisory: str = Field(..., description="Actionable treatment advisory.")
    needs_expert_review: bool = Field(
        ...,
        description="Whether prediction confidence is below serving threshold.",
    )


def _load_serving_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load serving parameters from YAML config with safe defaults."""
    defaults: dict[str, Any] = {
        "confidence_threshold": 0.60,
        "advisory_csv": "data/provided/agrimind_crop_disease_data.csv",
        "primary_arch": "efficientnet_b0",
    }
    if not config_path.exists():
        return defaults

    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    serving = cfg.get("serving", {})
    model_cfg = cfg.get("model", {})
    return {
        "confidence_threshold": float(
            serving.get("confidence_threshold", defaults["confidence_threshold"])
        ),
        "advisory_csv": str(serving.get("advisory_csv", defaults["advisory_csv"])),
        "primary_arch": str(model_cfg.get("primary_arch", defaults["primary_arch"])),
    }


def _run_mock_inference(image: Image.Image) -> tuple[str, float]:
    """Placeholder inference hook for the Week 1 API skeleton.

    # TODO: Week 3 - wire trained model checkpoint
    """
    _ = image.size  # Ensure image pixels/dimensions are accessible.
    return "Tomato___Late_blight", 0.91


_serving_cfg = _load_serving_config()
_rule_engine = TreatmentRuleEngine(csv_path=_serving_cfg["advisory_csv"])

app = FastAPI(
    title="AgroMind Crop Disease Detection API",
    version="0.1.0",
    description="PlantVillage CNN leaf disease classification and farmer advisory service.",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return service health metadata for readiness checks."""
    return {
        "status": "ok",
        "model": _serving_cfg["primary_arch"],
        "mode": "week1_skeleton",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Accept an uploaded leaf image and return disease diagnosis + treatment advisory."""
    content_type = (file.content_type or "").lower()
    if content_type and not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported media type '{file.content_type}'. Please upload an image file.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Unable to decode leaf photo.",
        ) from exc

    # TODO: Week 3 - wire trained model checkpoint (preprocess 224x224 + EfficientNet-B0 forward pass)
    predicted_class, confidence = _run_mock_inference(image)

    advisory = _rule_engine.get_advisory(
        class_name=predicted_class,
        confidence=confidence,
        threshold=_serving_cfg["confidence_threshold"],
    )
    return PredictionResponse(**advisory)
