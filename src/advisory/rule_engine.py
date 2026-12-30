"""Rule-based treatment advisory engine mapping PlantVillage labels to farmer guidance."""

from pathlib import Path
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel, Field

DEFAULT_ADVISORY_FILENAMES: tuple[str, ...] = (
    "agrimind_crop_disease_data.csv",
    "p106_treatment_advisory.csv",
)


class AdvisoryResult(BaseModel):
    """Structured crop disease prediction and treatment advisory response."""

    crop: str = Field(..., description="Detected crop name.")
    disease: str = Field(..., description="Detected disease name or Healthy status.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Top-1 predicted probability.")
    severity_risk: str = Field(..., description="Risk level: Low, Medium, High, or Uncertain.")
    treatment_advisory: str = Field(..., description="Actionable farmer treatment recommendation.")
    needs_expert_review: bool = Field(
        ...,
        description="True when model confidence falls below the serving threshold.",
    )


FALLBACK_ADVISORY_RULES: dict[str, dict[str, str]] = {
    "Tomato___Late_blight": {
        "severity_risk": "High",
        "treatment_advisory": (
            "Remove and destroy heavily infected leaves immediately; avoid overhead irrigation. "
            "Apply a recommended copper-based or metalaxyl/mancozeb fungicide as per local dosage "
            "guidelines and inspect neighboring tomato/potato plants within 48 hours."
        ),
    },
    "Tomato___Early_blight": {
        "severity_risk": "Medium",
        "treatment_advisory": (
            "Prune lower spotted leaves, improve airflow between rows, and mulch soil to prevent "
            "splash-borne spores. Apply chlorothalonil or mancozeb spray at 7-10 day intervals "
            "if lesions continue spreading."
        ),
    },
    "Tomato___healthy": {
        "severity_risk": "Low",
        "treatment_advisory": (
            "Leaf appears healthy. Continue routine drip irrigation, balanced NPK fertilization, "
            "and weekly scouting for early foliar spots."
        ),
    },
    "Potato___Late_blight": {
        "severity_risk": "High",
        "treatment_advisory": (
            "Urgent action required: rogue severely infected plants to prevent tuber rot and rapid "
            "field spread. Spray protective fungicide (e.g., cymoxanil + mancozeb) under dry "
            "conditions and avoid irrigating foliage late in the evening."
        ),
    },
    "Potato___Early_blight": {
        "severity_risk": "Medium",
        "treatment_advisory": (
            "Remove older infected foliage and maintain adequate potassium/nitrogen nutrition. "
            "Apply recommended protectant fungicide if concentric target lesions expand."
        ),
    },
    "Apple___Apple_scab": {
        "severity_risk": "Medium",
        "treatment_advisory": (
            "Prune dense canopy branches for better air circulation and clear fallen infected "
            "leaves around the orchard floor. Apply captan or sulfur-based fungicide according "
            "to local horticulture extension schedules."
        ),
    },
    "Corn_(maize)___Common_rust_": {
        "severity_risk": "Medium",
        "treatment_advisory": (
            "Monitor upper canopy leaves before tasseling; if pustules exceed threshold levels, "
            "apply a registered triazole or strobilurin foliar fungicide and plan rust-tolerant "
            "hybrids for the next season."
        ),
    },
    "Grape___Black_rot": {
        "severity_risk": "High",
        "treatment_advisory": (
            "Remove mummified berries and infected tendrils to cut spore load. Maintain open "
            "trellis airflow and apply protective fungicide sprays from early shoot growth through "
            "veraison."
        ),
    },
}


class TreatmentRuleEngine:
    """Lookup engine translating model class predictions into agronomic advisories."""

    def __init__(
        self, csv_path: Optional[str] = "data/provided/agrimind_crop_disease_data.csv"
    ) -> None:
        """Initialize rule engine from curated CSV tables with built-in fallbacks.

        Recognizes both ``agrimind_crop_disease_data.csv`` and ``p106_treatment_advisory.csv``
        under ``data/provided/`` (or the parent directory of ``csv_path``) when present.

        Args:
            csv_path: Primary CSV advisory path. Missing files gracefully fall back to
                sibling known CSV filenames and ``FALLBACK_ADVISORY_RULES``.
        """
        self.csv_path: Optional[Path] = Path(csv_path) if csv_path else None
        self.loaded_csv_paths: list[str] = []
        self._rules: dict[str, dict[str, str]] = {
            self._normalize_key(k): dict(v) for k, v in FALLBACK_ADVISORY_RULES.items()
        }

        if self.csv_path is not None:
            for candidate in self._resolve_csv_candidates(self.csv_path):
                if candidate.exists():
                    self._load_csv_rules(candidate)
                    self.loaded_csv_paths.append(candidate.as_posix())

    @staticmethod
    def _resolve_csv_candidates(primary_path: Path) -> list[Path]:
        """Collect known CSV paths so primary overrides sibling default files if both exist."""
        candidates: list[Path] = []
        seen: set[Path] = set()

        def _add(path: Path) -> None:
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(path)

        # Load sibling default files first, then primary_path last so explicit csv_path wins.
        for filename in DEFAULT_ADVISORY_FILENAMES:
            _add(primary_path.parent / filename)
            _add(Path("data/provided") / filename)
        _add(primary_path)
        return candidates

    @staticmethod
    def _normalize_key(class_name: str) -> str:
        """Normalize a PlantVillage class key for case-insensitive dictionary lookup."""
        return class_name.strip().lower()

    @staticmethod
    def _normalize_column_name(col: str) -> str:
        """Normalize CSV column names to lowercase snake_case."""
        return col.strip().lower().replace(" ", "_").replace("-", "_")

    @staticmethod
    def _pick_column(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
        """Find the first matching column name from an ordered list of candidates."""
        for candidate in candidates:
            if candidate in columns:
                return candidate
        return None

    def _load_csv_rules(self, path: Path) -> None:
        """Load rules from CSV with defensive column mapping."""
        df = pd.read_csv(path)
        if df.empty:
            return

        df.columns = [self._normalize_column_name(str(col)) for col in df.columns]
        cols = list(df.columns)

        class_col = self._pick_column(
            cols,
            (
                "class_name",
                "plantvillage_class",
                "label",
                "disease_class",
                "disease_label",
                "crop_disease",
                "class",
            ),
        )
        crop_col = self._pick_column(cols, ("crop", "crop_name", "plant"))
        disease_col = self._pick_column(cols, ("disease", "disease_name", "condition"))
        severity_col = self._pick_column(
            cols, ("severity_risk", "severity", "severity_level", "risk_level", "risk_tier", "risk")
        )
        advisory_col = self._pick_column(
            cols,
            (
                "treatment_advisory",
                "advisory",
                "advisory_text",
                "treatment",
                "recommendation",
                "pesticide_recommendation",
                "management",
                "action",
            ),
        )

        for _, row in df.iterrows():
            raw_key = ""
            if class_col is not None and pd.notna(row[class_col]):
                raw_key = str(row[class_col]).strip()
            elif (
                crop_col is not None
                and disease_col is not None
                and pd.notna(row[crop_col])
                and pd.notna(row[disease_col])
            ):
                crop_val = str(row[crop_col]).strip().replace(" ", "_")
                disease_val = str(row[disease_col]).strip().replace(" ", "_")
                raw_key = f"{crop_val}___{disease_val}"

            if not raw_key:
                continue

            severity = (
                str(row[severity_col]).strip()
                if severity_col is not None and pd.notna(row[severity_col])
                else "Medium"
            )
            advisory = (
                str(row[advisory_col]).strip()
                if advisory_col is not None and pd.notna(row[advisory_col])
                else "Consult an AgroMind agronomist for localized treatment guidance."
            )

            entry: dict[str, str] = {
                "severity_risk": severity,
                "treatment_advisory": advisory,
            }
            if crop_col is not None and pd.notna(row[crop_col]):
                entry["crop"] = str(row[crop_col]).strip()
            if disease_col is not None and pd.notna(row[disease_col]):
                entry["disease"] = str(row[disease_col]).strip()

            self._rules[self._normalize_key(raw_key)] = entry

    @staticmethod
    def parse_class_name(class_name: str) -> tuple[str, str]:
        """Split a PlantVillage ``Crop___Disease`` label into readable crop and disease names."""
        cleaned = class_name.strip()
        if "___" in cleaned:
            raw_crop, raw_disease = cleaned.split("___", maxsplit=1)
        else:
            raw_crop, raw_disease = "Unknown", cleaned

        crop = raw_crop.replace("_", " ").strip(" _")
        disease = raw_disease.replace("_", " ").strip(" _")
        return crop or "Unknown", disease or "Unknown"

    def _build_default_rule(self, disease: str) -> dict[str, str]:
        """Generate a safe default advisory when a class has no explicit CSV/fallback row."""
        if "healthy" in disease.lower():
            return {
                "severity_risk": "Low",
                "treatment_advisory": (
                    "No visible disease symptoms detected. Maintain balanced irrigation, field "
                    "sanitation, and routine weekly leaf inspection."
                ),
            }
        return {
            "severity_risk": "Medium",
            "treatment_advisory": (
                f"Potential {disease} detected. Isolate severely affected leaves, avoid overhead "
                "watering, and verify recommended fungicide/bactericide dosage with a local "
                "AgroMind agronomist before spraying."
            ),
        }

    def get_advisory(
        self,
        class_name: str,
        confidence: float,
        threshold: float = 0.60,
    ) -> dict[str, Any]:
        """Return structured disease diagnosis and treatment advisory JSON dictionary.

        Args:
            class_name: Predicted class label (typically ``Crop___Disease`` format).
            confidence: Predicted top-1 probability in ``[0.0, 1.0]``.
            threshold: Minimum confidence required before skipping expert review.

        Returns:
            Dictionary serialized from ``AdvisoryResult``.
        """
        clamped_confidence = max(0.0, min(1.0, float(confidence)))
        needs_expert_review = clamped_confidence < float(threshold)

        parsed_crop, parsed_disease = self.parse_class_name(class_name)
        rule = self._rules.get(self._normalize_key(class_name))
        if rule is None:
            rule = self._build_default_rule(parsed_disease)

        crop = rule.get("crop", parsed_crop)
        disease = rule.get("disease", parsed_disease)
        severity_risk = rule["severity_risk"]
        treatment_advisory = rule["treatment_advisory"]

        if needs_expert_review:
            treatment_advisory = (
                f"Low prediction confidence ({clamped_confidence:.1%} < {threshold:.0%}). "
                "Please retake a clear, well-lit close-up leaf photo or route to an AgroMind "
                f"agronomist before applying treatment. Preliminary guidance: {treatment_advisory}"
            )

        result = AdvisoryResult(
            crop=crop,
            disease=disease,
            confidence=round(clamped_confidence, 4),
            severity_risk=severity_risk,
            treatment_advisory=treatment_advisory,
            needs_expert_review=needs_expert_review,
        )
        return result.model_dump()
