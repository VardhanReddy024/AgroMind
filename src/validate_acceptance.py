"""Acceptance criteria validation and confusion-matrix error analysis for AgroMind."""

import argparse
import io
import json
from pathlib import Path
import sys
from typing import Any, Optional

from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import app

REQUIRED_API_KEYS: set[str] = {
    "crop",
    "disease",
    "confidence",
    "severity_risk",
    "treatment_advisory",
    "needs_expert_review",
}

TOP1_ACCURACY_THRESHOLD = 0.88
MACRO_F1_THRESHOLD = 0.85
CPU_LATENCY_MAX_MS = 250.0


def extract_top_misclassifications(
    confusion_matrix: list[list[int]],
    class_names: Optional[list[str]] = None,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Extract the top-K off-diagonal misclassified pairs from a confusion matrix.

    Args:
        confusion_matrix: Square matrix ``cm[true_idx][pred_idx]``.
        class_names: Optional ordered class labels matching matrix indices.
        top_k: Maximum number of misclassified pairs to return.

    Returns:
        List of dictionaries sorted descending by misclassification count.
    """
    if not confusion_matrix or top_k <= 0:
        return []

    num_classes = len(confusion_matrix)
    labels = (
        class_names
        if class_names is not None and len(class_names) == num_classes
        else [f"Class_{idx:02d}" for idx in range(num_classes)]
    )

    pairs: list[dict[str, Any]] = []
    for true_idx, row in enumerate(confusion_matrix):
        if len(row) != num_classes:
            raise ValueError("Confusion matrix must be square.")
        for pred_idx, raw_count in enumerate(row):
            if true_idx == pred_idx:
                continue
            count = int(raw_count)
            if count > 0:
                pairs.append(
                    {
                        "true_class": labels[true_idx],
                        "predicted_class": labels[pred_idx],
                        "count": count,
                    }
                )

    pairs.sort(key=lambda item: (-item["count"], item["true_class"], item["predicted_class"]))
    return pairs[:top_k]


def verify_fastapi_contract() -> dict[str, Any]:
    """Verify the FastAPI /predict endpoint returns HTTP 200 and all required JSON keys."""
    try:
        client = TestClient(app)
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), color=(34, 139, 34)).save(buffer, format="PNG")
        buffer.seek(0)

        response = client.post(
            "/predict",
            files={"file": ("acceptance_leaf.png", buffer, "image/png")},
        )
        if response.status_code != 200:
            return {
                "passed": False,
                "actual": f"HTTP {response.status_code}",
                "missing_keys": sorted(REQUIRED_API_KEYS),
            }

        payload = response.json()
        missing_keys = sorted(REQUIRED_API_KEYS - set(payload.keys()))
        passed = len(missing_keys) == 0
        return {
            "passed": passed,
            "actual": "HTTP 200 (6/6 keys)" if passed else f"Missing keys: {missing_keys}",
            "missing_keys": missing_keys,
        }
    except Exception as exc:  # pragma: no cover - defensive runtime safeguard
        return {
            "passed": False,
            "actual": f"Error: {exc}",
            "missing_keys": sorted(REQUIRED_API_KEYS),
        }


def _extract_cpu_latency_mean(metrics: dict[str, Any]) -> Optional[float]:
    """Extract mean CPU latency in ms/image from either nested dict or scalar field."""
    latency = metrics.get("cpu_latency_ms")
    if isinstance(latency, dict):
        mean_val = latency.get("mean_ms")
        return float(mean_val) if mean_val is not None else None
    if isinstance(latency, (int, float)):
        return float(latency)
    return None


def validate_acceptance(
    metrics: dict[str, Any],
    check_api: bool = True,
    top_k_errors: int = 10,
) -> dict[str, Any]:
    """Evaluate a metrics dictionary against all AgroMind acceptance criteria."""
    top1_raw = metrics.get("top1_accuracy")
    top1_val = float(top1_raw) if top1_raw is not None else None
    top1_passed = top1_val is not None and top1_val >= TOP1_ACCURACY_THRESHOLD

    macro_f1_raw = metrics.get("macro_f1")
    macro_f1_val = float(macro_f1_raw) if macro_f1_raw is not None else None
    macro_f1_passed = macro_f1_val is not None and macro_f1_val >= MACRO_F1_THRESHOLD

    latency_val = _extract_cpu_latency_mean(metrics)
    latency_passed = latency_val is not None and latency_val < CPU_LATENCY_MAX_MS

    if check_api:
        api_result = verify_fastapi_contract()
    else:
        api_result = {
            "passed": True,
            "actual": "Skipped by flag",
            "missing_keys": [],
        }

    checks: list[dict[str, Any]] = [
        {
            "criterion": "Top-1 Accuracy",
            "threshold": f">= {TOP1_ACCURACY_THRESHOLD:.2f}",
            "actual": f"{top1_val:.4f}" if top1_val is not None else "Not measured",
            "actual_value": top1_val,
            "passed": top1_passed,
        },
        {
            "criterion": "Macro-F1",
            "threshold": f">= {MACRO_F1_THRESHOLD:.2f}",
            "actual": f"{macro_f1_val:.4f}" if macro_f1_val is not None else "Not measured",
            "actual_value": macro_f1_val,
            "passed": macro_f1_passed,
        },
        {
            "criterion": "CPU Inference Latency (mean)",
            "threshold": f"< {CPU_LATENCY_MAX_MS:.0f} ms/img",
            "actual": f"{latency_val:.2f} ms" if latency_val is not None else "Not measured",
            "actual_value": latency_val,
            "passed": latency_passed,
        },
        {
            "criterion": "FastAPI /predict Contract",
            "threshold": "HTTP 200 + 6 keys",
            "actual": api_result["actual"],
            "actual_value": api_result["passed"],
            "passed": bool(api_result["passed"]),
        },
    ]

    per_class = metrics.get("per_class")
    class_names = list(per_class.keys()) if isinstance(per_class, dict) else None
    cm = metrics.get("confusion_matrix") or []
    top_misclassified = extract_top_misclassifications(
        cm, class_names=class_names, top_k=top_k_errors
    )

    overall_passed = all(bool(item["passed"]) for item in checks)
    return {
        "metrics_mode": str(metrics.get("mode", "unknown")),
        "is_synthetic_dry_run": bool(metrics.get("is_synthetic_dry_run", False)),
        "arch": str(metrics.get("arch", "unknown")),
        "overall_passed": overall_passed,
        "checks": checks,
        "top_misclassified_pairs": top_misclassified,
    }


def format_acceptance_report(report: dict[str, Any]) -> str:
    """Format acceptance checks and top confusion pairs as readable terminal tables."""
    lines: list[str] = [
        "=== AgroMind Week 4 Acceptance Validation ===",
        f"Architecture : {report['arch']}",
        f"Metrics Mode : {report['metrics_mode']} (synthetic={report['is_synthetic_dry_run']})",
        f"Overall Gate : {'PASS' if report['overall_passed'] else 'FAIL'}",
        "",
        f"{'Criterion':<30} {'Threshold':<18} {'Actual':<22} {'Status':<6}",
        f"{'-' * 30} {'-' * 18} {'-' * 22} {'-' * 6}",
    ]
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        lines.append(
            f"{check['criterion']:<30} {check['threshold']:<18} "
            f"{str(check['actual']):<22} {status:<6}"
        )

    lines.append("")
    lines.append("Top Misclassified Class Pairs:")
    pairs = report["top_misclassified_pairs"]
    if not pairs:
        lines.append("  None (0 off-diagonal errors or empty confusion matrix).")
    else:
        lines.append(f"  {'True Class':<36} {'Predicted Class':<36} {'Count':>5}")
        lines.append(f"  {'-' * 36} {'-' * 36} {'-' * 5}")
        for pair in pairs:
            lines.append(
                f"  {pair['true_class']:<36} {pair['predicted_class']:<36} {pair['count']:>5}"
            )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for acceptance validation."""
    parser = argparse.ArgumentParser(
        description="Validate AgroMind metrics report against Week 4 acceptance criteria."
    )
    parser.add_argument(
        "--metrics",
        type=str,
        default="reports/baseline_metrics.json",
        help="Path to metrics JSON generated by src/eval.py.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="reports/acceptance_check.json",
        help="Output path for the acceptance check JSON report.",
    )
    parser.add_argument(
        "--top-errors",
        type=int,
        default=10,
        help="Maximum number of top misclassified class pairs to extract.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any acceptance criterion fails.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    metrics_path = Path(args.metrics)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics JSON file not found: {args.metrics}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = validate_acceptance(metrics, check_api=True, top_k_errors=args.top_errors)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(format_acceptance_report(report))
    print(f"\nSaved acceptance check JSON to: {out_path.as_posix()}")

    if args.strict and not report["overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
