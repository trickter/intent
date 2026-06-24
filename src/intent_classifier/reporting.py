from __future__ import annotations

import json
from pathlib import Path

from .evaluation import write_json


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_modeling_report(
    baseline_report_path: str | Path,
    qwen_report_path: str | Path,
    output_path: str | Path,
    acceptance: dict,
    *,
    latency_path: str | Path | None = None,
) -> dict:
    baseline = _read(Path(baseline_report_path))
    qwen = _read(Path(qwen_report_path))
    experiments = []
    if qwen:
        experiments.append(qwen["experiment"])

    baseline_score = baseline["baseline"]["validationScore"] if baseline else None
    qwen_score = qwen["experiment"]["validationScore"] if qwen else None
    required_improvement = float(acceptance.get("qwen_improvement_over_baseline", 0.02))
    if qwen_score is not None and (
        baseline_score is None or qwen_score >= baseline_score + required_improvement
    ):
        best_model = qwen["experiment"]["modelName"]
    elif baseline_score is not None:
        best_model = baseline["baseline"]["modelName"]
    else:
        best_model = None

    qwen_test_report = (
        qwen.get("test", {}).get("classification_report", {}) if qwen else {}
    )
    known_recalls = [
        float(metrics["recall"])
        for label, metrics in qwen_test_report.items()
        if isinstance(metrics, dict) and label not in {"unknown", "macro avg", "weighted avg"}
    ]
    unknown_f1 = (
        float(qwen_test_report["unknown"]["f1-score"])
        if "unknown" in qwen_test_report
        else None
    )
    latency = _read(Path(latency_path)) if latency_path else None
    p95 = latency.get("p95_seconds") if latency else None

    checks: dict[str, bool | None] = {
        "macro_f1": (
            qwen_score >= float(acceptance.get("macro_f1", 0.85))
            if qwen_score is not None
            else None
        ),
        "qwen_improves_baseline": (
            qwen_score >= baseline_score + required_improvement
            if qwen_score is not None and baseline_score is not None
            else None
        ),
        "known_intent_recall": (
            all(
                recall >= float(acceptance.get("known_intent_recall", 0.75))
                for recall in known_recalls
            )
            if known_recalls
            else None
        ),
        "unknown_f1": (
            unknown_f1 >= float(acceptance.get("unknown_f1", 0.80))
            if unknown_f1 is not None
            else None
        ),
        "p95_latency": (
            float(p95) <= float(acceptance.get("p95_latency_seconds", 1.0))
            if p95 is not None
            else None
        ),
    }
    report = {
        "baseline": baseline["baseline"] if baseline else None,
        "experiments": experiments,
        "bestModel": best_model,
        "dataLeakageChecked": bool(
            (baseline is None or baseline.get("dataLeakageChecked"))
            and (qwen is None or qwen.get("dataLeakageChecked"))
        ),
        "latency": latency,
        "acceptanceChecks": checks,
    }
    write_json(report, output_path)
    return report
