from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def evaluate_promotion(manifest: dict, lifecycle_cfg: dict, active_deployment: dict | None) -> dict:
    promotion_cfg = lifecycle_cfg.get("promotion", {})
    required_artifacts = list(
        promotion_cfg.get(
            "required_artifacts",
            [
                "recommendations.json",
                "metrics.json",
                "retrieval_metrics.json",
                "slot1_model_report.json",
            ],
        )
    )
    required_embedding_artifacts = list(
        promotion_cfg.get(
            "required_embedding_artifacts",
            [
                "item_embedding_index.json",
                "item_embeddings.npy",
            ],
        )
    )
    artifact_names = {artifact["name"] for artifact in manifest.get("artifacts", [])}
    if bool(manifest.get("components", {}).get("embeddings", {}).get("enabled", False)):
        required_artifacts.extend(required_embedding_artifacts)

    artifact_checks = []
    for artifact_name in required_artifacts:
        present = artifact_name in artifact_names
        artifact_checks.append(
            {
                "artifact": artifact_name,
                "present": present,
                "passed": present,
            }
        )

    slot1_component = manifest.get("components", {}).get("slot1", {})
    slot1_report = slot1_component.get("report", {})
    slot1_active_model = str(slot1_component.get("active_model", "")).strip().lower()
    requires_model_artifact = bool(slot1_report.get("enabled", False)) and slot1_active_model not in {"", "heuristic"}
    if requires_model_artifact:
        model_artifact = slot1_component.get("model_artifact", {})
        model_artifact_path = model_artifact.get("path")
        artifact_name = Path(str(model_artifact_path)).name if model_artifact_path else "slot1_model_artifact"
        present = bool(model_artifact.get("created", False)) and artifact_name in artifact_names
        artifact_checks.append(
            {
                "artifact": artifact_name,
                "present": present,
                "passed": present,
            }
        )

    baseline_run_id = active_deployment.get("run_id") if active_deployment else None
    baseline_metrics = active_deployment.get("metrics", {}) if active_deployment else {}
    metric_checks = []
    for gate in promotion_cfg.get("gates", []):
        metric_name = str(gate.get("metric", "")).strip()
        if not metric_name:
            continue

        candidate_value = manifest.get("metrics", {}).get(metric_name)
        baseline_value = baseline_metrics.get(metric_name)
        passed = True
        threshold = None
        reason = "passed"

        minimum_absolute = gate.get("minimum_absolute")
        max_regression = gate.get("max_regression")
        if candidate_value is None:
            passed = False
            reason = "candidate_metric_missing"
        elif minimum_absolute is not None and float(candidate_value) < float(minimum_absolute):
            passed = False
            threshold = float(minimum_absolute)
            reason = "below_absolute_minimum"
        elif max_regression is not None and baseline_value is not None:
            threshold = float(baseline_value) - float(max_regression)
            if float(candidate_value) < threshold:
                passed = False
                reason = "regressed_beyond_tolerance"
        elif max_regression is not None and baseline_value is None:
            reason = "no_active_baseline"

        metric_checks.append(
            {
                "metric": metric_name,
                "candidate_value": candidate_value,
                "baseline_value": baseline_value,
                "threshold": threshold,
                "passed": passed,
                "reason": reason,
            }
        )

    all_checks_passed = all(check["passed"] for check in artifact_checks + metric_checks)
    if all_checks_passed:
        decision = "bootstrap_candidate" if active_deployment is None else "eligible"
        validation_status = "validated"
    else:
        decision = "rejected"
        validation_status = "rejected"

    return {
        "run_id": manifest["run_id"],
        "generated_at": _utc_now(),
        "promotion_mode": promotion_cfg.get("mode", "manual"),
        "decision": decision,
        "validation_status": validation_status,
        "all_checks_passed": all_checks_passed,
        "baseline_run_id": baseline_run_id,
        "artifact_checks": artifact_checks,
        "metric_checks": metric_checks,
        "promotion_applied": False,
    }
