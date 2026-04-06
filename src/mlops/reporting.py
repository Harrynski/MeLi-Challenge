from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from src.mlops.contracts import normalize_identifier, stable_hash
from src.mlops.manifest import build_run_manifest, load_json, project_root, write_json
from src.mlops.promotion import evaluate_promotion
from src.mlops.registry import (
    load_active_deployment,
    mark_previous_deployment_superseded,
    read_jsonl,
    register_run_event,
    register_version_records,
    register_version_status_event,
    resolve_registry_paths,
    write_active_deployment,
)
from src.pipeline import run as run_pipeline

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyYAML is required for the MLOps lifecycle commands") from exc


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_yaml_config(path: str | Path) -> dict:
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    return payload or {}


def _resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg: dict) -> Path:
    root = project_root()
    raw_artifacts_dir = lifecycle_cfg.get("paths", {}).get("artifacts_dir", "artifacts")
    artifacts_dir = Path(raw_artifacts_dir)
    if not artifacts_dir.is_absolute():
        artifacts_dir = root / artifacts_dir
    return artifacts_dir.resolve()


def _run_dir_for_run_id(artifacts_dir: Path, run_id: str) -> Path:
    return artifacts_dir / "runs" / str(run_id)


def _context_path(run_dir: Path) -> Path:
    return run_dir / "airflow_context.json"


def _pipeline_summary_path(run_dir: Path) -> Path:
    return run_dir / "pipeline_summary.json"


def _manifest_path(run_dir: Path) -> Path:
    return run_dir / "run_manifest.json"


def _promotion_report_path(run_dir: Path) -> Path:
    return run_dir / "promotion_report.json"


def _lifecycle_report_path(run_dir: Path) -> Path:
    return run_dir / "lifecycle_report.json"


def _derive_run_id(
    explicit_run_id: str | None,
    orchestration_engine: str,
    dag_id: str | None,
    dag_run_id: str | None,
) -> str:
    if explicit_run_id:
        return normalize_identifier(explicit_run_id, "run")

    if orchestration_engine == "airflow" and dag_id and dag_run_id:
        digest = stable_hash({"dag_id": dag_id, "dag_run_id": dag_run_id})[:12]
        return f"af-{normalize_identifier(dag_id, 'dag')[:24]}-{digest}"

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_context_from_path(context_path: str | Path) -> dict:
    payload = load_json(context_path)
    if not isinstance(payload, dict):
        raise ValueError(f"Context at {context_path} is not a JSON object")
    return payload


def _load_context_for_run(run_id: str, lifecycle_cfg: dict) -> tuple[dict, Path]:
    artifacts_dir = _resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg)
    run_dir = _run_dir_for_run_id(artifacts_dir, run_id)
    context_path = _context_path(run_dir)
    if not context_path.exists():
        raise FileNotFoundError(f"No context found for run_id={run_id} at {context_path}")
    return _load_context_from_path(context_path), context_path


def _version_map(manifest: dict) -> dict[str, str]:
    versions = manifest.get("versions", {})
    mapping = {
        "run": versions.get("run_version"),
        "data": versions.get("data_version"),
        "slot1": versions.get("slot1_version"),
        "embedding": versions.get("embedding_version"),
        "discovery": versions.get("discovery_version"),
        "deployment": versions.get("deployment_version"),
    }
    return {key: value for key, value in mapping.items() if value}


def _artifact_refs_for_status(manifest: dict, version_type: str) -> list[dict]:
    artifact_names = {
        "run": {"run_manifest.json", "promotion_report.json", "lifecycle_report.json"},
        "data": set(),
        "slot1": {"slot1_model_report.json", "slot1_horizon_report.json", "slot1_model.joblib", "slot1_model.cbm"},
        "embedding": {"item_embedding_index.json", "item_embeddings.npy"},
        "discovery": {"recommendations.json", "metrics.json", "retrieval_metrics.json"},
        "deployment": {"recommendations.json", "metrics.json", "retrieval_metrics.json"},
    }.get(version_type, set())
    return [artifact for artifact in manifest.get("artifacts", []) if artifact.get("name") in artifact_names]


def _build_active_deployment_payload(manifest: dict, lifecycle_cfg: dict) -> dict:
    slot1_component = dict(manifest.get("components", {}).get("slot1", {}))
    return {
        "deployment_name": lifecycle_cfg.get("deployment", {}).get("name", "local-batch"),
        "updated_at": _utc_now(),
        "run_id": manifest["run_id"],
        "deployment_version": manifest["versions"]["deployment_version"],
        "version_status": "promoted",
        "lineage": dict(manifest.get("lineage", {}).get("version_refs", {})),
        "metrics": manifest.get("metrics", {}),
        "slot1": slot1_component,
        "slot1_model_artifact": slot1_component.get("model_artifact"),
        "embeddings": manifest.get("components", {}).get("embeddings", {}),
        "run_manifest_path": str(Path(manifest["run_dir"]) / "run_manifest.json"),
        "promotion_report_path": str(Path(manifest["run_dir"]) / "promotion_report.json"),
    }


def prepare_context(
    pipeline_config_path: str | Path,
    lifecycle_config_path: str | Path,
    slot1_model_override: str | None = None,
    run_id: str | None = None,
    orchestration_engine: str = "local_cli",
    dag_id: str | None = None,
    dag_run_id: str | None = None,
    attempt: int = 1,
    promote_on_success: bool = False,
) -> dict:
    lifecycle_cfg = load_yaml_config(lifecycle_config_path)
    artifacts_dir = _resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg)
    resolved_run_id = _derive_run_id(run_id, orchestration_engine, dag_id, dag_run_id)
    run_dir = _run_dir_for_run_id(artifacts_dir, resolved_run_id)
    if run_id is None and orchestration_engine != "airflow":
        suffix = 1
        while run_dir.exists():
            candidate_run_id = f"{resolved_run_id}-{suffix}"
            candidate_run_dir = _run_dir_for_run_id(artifacts_dir, candidate_run_id)
            if not candidate_run_dir.exists():
                resolved_run_id = candidate_run_id
                run_dir = candidate_run_dir
                break
            suffix += 1
    run_dir.mkdir(parents=True, exist_ok=True)

    context_path = _context_path(run_dir)
    existing = _load_context_from_path(context_path) if context_path.exists() else None
    created_at = existing.get("created_at") if existing else _utc_now()
    context = {
        "run_id": resolved_run_id,
        "created_at": created_at,
        "pipeline_config_path": str(Path(pipeline_config_path).resolve()),
        "lifecycle_config_path": str(Path(lifecycle_config_path).resolve()),
        "slot1_model_override": slot1_model_override,
        "artifacts_dir": str(artifacts_dir),
        "run_dir": str(run_dir),
        "context_path": str(context_path),
        "orchestration": {
            "engine": orchestration_engine,
            "dag_id": dag_id,
            "dag_run_id": dag_run_id,
            "task_attempt": int(attempt),
            "source": "airflow" if orchestration_engine == "airflow" else "cli",
            "promote_on_success": bool(promote_on_success),
        },
    }
    write_json(context_path, context)
    return {
        "run_id": resolved_run_id,
        "context_path": str(context_path),
    }


def run_pipeline_task(context_path: str | Path) -> dict:
    context = _load_context_from_path(context_path)
    run_dir = Path(context["run_dir"]).resolve()
    summary_path = _pipeline_summary_path(run_dir)
    if summary_path.exists():
        summary = load_json(summary_path)
        if isinstance(summary, dict):
            return {
                "run_id": context["run_id"],
                "pipeline_summary_path": str(summary_path),
            }

    summary = run_pipeline(
        str(context["pipeline_config_path"]),
        slot1_model_override=context.get("slot1_model_override"),
        run_id=str(context["run_id"]),
    )
    write_json(summary_path, summary)
    return {
        "run_id": context["run_id"],
        "pipeline_summary_path": str(summary_path),
    }


def build_manifest_task(run_id: str, lifecycle_config_path: str | Path) -> dict:
    lifecycle_cfg = load_yaml_config(lifecycle_config_path)
    registry_paths = resolve_registry_paths(_resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg), lifecycle_cfg)
    context, _ = _load_context_for_run(run_id, lifecycle_cfg)
    run_dir = Path(context["run_dir"]).resolve()
    summary_path = _pipeline_summary_path(run_dir)
    if not summary_path.exists():
        raise FileNotFoundError(f"No pipeline summary found for run_id={run_id} at {summary_path}")

    pipeline_summary = load_json(summary_path)
    if not isinstance(pipeline_summary, dict):
        raise ValueError(f"Pipeline summary at {summary_path} is not a JSON object")

    pipeline_cfg = load_yaml_config(context["pipeline_config_path"])
    manifest_path = _manifest_path(run_dir)
    existing_manifest = load_json(manifest_path) if manifest_path.exists() else None
    active_deployment = load_active_deployment(registry_paths)
    base_status = "bootstrap_candidate" if active_deployment is None else "candidate"
    if isinstance(existing_manifest, dict):
        promotion_status = str(existing_manifest.get("promotion_status", base_status))
    else:
        promotion_status = base_status

    manifest = build_run_manifest(
        pipeline_summary=pipeline_summary,
        pipeline_cfg=pipeline_cfg,
        lifecycle_cfg=lifecycle_cfg,
        pipeline_config_path=context["pipeline_config_path"],
        lifecycle_config_path=context["lifecycle_config_path"],
        context=context,
        promotion_status=promotion_status,
    )
    write_json(manifest_path, manifest)
    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
    }


def validate_metrics_task(run_id: str, lifecycle_config_path: str | Path) -> dict:
    lifecycle_cfg = load_yaml_config(lifecycle_config_path)
    registry_paths = resolve_registry_paths(_resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg), lifecycle_cfg)
    manifest_result = build_manifest_task(run_id, lifecycle_config_path)
    manifest_path = Path(manifest_result["manifest_path"]).resolve()
    manifest = load_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError(f"Run manifest at {manifest_path} is not a JSON object")

    active_deployment = load_active_deployment(registry_paths)
    report = evaluate_promotion(manifest, lifecycle_cfg, active_deployment)
    if manifest.get("promotion_status") != "promoted":
        manifest["promotion_status"] = report["validation_status"]
        write_json(manifest_path, manifest)

    report_path = manifest_path.parent / "promotion_report.json"
    write_json(report_path, report)
    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "promotion_report_path": str(report_path),
        "decision": report["decision"],
        "all_checks_passed": report["all_checks_passed"],
    }


def register_versions_task(run_id: str, lifecycle_config_path: str | Path) -> dict:
    lifecycle_cfg = load_yaml_config(lifecycle_config_path)
    artifacts_dir = _resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg)
    registry_paths = resolve_registry_paths(artifacts_dir, lifecycle_cfg)
    context, _ = _load_context_for_run(run_id, lifecycle_cfg)
    run_dir = _run_dir_for_run_id(artifacts_dir, run_id)
    manifest_path = _manifest_path(run_dir)
    report_path = _promotion_report_path(run_dir)

    if not manifest_path.exists() or not report_path.exists():
        validate_metrics_task(run_id, lifecycle_config_path)

    manifest = load_json(manifest_path)
    report = load_json(report_path)
    if not isinstance(manifest, dict) or not isinstance(report, dict):
        raise ValueError(f"Lifecycle artifacts for run_id={run_id} are invalid")

    version_status = str(report.get("validation_status", "candidate"))
    if manifest.get("promotion_status") != "promoted":
        manifest["promotion_status"] = version_status
        write_json(manifest_path, manifest)

    register_run_event(
        registry_paths=registry_paths,
        run_id=run_id,
        event_type="run_registered",
        attempt=int(context.get("orchestration", {}).get("task_attempt", 1)),
        source=str(context.get("orchestration", {}).get("source", "cli")),
        manifest_path=str(Path(manifest["run_dir"]) / "run_manifest.json"),
        extra={"promotion_status": manifest.get("promotion_status")},
    )
    register_version_records(
        manifest=manifest,
        registry_paths=registry_paths,
        version_status=version_status,
        registered_by="register_versions",
    )

    if version_status == "rejected":
        register_run_event(
            registry_paths=registry_paths,
            run_id=run_id,
            event_type="run_rejected",
            attempt=int(context.get("orchestration", {}).get("task_attempt", 1)),
            source=str(context.get("orchestration", {}).get("source", "cli")),
            manifest_path=str(Path(manifest["run_dir"]) / "run_manifest.json"),
            extra={"decision": report.get("decision")},
        )

    return {
        "run_id": run_id,
        "manifest_path": str(manifest_path),
        "promotion_report_path": str(report_path),
        "run_registry_path": str(registry_paths["run_registry"]),
        "version_registry_path": str(registry_paths["version_registry"]),
        "version_status": version_status,
    }


def promote_candidate_task(
    run_id: str,
    lifecycle_config_path: str | Path,
    apply_promotion: bool = True,
    prerequisites_ready: bool = False,
) -> dict:
    lifecycle_cfg = load_yaml_config(lifecycle_config_path)
    artifacts_dir = _resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg)
    registry_paths = resolve_registry_paths(artifacts_dir, lifecycle_cfg)

    if not prerequisites_ready:
        validate_metrics_task(run_id, lifecycle_config_path)
        register_versions_task(run_id, lifecycle_config_path)

    context, _ = _load_context_for_run(run_id, lifecycle_cfg)
    run_dir = _run_dir_for_run_id(artifacts_dir, run_id)
    manifest_path = _manifest_path(run_dir)
    report_path = _promotion_report_path(run_dir)
    manifest = load_json(manifest_path)
    report = load_json(report_path)
    if not isinstance(manifest, dict) or not isinstance(report, dict):
        raise ValueError(f"Lifecycle artifacts for run_id={run_id} are invalid")

    if not apply_promotion:
        return {
            "run_id": run_id,
            "promotion_report_path": str(report_path),
            "promotion_status": manifest.get("promotion_status"),
            "promotion_applied": False,
            "active_deployment_path": str(registry_paths["active_deployment"]),
        }

    if not bool(report.get("all_checks_passed", False)):
        manifest["promotion_status"] = "rejected"
        report["promotion_applied"] = False
        write_json(manifest_path, manifest)
        write_json(report_path, report)
        register_run_event(
            registry_paths=registry_paths,
            run_id=run_id,
            event_type="run_rejected",
            attempt=int(context.get("orchestration", {}).get("task_attempt", 1)),
            source=str(context.get("orchestration", {}).get("source", "cli")),
            manifest_path=str(Path(manifest["run_dir"]) / "run_manifest.json"),
            extra={"decision": report.get("decision")},
        )
        return {
            "run_id": run_id,
            "promotion_report_path": str(report_path),
            "promotion_status": "rejected",
            "promotion_applied": False,
            "active_deployment_path": str(registry_paths["active_deployment"]),
        }

    active_deployment = load_active_deployment(registry_paths)
    mark_previous_deployment_superseded(registry_paths, active_deployment, run_id)

    lineage = dict(manifest.get("lineage", {}).get("version_refs", {}))
    for version_type, version in _version_map(manifest).items():
        register_version_status_event(
            registry_paths=registry_paths,
            run_id=run_id,
            version_type=version_type,
            version=version,
            version_status="promoted",
            lineage=lineage,
            artifact_refs=_artifact_refs_for_status(manifest, version_type),
            registered_by="promote_candidate",
        )

    manifest["promotion_status"] = "promoted"
    report["promotion_applied"] = True
    report["decision"] = "promoted"
    write_json(manifest_path, manifest)
    write_json(report_path, report)

    active_payload = _build_active_deployment_payload(manifest, lifecycle_cfg)
    write_active_deployment(registry_paths, active_payload)
    register_run_event(
        registry_paths=registry_paths,
        run_id=run_id,
        event_type="run_promoted",
        attempt=int(context.get("orchestration", {}).get("task_attempt", 1)),
        source=str(context.get("orchestration", {}).get("source", "cli")),
        manifest_path=str(Path(manifest["run_dir"]) / "run_manifest.json"),
        extra={"decision": report.get("decision")},
    )
    return {
        "run_id": run_id,
        "promotion_report_path": str(report_path),
        "promotion_status": "promoted",
        "promotion_applied": True,
        "active_deployment_path": str(registry_paths["active_deployment"]),
    }


def publish_report_task(run_id: str, lifecycle_config_path: str | Path) -> dict:
    lifecycle_cfg = load_yaml_config(lifecycle_config_path)
    artifacts_dir = _resolve_artifacts_dir_from_lifecycle_cfg(lifecycle_cfg)
    run_dir = _run_dir_for_run_id(artifacts_dir, run_id)
    manifest_path = _manifest_path(run_dir)
    report_path = _promotion_report_path(run_dir)

    if not manifest_path.exists() or not report_path.exists():
        validate_metrics_task(run_id, lifecycle_config_path)

    manifest = load_json(manifest_path)
    report = load_json(report_path)
    if not isinstance(manifest, dict) or not isinstance(report, dict):
        raise ValueError(f"Lifecycle artifacts for run_id={run_id} are invalid")

    registry_paths = resolve_registry_paths(artifacts_dir, lifecycle_cfg)
    payload = {
        "run_id": run_id,
        "generated_at": _utc_now(),
        "manifest_path": str(manifest_path),
        "promotion_report_path": str(report_path),
        "active_deployment_path": str(registry_paths["active_deployment"]),
        "promotion_status": manifest.get("promotion_status"),
        "decision": report.get("decision"),
        "all_checks_passed": report.get("all_checks_passed"),
        "versions": manifest.get("versions", {}),
        "lineage": manifest.get("lineage", {}),
    }
    report_output_path = _lifecycle_report_path(run_dir)
    write_json(report_output_path, payload)
    return {
        "run_id": run_id,
        "lifecycle_report_path": str(report_output_path),
    }


def run_workflow(
    pipeline_config_path: str | Path,
    lifecycle_config_path: str | Path,
    slot1_model_override: str | None = None,
    run_id: str | None = None,
    orchestration_engine: str = "local_cli",
    dag_id: str | None = None,
    dag_run_id: str | None = None,
    attempt: int = 1,
    promote_on_success: bool = False,
) -> dict:
    context_result = prepare_context(
        pipeline_config_path=pipeline_config_path,
        lifecycle_config_path=lifecycle_config_path,
        slot1_model_override=slot1_model_override,
        run_id=run_id,
        orchestration_engine=orchestration_engine,
        dag_id=dag_id,
        dag_run_id=dag_run_id,
        attempt=attempt,
        promote_on_success=promote_on_success,
    )
    run_pipeline_task(context_result["context_path"])
    validation_result = validate_metrics_task(context_result["run_id"], lifecycle_config_path)
    register_result = register_versions_task(context_result["run_id"], lifecycle_config_path)
    promotion_result = promote_candidate_task(
        context_result["run_id"],
        lifecycle_config_path,
        apply_promotion=promote_on_success,
        prerequisites_ready=True,
    )
    published_result = publish_report_task(context_result["run_id"], lifecycle_config_path)
    return {
        "run_id": context_result["run_id"],
        "context_path": context_result["context_path"],
        "manifest_path": validation_result["manifest_path"],
        "promotion_report_path": validation_result["promotion_report_path"],
        "version_registry_path": register_result["version_registry_path"],
        "promotion_status": promotion_result["promotion_status"],
        "promotion_applied": promotion_result["promotion_applied"],
        "lifecycle_report_path": published_result["lifecycle_report_path"],
    }


def run_pipeline_with_lifecycle(
    pipeline_config_path: str | Path,
    lifecycle_config_path: str | Path,
    slot1_model_override: str | None = None,
    run_id: str | None = None,
) -> dict:
    return run_workflow(
        pipeline_config_path=pipeline_config_path,
        lifecycle_config_path=lifecycle_config_path,
        slot1_model_override=slot1_model_override,
        run_id=run_id,
    )


def build_run_report(run_id: str, lifecycle_config_path: str | Path) -> dict:
    return validate_metrics_task(run_id, lifecycle_config_path)


def promote_run(run_id: str, lifecycle_config_path: str | Path) -> dict:
    return promote_candidate_task(run_id, lifecycle_config_path, apply_promotion=True)
