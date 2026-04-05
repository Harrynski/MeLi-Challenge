from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_registry_paths(artifacts_dir: str | Path, lifecycle_cfg: dict) -> dict[str, Path]:
    artifacts_path = Path(artifacts_dir).resolve()
    paths_cfg = lifecycle_cfg.get("paths", {})

    registry_dir = Path(paths_cfg.get("registry_dir", "mlops"))
    if not registry_dir.is_absolute():
        registry_dir = artifacts_path / registry_dir

    run_registry = Path(paths_cfg.get("run_registry_file", "run_registry.jsonl"))
    if not run_registry.is_absolute():
        run_registry = registry_dir / run_registry

    version_registry = Path(paths_cfg.get("version_registry_file", "version_registry.jsonl"))
    if not version_registry.is_absolute():
        version_registry = registry_dir / version_registry

    active_deployment = Path(paths_cfg.get("active_deployment_file", "active_deployment.json"))
    if not active_deployment.is_absolute():
        active_deployment = registry_dir / active_deployment

    registry_dir.mkdir(parents=True, exist_ok=True)
    return {
        "registry_dir": registry_dir,
        "run_registry": run_registry,
        "version_registry": version_registry,
        "active_deployment": active_deployment,
    }


def append_jsonl(path: str | Path, record: dict) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    in_path = Path(path)
    if not in_path.exists():
        return []
    rows = []
    for line in in_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rows.append(json.loads(stripped))
    return rows


def append_unique_jsonl(path: str | Path, record: dict) -> bool:
    event_id = str(record.get("event_id", "")).strip()
    if not event_id:
        raise ValueError("Registry record is missing event_id")

    existing = read_jsonl(path)
    if any(row.get("event_id") == event_id for row in existing):
        return False

    append_jsonl(path, record)
    return True


def _artifact_refs_for_version(manifest: dict, version_type: str) -> list[dict]:
    artifacts = manifest.get("artifacts", [])
    selected_names = {
        "run": {"run_manifest.json", "promotion_report.json", "lifecycle_report.json"},
        "slot1": {"slot1_model_report.json", "slot1_horizon_report.json", "slot1_model.joblib", "slot1_model.cbm"},
        "embedding": {"item_embedding_index.json", "item_embeddings.npy"},
        "discovery": {"recommendations.json", "metrics.json", "retrieval_metrics.json"},
        "deployment": {"recommendations.json", "metrics.json", "retrieval_metrics.json"},
        "data": set(),
    }.get(version_type, set())

    refs = [artifact for artifact in artifacts if artifact.get("name") in selected_names]
    if version_type == "run":
        refs.extend(
            [
                {"name": "run_manifest.json", "path": str(Path(manifest["run_dir"]) / "run_manifest.json")},
                {"name": "promotion_report.json", "path": str(Path(manifest["run_dir"]) / "promotion_report.json")},
                {"name": "lifecycle_report.json", "path": str(Path(manifest["run_dir"]) / "lifecycle_report.json")},
            ]
        )
    return refs


def register_run_event(
    registry_paths: dict[str, Path],
    run_id: str,
    event_type: str,
    attempt: int,
    source: str,
    manifest_path: str,
    extra: dict | None = None,
) -> bool:
    record = {
        "event_id": f"{event_type}:{run_id}",
        "event_type": event_type,
        "recorded_at": _utc_now(),
        "run_id": run_id,
        "attempt": int(attempt),
        "source": str(source),
        "manifest_path": manifest_path,
    }
    if extra:
        record.update(extra)
    return append_unique_jsonl(registry_paths["run_registry"], record)


def register_version_records(
    manifest: dict,
    registry_paths: dict[str, Path],
    version_status: str,
    registered_by: str,
) -> None:
    versions = manifest.get("versions", {})
    lineage = dict(manifest.get("lineage", {}).get("version_refs", {}))
    version_map = {
        "run": versions.get("run_version"),
        "data": versions.get("data_version"),
        "slot1": versions.get("slot1_version"),
        "embedding": versions.get("embedding_version"),
        "discovery": versions.get("discovery_version"),
        "deployment": versions.get("deployment_version"),
    }

    for version_type, version in version_map.items():
        if not version:
            continue
        record = {
            "event_id": f"version_registered:{version_type}:{version}",
            "event_type": "version_registered",
            "recorded_at": _utc_now(),
            "run_id": manifest["run_id"],
            "version_type": version_type,
            "version": version,
            "version_status": version_status,
            "lineage": lineage,
            "artifact_refs": _artifact_refs_for_version(manifest, version_type),
            "registered_by": registered_by,
        }
        append_unique_jsonl(registry_paths["version_registry"], record)


def register_version_status_event(
    registry_paths: dict[str, Path],
    run_id: str,
    version_type: str,
    version: str,
    version_status: str,
    lineage: dict,
    artifact_refs: list[dict],
    registered_by: str,
) -> bool:
    record = {
        "event_id": f"version_{version_status}:{version_type}:{version}",
        "event_type": f"version_{version_status}",
        "recorded_at": _utc_now(),
        "run_id": run_id,
        "version_type": version_type,
        "version": version,
        "version_status": version_status,
        "lineage": lineage,
        "artifact_refs": artifact_refs,
        "registered_by": registered_by,
    }
    return append_unique_jsonl(registry_paths["version_registry"], record)


def mark_previous_deployment_superseded(
    registry_paths: dict[str, Path],
    active_deployment: dict | None,
    current_run_id: str,
) -> bool:
    if not active_deployment:
        return False

    previous_version = str(active_deployment.get("deployment_version", "")).strip()
    if not previous_version:
        return False
    if str(active_deployment.get("run_id")) == str(current_run_id):
        return False

    return register_version_status_event(
        registry_paths=registry_paths,
        run_id=str(active_deployment.get("run_id")),
        version_type="deployment",
        version=previous_version,
        version_status="superseded",
        lineage=dict(active_deployment.get("lineage", {})),
        artifact_refs=[],
        registered_by="promote_candidate",
    )


def load_active_deployment(registry_paths: dict[str, Path]) -> dict | None:
    path = registry_paths["active_deployment"]
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_active_deployment(registry_paths: dict[str, Path], payload: dict) -> None:
    path = registry_paths["active_deployment"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
