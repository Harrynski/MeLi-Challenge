from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from src.mlops.contracts import ArtifactRecord, build_version_set, stable_hash


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    return PROJECT_ROOT


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git_command(args: list[str], repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return completed.stdout.strip()


def git_metadata(repo_root: Path) -> dict:
    commit_sha = _run_git_command(["rev-parse", "HEAD"], repo_root)
    branch = _run_git_command(["rev-parse", "--abbrev-ref", "HEAD"], repo_root)
    porcelain = _run_git_command(["status", "--porcelain"], repo_root)
    return {
        "commit_sha": commit_sha,
        "branch": branch,
        "is_dirty": bool(porcelain),
    }


def compute_data_snapshot_signature(paths: list[str | Path], repo_root: Path) -> dict:
    digest = hashlib.sha256()
    files = []

    for raw_path in sorted(Path(path).resolve() for path in paths):
        if not raw_path.exists():
            continue
        stat = raw_path.stat()
        relative_path = _safe_relative_path(raw_path, repo_root)
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\t")
        digest.update(str(int(stat.st_size)).encode("utf-8"))
        digest.update(b"\t")
        digest.update(str(int(stat.st_mtime_ns)).encode("utf-8"))
        digest.update(b"\n")
        files.append(
            {
                "path": relative_path,
                "size_bytes": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }
        )

    return {
        "signature": digest.hexdigest(),
        "file_count": len(files),
        "files": files,
    }


def _collect_artifact_records(
    run_dir: Path,
    artifacts_dir: Path,
    repo_root: Path,
    embeddings_enabled: bool,
    slot1_model_artifact: dict | None,
) -> list[dict]:
    artifact_specs = [
        ("airflow_context.json", run_dir / "airflow_context.json", "workflow_context"),
        ("pipeline_summary.json", run_dir / "pipeline_summary.json", "workflow_context"),
        ("recommendations.json", run_dir / "recommendations.json", "run_snapshot"),
        ("metrics.json", run_dir / "metrics.json", "run_snapshot"),
        ("retrieval_metrics.json", run_dir / "retrieval_metrics.json", "run_snapshot"),
        ("slot1_model_report.json", run_dir / "slot1_model_report.json", "run_snapshot"),
        ("slot1_horizon_report.json", run_dir / "slot1_horizon_report.json", "run_snapshot_optional"),
    ]
    if slot1_model_artifact and bool(slot1_model_artifact.get("created", False)) and slot1_model_artifact.get("path"):
        artifact_path = Path(str(slot1_model_artifact["path"])).resolve()
        artifact_specs.append((artifact_path.name, artifact_path, "run_model_artifact"))
    if embeddings_enabled:
        artifact_specs.extend(
            [
                ("item_embedding_index.json", artifacts_dir / "item_embedding_index.json", "shared_embedding_cache"),
                ("item_embeddings.npy", artifacts_dir / "item_embeddings.npy", "shared_embedding_cache"),
            ]
        )

    artifacts: list[dict] = []
    for name, path, role in artifact_specs:
        if not path.exists():
            continue
        record = ArtifactRecord(
            name=name,
            path=_safe_relative_path(path, repo_root),
            size_bytes=int(path.stat().st_size),
            sha256=sha256_file(path),
            role=role,
        )
        artifacts.append(record.to_dict())
    return artifacts


def _metrics_summary(run_dir: Path) -> dict:
    metrics_payload = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    retrieval_payload = json.loads((run_dir / "retrieval_metrics.json").read_text(encoding="utf-8"))

    metrics_macro = metrics_payload.get("macro", {})
    retrieval_macro = retrieval_payload.get("macro", {})

    return {
        "slot1_hit@1": metrics_macro.get("slot1_hit@1"),
        "hit@4": metrics_macro.get("hit@4"),
        "recall@4": metrics_macro.get("recall@4"),
        "ndcg@4": metrics_macro.get("ndcg@4"),
        "ild@4": metrics_macro.get("ild@4"),
        "candidate_count": retrieval_macro.get("candidate_count"),
        "candidate_recall": retrieval_macro.get("candidate_recall"),
        "best_future_relevant_rank_pre_rerank": retrieval_macro.get("best_future_relevant_rank_pre_rerank"),
        "semantic_candidate_count": retrieval_macro.get("semantic_candidate_count"),
    }


def _slot1_config_payload(pipeline_cfg: dict, active_model: str) -> dict:
    payload = {
        "slot1": pipeline_cfg.get("slot1", {}),
        "slot1_validation": pipeline_cfg.get("slot1_validation", {}),
        "rolling_windows": pipeline_cfg.get("rolling_windows", {}),
    }

    normalized_model = str(active_model or "").strip().lower()
    if normalized_model in {"logistic", "logistic_regression"}:
        payload["slot1_logistic"] = pipeline_cfg.get("slot1_logistic", {})
    elif normalized_model in {"catboost", "catboost_classifier"}:
        payload["slot1_catboost"] = pipeline_cfg.get("slot1_catboost", {})
    return payload


def _normalize_model_artifact(model_artifact: dict | None, repo_root: Path) -> dict:
    payload = {
        "created": False,
        "path": None,
        "format": None,
        "sha256": None,
        "size_bytes": None,
    }
    if not isinstance(model_artifact, dict):
        return payload

    payload.update(
        {
            "created": bool(model_artifact.get("created", False)),
            "format": model_artifact.get("format"),
            "sha256": model_artifact.get("sha256"),
            "size_bytes": model_artifact.get("size_bytes"),
        }
    )
    raw_path = model_artifact.get("path")
    if raw_path:
        payload["path"] = _safe_relative_path(Path(str(raw_path)), repo_root)
    return payload


def build_run_manifest(
    pipeline_summary: dict,
    pipeline_cfg: dict,
    lifecycle_cfg: dict,
    pipeline_config_path: str | Path,
    lifecycle_config_path: str | Path,
    context: dict,
    promotion_status: str,
) -> dict:
    repo_root = project_root()
    run_id = str(pipeline_summary["run_id"])
    artifacts_dir = Path(pipeline_summary["artifacts_dir"]).resolve()
    run_dir = Path(pipeline_summary["run_artifacts_dir"]).resolve()
    pipeline_config_path = Path(pipeline_config_path).resolve()
    lifecycle_config_path = Path(lifecycle_config_path).resolve()

    input_paths = [pipeline_summary["paths"]["catalog_path"], *pipeline_summary["paths"]["user_files"]]
    data_snapshot = compute_data_snapshot_signature(input_paths, repo_root)
    embedding_meta = dict((pipeline_summary.get("embeddings") or {}).get("metadata") or {})
    slot1_model_artifact = _normalize_model_artifact(
        (pipeline_summary.get("slot1") or {}).get("model_artifact"),
        repo_root,
    )
    slot1_report = dict((pipeline_summary.get("slot1") or {}).get("report") or {})
    slot1_report["model_artifact"] = slot1_model_artifact
    embedding_provider_settings_hash = (
        stable_hash(embedding_meta.get("provider_settings", {}))
        if embedding_meta
        else None
    )
    pipeline_config_hash = stable_hash(pipeline_cfg)
    lifecycle_config_hash = stable_hash(lifecycle_cfg)
    slot1_config_hash = stable_hash(
        _slot1_config_payload(
            pipeline_cfg,
            (pipeline_summary.get("slot1") or {}).get("active_model", "heuristic"),
        )
    )

    deployment_name = str(lifecycle_cfg.get("deployment", {}).get("name", "local-batch"))
    versions = build_version_set(
        run_id=run_id,
        deployment_name=deployment_name,
        data_snapshot_signature=data_snapshot["signature"],
        pipeline_config_hash=pipeline_config_hash,
        slot1_active_model=(pipeline_summary.get("slot1") or {}).get("active_model"),
        slot1_config_hash=slot1_config_hash,
        embedding_metadata=embedding_meta if embedding_meta else None,
    ).to_dict()

    artifacts = _collect_artifact_records(
        run_dir=run_dir,
        artifacts_dir=artifacts_dir,
        repo_root=repo_root,
        embeddings_enabled=bool((pipeline_summary.get("embeddings") or {}).get("enabled", False)),
        slot1_model_artifact=slot1_model_artifact,
    )

    lineage = {
        "version_refs": versions,
        "data_snapshot_signature": data_snapshot["signature"],
        "config_hashes": {
            "pipeline_config_hash": pipeline_config_hash,
            "lifecycle_config_hash": lifecycle_config_hash,
            "slot1_config_hash": slot1_config_hash,
            "embedding_provider_settings_hash": embedding_provider_settings_hash,
        },
    }

    return {
        "run_id": run_id,
        "created_at": _utc_now(),
        "promotion_status": promotion_status,
        "run_dir": _safe_relative_path(run_dir, repo_root),
        "artifacts_dir": _safe_relative_path(artifacts_dir, repo_root),
        "git": git_metadata(repo_root),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "requirements_sha256": sha256_file(repo_root / "requirements.txt") if (repo_root / "requirements.txt").exists() else None,
        },
        "configs": {
            "pipeline_config_path": _safe_relative_path(pipeline_config_path, repo_root),
            "pipeline_config_sha256": sha256_file(pipeline_config_path),
            "pipeline_config_hash": pipeline_config_hash,
            "lifecycle_config_path": _safe_relative_path(lifecycle_config_path, repo_root),
            "lifecycle_config_sha256": sha256_file(lifecycle_config_path),
            "lifecycle_config_hash": lifecycle_config_hash,
            "slot1_config_hash": slot1_config_hash,
            "embedding_provider_settings_hash": embedding_provider_settings_hash,
        },
        "orchestration": dict(context.get("orchestration", {})),
        "data_snapshot": data_snapshot,
        "versions": versions,
        "lineage": lineage,
        "components": {
            "slot1": {
                "requested_model": (pipeline_summary.get("slot1") or {}).get("requested_model"),
                "active_model": (pipeline_summary.get("slot1") or {}).get("active_model"),
                "model_artifact": slot1_model_artifact,
                "report": slot1_report,
            },
            "embeddings": {
                "enabled": bool((pipeline_summary.get("embeddings") or {}).get("enabled", False)),
                "scope": (pipeline_summary.get("embeddings") or {}).get("scope"),
                "catalog_item_count": (pipeline_summary.get("embeddings") or {}).get("catalog_item_count"),
                "full_catalog_item_count": (pipeline_summary.get("embeddings") or {}).get("full_catalog_item_count"),
                "provider": embedding_meta.get("provider"),
                "model_name": embedding_meta.get("model_name"),
                "item_count": embedding_meta.get("item_count"),
                "embedding_dimension": embedding_meta.get("embedding_dimension"),
                "catalog_signature": embedding_meta.get("catalog_signature"),
                "provider_settings_hash": embedding_provider_settings_hash,
                "metadata": embedding_meta or None,
            },
        },
        "metrics": _metrics_summary(run_dir),
        "artifacts": artifacts,
    }


def write_json(path: str | Path, payload: dict | list) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> dict | list:
    return json.loads(Path(path).read_text(encoding="utf-8"))
