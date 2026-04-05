from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass


def _normalize_version_segment(value: object, fallback: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        raw = fallback

    cleaned = []
    for ch in raw:
        if ch.isalnum() or ch in {"-", "_", "."}:
            cleaned.append(ch)
        else:
            cleaned.append("_")
    normalized = "".join(cleaned).strip("_")
    return normalized or fallback


def normalize_identifier(value: object, fallback: str) -> str:
    return _normalize_version_segment(value, fallback)


def stable_json_dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_hash(value: object) -> str:
    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


@dataclass
class VersionSet:
    run_version: str
    data_version: str
    slot1_version: str
    embedding_version: str | None
    discovery_version: str
    deployment_version: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ArtifactRecord:
    name: str
    path: str
    size_bytes: int
    sha256: str
    role: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_version_set(
    run_id: str,
    deployment_name: str,
    data_snapshot_signature: str,
    pipeline_config_hash: str,
    slot1_active_model: object,
    slot1_config_hash: str,
    embedding_metadata: dict | None,
) -> VersionSet:
    active_model = _normalize_version_segment(slot1_active_model, "heuristic")
    data_prefix = str(data_snapshot_signature or "").strip()[:8] or "no_data"
    pipeline_prefix = str(pipeline_config_hash or "").strip()[:8] or "no_config"
    slot1_prefix = str(slot1_config_hash or "").strip()[:8] or "no_slot1_cfg"
    embedding_version = None

    if embedding_metadata:
        provider = _normalize_version_segment(embedding_metadata.get("provider"), "unknown_provider")
        model_name = _normalize_version_segment(embedding_metadata.get("model_name"), "unknown_model")
        signature_prefix = str(embedding_metadata.get("catalog_signature", "")).strip()[:8] or "no_signature"
        provider_settings_hash = stable_hash(embedding_metadata.get("provider_settings", {}))[:8]
        embedding_version = f"embeddings/{provider}/{model_name}/{signature_prefix}/{provider_settings_hash}"

    return VersionSet(
        run_version=f"run/{run_id}",
        data_version=f"data/{data_prefix}",
        slot1_version=f"slot1/{active_model}/{data_prefix}/{slot1_prefix}",
        embedding_version=embedding_version,
        discovery_version=f"discovery/{pipeline_prefix}",
        deployment_version=f"deployment/{_normalize_version_segment(deployment_name, 'local-batch')}/{run_id}",
    )
