from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


COMPONENT_WEIGHT_KEYS = (
    "w_behavior",
    "w_content",
    "w_price",
    "w_quality",
    "w_freshness",
)
SEMANTIC_FEATURE_WEIGHT_KEYS = (
    "sim_user_embedding",
    "sim_buy_embedding",
    "sim_view_embedding",
    "sim_recent_buys_max",
    "sim_recent_views_max",
    "sim_recent_interactions_mean",
    "semantic_similarity",
)

LEGACY_COMPONENT_DEFAULTS = {
    "w_behavior": 0.40,
    "w_content": 0.25,
    "w_price": 0.15,
    "w_quality": 0.15,
    "w_freshness": 0.05,
}
LEGACY_SEMANTIC_FEATURE_WEIGHTS = {
    "sim_user_embedding": 0.28,
    "sim_buy_embedding": 0.20,
    "sim_view_embedding": 0.10,
    "sim_recent_buys_max": 0.18,
    "sim_recent_views_max": 0.12,
    "sim_recent_interactions_mean": 0.07,
    "semantic_similarity": 0.05,
}
DEFAULT_CONTENT_BLEND_WEIGHT = 0.45


@dataclass(frozen=True)
class DiscoveryWeightProfile:
    mode: str
    source: str
    component_weights: dict[str, float]
    semantic_feature_weights: dict[str, float]
    content_blend_weight: float
    metadata: dict[str, Any]


def _canonical_provider_name(provider: str | None) -> str:
    name = str(provider or "").strip().lower()
    aliases = {
        "openai": "openai_compatible",
        "openai_api": "openai_compatible",
        "openai_compatible": "openai_compatible",
        "sentence-transformers": "sentence_transformers",
        "sentence_transformers": "sentence_transformers",
        "tfidf": "tfidf_svd",
        "tfidf_svd": "tfidf_svd",
    }
    return aliases.get(name, name)


def _raw_rolling_windows_cfg(cfg: dict) -> dict:
    rolling_cfg = cfg.get("rolling_windows", {})
    if isinstance(rolling_cfg, dict) and rolling_cfg:
        return rolling_cfg
    legacy_cfg = cfg.get("slot1_supervised", {})
    if isinstance(legacy_cfg, dict):
        return legacy_cfg
    return {}


def _configured_horizon_days(cfg: dict) -> int:
    raw_cfg = _raw_rolling_windows_cfg(cfg)
    return int(raw_cfg.get("label_horizon_days", 28))


def _coerce_nonnegative_float(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a numeric value; got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite; got {value!r}")
    if number < 0:
        raise ValueError(f"{field_name} must be non-negative; got {value!r}")
    return number


def _coerce_unit_interval(value: Any, field_name: str) -> float:
    number = _coerce_nonnegative_float(value, field_name)
    if number > 1:
        raise ValueError(f"{field_name} must be in [0,1]; got {value!r}")
    return number


def _normalize_weight_map(
    weights: Mapping[str, Any],
    keys: tuple[str, ...],
    field_name: str,
) -> dict[str, float]:
    normalized: dict[str, float] = {}
    for key in keys:
        if key not in weights:
            raise ValueError(f"{field_name} is missing required key '{key}'")
        normalized[key] = _coerce_nonnegative_float(weights[key], f"{field_name}.{key}")
    total = float(sum(normalized.values()))
    if total <= 0:
        raise ValueError(f"{field_name} must sum to a positive value")
    return {key: value / total for key, value in normalized.items()}


def _legacy_component_weights_from_cfg(cfg: dict) -> dict[str, float]:
    discovery_cfg = cfg.get("discovery", {})
    return {
        key: float(discovery_cfg.get(key, default))
        for key, default in LEGACY_COMPONENT_DEFAULTS.items()
    }


def _legacy_content_blend_from_cfg(cfg: dict) -> float:
    value = float(cfg.get("embeddings", {}).get("content_blend_weight", DEFAULT_CONTENT_BLEND_WEIGHT))
    return max(0.0, min(1.0, value))


def _resolve_artifact_path(
    cfg: dict,
    artifacts_dir: str | Path | None,
    configured_path: str | None,
) -> Path:
    raw_path = str(configured_path or "").strip() or "artifacts/discovery_weights.json"
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if artifacts_dir is not None:
        return Path(artifacts_dir) / path
    cfg_artifacts = Path(cfg.get("paths", {}).get("artifacts_dir", "artifacts"))
    return cfg_artifacts / path


def _load_json_payload(path: Path) -> dict:
    if not path.exists():
        raise ValueError(
            "discovery_weights.mode=learned requires an existing artifact at "
            f"'{path}'. Run run_discovery_tuning.py first or switch to static mode."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read discovery weight artifact at '{path}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Discovery weight artifact at '{path}' must be a JSON object")
    return payload


def _resolve_weights_from_payload(
    payload: Mapping[str, Any],
    *,
    field_name: str,
) -> tuple[dict[str, float], dict[str, float], float]:
    raw_weights = payload.get("weights", payload)
    if not isinstance(raw_weights, Mapping):
        raise ValueError(f"{field_name}.weights must be an object")

    raw_component = raw_weights.get("component_weights", {})
    raw_semantic = raw_weights.get("semantic_feature_weights", {})
    raw_blend = raw_weights.get("content_blend_weight", DEFAULT_CONTENT_BLEND_WEIGHT)
    if not isinstance(raw_component, Mapping):
        raise ValueError(f"{field_name}.weights.component_weights must be an object")
    if not isinstance(raw_semantic, Mapping):
        raise ValueError(f"{field_name}.weights.semantic_feature_weights must be an object")

    component_weights = _normalize_weight_map(raw_component, COMPONENT_WEIGHT_KEYS, f"{field_name}.weights.component_weights")
    semantic_weights = _normalize_weight_map(
        raw_semantic,
        SEMANTIC_FEATURE_WEIGHT_KEYS,
        f"{field_name}.weights.semantic_feature_weights",
    )
    content_blend_weight = _coerce_unit_interval(raw_blend, f"{field_name}.weights.content_blend_weight")
    return component_weights, semantic_weights, content_blend_weight


def legacy_runtime_discovery_weight_profile(cfg: dict) -> DiscoveryWeightProfile:
    return DiscoveryWeightProfile(
        mode="static",
        source="legacy_defaults",
        component_weights=_legacy_component_weights_from_cfg(cfg),
        semantic_feature_weights=dict(LEGACY_SEMANTIC_FEATURE_WEIGHTS),
        content_blend_weight=_legacy_content_blend_from_cfg(cfg),
        metadata={"compatibility": "legacy"},
    )


def resolve_static_discovery_weight_profile(cfg: dict) -> DiscoveryWeightProfile:
    block = cfg.get("discovery_weights", {})
    if not isinstance(block, Mapping) or not block:
        return DiscoveryWeightProfile(
            mode="static",
            source="legacy_discovery_config",
            component_weights=dict(_normalize_weight_map(_legacy_component_weights_from_cfg(cfg), COMPONENT_WEIGHT_KEYS, "discovery")),
            semantic_feature_weights=dict(LEGACY_SEMANTIC_FEATURE_WEIGHTS),
            content_blend_weight=_legacy_content_blend_from_cfg(cfg),
            metadata={"compatibility": "normalized_static_view"},
        )

    raw_component = block.get("component_weights", _legacy_component_weights_from_cfg(cfg))
    raw_semantic = block.get("semantic_feature_weights", LEGACY_SEMANTIC_FEATURE_WEIGHTS)
    if not isinstance(raw_component, Mapping):
        raise ValueError("discovery_weights.component_weights must be an object")
    if not isinstance(raw_semantic, Mapping):
        raise ValueError("discovery_weights.semantic_feature_weights must be an object")

    component_weights = _normalize_weight_map(raw_component, COMPONENT_WEIGHT_KEYS, "discovery_weights.component_weights")
    semantic_weights = _normalize_weight_map(
        raw_semantic,
        SEMANTIC_FEATURE_WEIGHT_KEYS,
        "discovery_weights.semantic_feature_weights",
    )
    content_blend_weight = _coerce_unit_interval(
        block.get("content_blend_weight", _legacy_content_blend_from_cfg(cfg)),
        "discovery_weights.content_blend_weight",
    )

    return DiscoveryWeightProfile(
        mode="static",
        source="discovery_weights_static",
        component_weights=component_weights,
        semantic_feature_weights=semantic_weights,
        content_blend_weight=content_blend_weight,
        metadata={"compatibility": "static"},
    )


def _validate_learned_compatibility(cfg: dict, payload: Mapping[str, Any], path: Path) -> None:
    artifact_config = payload.get("config", {})
    if not isinstance(artifact_config, Mapping):
        raise ValueError(f"Discovery weight artifact '{path}' has invalid config metadata")

    expected_provider = _canonical_provider_name(cfg.get("embeddings", {}).get("provider", "tfidf_svd"))
    expected_horizon_days = _configured_horizon_days(cfg)

    artifact_provider = artifact_config.get("embeddings_provider")
    if artifact_provider is not None:
        artifact_provider = _canonical_provider_name(str(artifact_provider))
        if artifact_provider != expected_provider:
            raise ValueError(
                "Discovery learned weights were tuned for a different embedding provider "
                f"('{artifact_provider}' vs '{expected_provider}')."
            )

    artifact_horizon = artifact_config.get("label_horizon_days")
    if artifact_horizon is not None and int(artifact_horizon) != int(expected_horizon_days):
        raise ValueError(
            "Discovery learned weights were tuned for a different horizon "
            f"({artifact_horizon} vs {expected_horizon_days})."
        )


def resolve_runtime_discovery_weight_profile(
    cfg: dict,
    artifacts_dir: str | Path | None = None,
) -> DiscoveryWeightProfile:
    block = cfg.get("discovery_weights", {})
    if not isinstance(block, Mapping) or not block:
        return legacy_runtime_discovery_weight_profile(cfg)

    mode = str(block.get("mode", "static")).strip().lower()
    if mode == "static":
        return resolve_static_discovery_weight_profile(cfg)
    if mode != "learned":
        raise ValueError("discovery_weights.mode must be one of: static, learned")

    path = _resolve_artifact_path(
        cfg=cfg,
        artifacts_dir=artifacts_dir,
        configured_path=block.get("learned_weights_path"),
    )
    payload = _load_json_payload(path)
    _validate_learned_compatibility(cfg, payload, path)
    component_weights, semantic_weights, content_blend_weight = _resolve_weights_from_payload(
        payload,
        field_name="discovery_weights_artifact",
    )
    return DiscoveryWeightProfile(
        mode="learned",
        source=str(path.resolve()),
        component_weights=component_weights,
        semantic_feature_weights=semantic_weights,
        content_blend_weight=content_blend_weight,
        metadata={
            "artifact_path": str(path.resolve()),
            "artifact_version": payload.get("version"),
            "artifact_generated_at": payload.get("generated_at"),
            "artifact_run_id": payload.get("run_id"),
            "artifact_config": payload.get("config", {}),
            "artifact_metrics": payload.get("metrics", {}),
        },
    )


def discovery_weight_profile_to_dict(profile: DiscoveryWeightProfile) -> dict:
    return {
        "mode": profile.mode,
        "source": profile.source,
        "component_weights": {key: float(profile.component_weights[key]) for key in COMPONENT_WEIGHT_KEYS},
        "semantic_feature_weights": {
            key: float(profile.semantic_feature_weights[key]) for key in SEMANTIC_FEATURE_WEIGHT_KEYS
        },
        "content_blend_weight": float(profile.content_blend_weight),
        "metadata": dict(profile.metadata),
    }
