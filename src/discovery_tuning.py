from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.discovery import build_user_intent, mmr_rerank_topk, retrieve_candidates, score_discovery_candidates
from src.discovery_weights import (
    COMPONENT_WEIGHT_KEYS,
    SEMANTIC_FEATURE_WEIGHT_KEYS,
    DiscoveryWeightProfile,
    discovery_weight_profile_to_dict,
    resolve_static_discovery_weight_profile,
)
from src.embeddings import ItemEmbeddingStore, build_user_embedding_profile, ensure_item_embeddings
from src.eval import aggregate_metrics, analyze_candidate_pool, eval_slots_2_5, split_train_eval
from src.io_utils import load_catalog_ndjson, load_user_events, prepare_catalog_features
from src.pipeline import _load_cfg, _resolve_embedding_scope_catalog
from src.rolling_windows import build_forward_chaining_folds, build_rolling_window_snapshots, resolve_rolling_windows_cfg


@dataclass(frozen=True)
class _CandidateProfile:
    label: str
    profile: DiscoveryWeightProfile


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


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _fill_top_quality(
    current_ids: list[int],
    catalog_df: pd.DataFrame,
    exclude_ids: set[int],
    k: int,
) -> list[int]:
    ids = list(current_ids)
    if len(ids) >= k:
        return ids[:k]

    quality = catalog_df.sort_values("quality_prior", ascending=False)["item_id"].astype(int).tolist()
    for item_id in quality:
        if item_id in exclude_ids or item_id in ids:
            continue
        ids.append(item_id)
        if len(ids) >= k:
            break
    return ids


def _subset_item_store(item_store: ItemEmbeddingStore, allowed_item_ids: list[int]) -> ItemEmbeddingStore:
    item_ids = [int(item_id) for item_id in allowed_item_ids if int(item_id) in item_store.item_to_row]
    if not item_ids:
        embeddings = np.zeros((0, item_store.dim), dtype=np.float32)
        return ItemEmbeddingStore(item_ids=np.asarray([], dtype=np.int64), embeddings=embeddings, metadata=dict(item_store.metadata))
    rows = [item_store.item_to_row[item_id] for item_id in item_ids]
    embeddings = item_store.embeddings[np.asarray(rows, dtype=int)]
    return ItemEmbeddingStore(
        item_ids=np.asarray(item_ids, dtype=np.int64),
        embeddings=embeddings,
        metadata=dict(item_store.metadata),
    )


def _sample_simplex(rng: np.random.Generator, n_dims: int) -> dict[str, float]:
    values = rng.dirichlet(np.ones(n_dims, dtype=np.float64)).tolist()
    return {str(idx): float(value) for idx, value in enumerate(values)}


def _build_candidate_profiles(cfg: dict, base_profile: DiscoveryWeightProfile) -> list[_CandidateProfile]:
    tuning_cfg = cfg.get("discovery_tuning", {})
    search_cfg = tuning_cfg.get("search", {})
    num_trials = max(0, int(search_cfg.get("num_trials", 64)))
    seed = int(search_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    candidates = [_CandidateProfile(label="baseline", profile=base_profile)]
    for idx in range(num_trials):
        component_vector = _sample_simplex(rng, len(COMPONENT_WEIGHT_KEYS))
        semantic_vector = _sample_simplex(rng, len(SEMANTIC_FEATURE_WEIGHT_KEYS))
        component_weights = {
            key: float(component_vector[str(position)])
            for position, key in enumerate(COMPONENT_WEIGHT_KEYS)
        }
        semantic_weights = {
            key: float(semantic_vector[str(position)])
            for position, key in enumerate(SEMANTIC_FEATURE_WEIGHT_KEYS)
        }
        candidates.append(
            _CandidateProfile(
                label=f"candidate_{idx + 1}",
                profile=DiscoveryWeightProfile(
                    mode="learned_candidate",
                    source=f"search_trial_{idx + 1}",
                    component_weights=component_weights,
                    semantic_feature_weights=semantic_weights,
                    content_blend_weight=float(base_profile.content_blend_weight),
                    metadata={"trial_index": int(idx + 1), "seed": seed},
                ),
            )
        )
    return candidates


def _evaluate_profile_on_snapshot(
    *,
    snapshot: dict[str, Any],
    cfg: dict,
    catalog_df: pd.DataFrame,
    item_store: ItemEmbeddingStore,
    profile: DiscoveryWeightProfile,
    eval_cfg: dict,
) -> tuple[dict, dict]:
    cutoff_date = str(snapshot["cutoff_date"])
    per_user_snapshot = snapshot["per_user"]
    ref_date = pd.to_datetime(cutoff_date)

    scoped_catalog_df = _resolve_embedding_scope_catalog(
        full_catalog_df=catalog_df,
        per_user=per_user_snapshot,
        cutoff=cutoff_date,
        cfg=cfg,
    )
    snapshot_item_store = _subset_item_store(
        item_store=item_store,
        allowed_item_ids=scoped_catalog_df["item_id"].astype(int).tolist(),
    )

    metric_rows: list[dict] = []
    retrieval_rows: list[dict] = []
    for user_id, user_data in per_user_snapshot.items():
        user_train = user_data.get("train", pd.DataFrame())
        user_eval = user_data.get("eval", pd.DataFrame())

        intent = build_user_intent(user_train, catalog_df, ref_date=ref_date, cfg=cfg)
        embedding_profile = build_user_embedding_profile(
            user_events_df=user_train,
            ref_date=ref_date,
            item_store=snapshot_item_store,
            cfg=cfg,
        )
        candidates = retrieve_candidates(
            user_id=user_id,
            user_train_df=user_train,
            catalog_df=catalog_df,
            intent=intent,
            cfg=cfg,
            item_store=snapshot_item_store,
            embedding_profile=embedding_profile,
        )
        scored = score_discovery_candidates(
            candidates_df=candidates,
            intent=intent,
            user_train_df=user_train,
            catalog_df=catalog_df,
            cfg=cfg,
            item_store=snapshot_item_store,
            embedding_profile=embedding_profile,
            weight_profile=profile,
        )
        reranked = mmr_rerank_topk(scored_df=scored, catalog_df=catalog_df, k=4, cfg=cfg)
        discovery_items = reranked["item_id"].astype(int).tolist() if not reranked.empty else []
        discovery_items = _fill_top_quality(
            current_ids=discovery_items,
            catalog_df=catalog_df,
            exclude_ids=set(intent.get("bought_items", set())),
            k=4,
        )

        slot_metrics = eval_slots_2_5(discovery_items, user_eval, eval_cfg)
        retrieval_metrics = analyze_candidate_pool(candidates, scored, user_eval)
        metric_rows.append({"user_id": user_id, **slot_metrics})
        retrieval_rows.append({"user_id": user_id, **retrieval_metrics})

    macro_metrics = aggregate_metrics(metric_rows).get("macro", {})
    macro_retrieval = aggregate_metrics(retrieval_rows).get("macro", {})
    return macro_metrics, macro_retrieval


def _candidate_summary(scores: list[dict]) -> dict[str, float | None]:
    if not scores:
        return {
            "ndcg@4": None,
            "hit@4": None,
            "recall@4": None,
            "ild@4": None,
            "candidate_recall": None,
        }
    frame = pd.DataFrame(scores)
    return {
        "ndcg@4": float(frame["ndcg@4"].mean()) if "ndcg@4" in frame else None,
        "hit@4": float(frame["hit@4"].mean()) if "hit@4" in frame else None,
        "recall@4": float(frame["recall@4"].mean()) if "recall@4" in frame else None,
        "ild@4": float(frame["ild@4"].mean()) if "ild@4" in frame else None,
        "candidate_recall": float(frame["candidate_recall"].mean()) if "candidate_recall" in frame else None,
    }


def _passes_guardrails(summary: dict, baseline: dict, max_recall_regression: float, min_ild_absolute: float) -> bool:
    summary_recall = summary.get("candidate_recall")
    baseline_recall = baseline.get("candidate_recall")
    summary_ild = summary.get("ild@4")
    if summary_recall is None or baseline_recall is None or summary_ild is None:
        return False
    if float(summary_recall) < float(baseline_recall) - float(max_recall_regression):
        return False
    if float(summary_ild) < float(min_ild_absolute):
        return False
    return True


def _select_best_candidate(
    candidates: list[dict],
    *,
    max_candidate_recall_regression: float,
    min_ild_absolute: float,
) -> dict:
    baseline = next(candidate for candidate in candidates if candidate["label"] == "baseline")
    eligible = []
    for candidate in candidates:
        passes = _passes_guardrails(
            candidate["summary"],
            baseline["summary"],
            max_recall_regression=max_candidate_recall_regression,
            min_ild_absolute=min_ild_absolute,
        )
        candidate["passes_guardrails"] = bool(passes)
        if passes:
            eligible.append(candidate)

    if not eligible:
        baseline["passes_guardrails"] = True
        return baseline

    def _sort_key(candidate: dict) -> tuple[float, float, float]:
        summary = candidate["summary"]
        return (
            float(summary.get("ndcg@4") or -1.0),
            float(summary.get("hit@4") or -1.0),
            float(summary.get("candidate_recall") or -1.0),
        )

    return sorted(eligible, key=_sort_key, reverse=True)[0]


def _evaluate_horizon(
    *,
    cfg: dict,
    per_user_full: dict[str, dict],
    catalog_df: pd.DataFrame,
    artifacts_dir: Path,
    rolling_cfg: dict,
    horizon_days: int,
    base_profile: DiscoveryWeightProfile,
) -> dict:
    snapshots = build_rolling_window_snapshots(
        per_user=per_user_full,
        cfg=cfg,
        final_cutoff=rolling_cfg["final_cutoff_date"],
        final_eval_end=rolling_cfg["final_eval_end_date"],
        horizon_days=int(horizon_days),
    )
    folds = build_forward_chaining_folds(
        snapshots=snapshots,
        validation_start_date=rolling_cfg["validation_start_date"],
    )
    if not folds:
        return {
            "horizon_days": int(horizon_days),
            "fold_count": 0,
            "snapshot_count": int(len(snapshots)),
            "reason": "no_forward_chaining_folds",
            "selected_candidate_label": "baseline",
            "selected_profile": discovery_weight_profile_to_dict(base_profile),
            "selected_metrics": {
                "ndcg@4": None,
                "hit@4": None,
                "recall@4": None,
                "ild@4": None,
                "candidate_recall": None,
            },
            "baseline_metrics": {
                "ndcg@4": None,
                "hit@4": None,
                "recall@4": None,
                "ild@4": None,
                "candidate_recall": None,
            },
            "cv_scores_by_candidate": [],
        }

    scoped_union_ids: set[int] = set()
    for snapshot in snapshots:
        scoped_catalog = _resolve_embedding_scope_catalog(
            full_catalog_df=catalog_df,
            per_user=snapshot["per_user"],
            cutoff=str(snapshot["cutoff_date"]),
            cfg=cfg,
        )
        scoped_union_ids.update(scoped_catalog["item_id"].astype(int).tolist())
    if not scoped_union_ids:
        scoped_union_ids = set(catalog_df["item_id"].astype(int).tolist())

    horizon_catalog = catalog_df[catalog_df["item_id"].astype(int).isin(scoped_union_ids)].copy().reset_index(drop=True)
    horizon_cache_dir = artifacts_dir / "discovery_tuning" / f"horizon_{int(horizon_days)}"
    item_store = ensure_item_embeddings(horizon_catalog, artifacts_dir=horizon_cache_dir, cfg=cfg)
    if item_store is None:
        raise RuntimeError("Discovery tuning requires embeddings.enabled=true")

    eval_cfg = dict(cfg)
    eval_cfg.setdefault("evaluation", {})
    eval_cfg["evaluation"] = dict(eval_cfg["evaluation"])
    item_lookup = {
        int(row.item_id): {"title": row.title, "category_id": int(row.category_id)}
        for row in catalog_df[["item_id", "title", "category_id"]].itertuples(index=False)
    }
    eval_cfg["evaluation"]["item_lookup"] = item_lookup

    candidate_profiles = _build_candidate_profiles(cfg=cfg, base_profile=base_profile)
    candidate_results: list[dict] = []
    for candidate in candidate_profiles:
        fold_scores: list[dict] = []
        for fold in folds:
            validation_snapshot = fold["validation_snapshot"]
            slot_metrics, retrieval_metrics = _evaluate_profile_on_snapshot(
                snapshot=validation_snapshot,
                cfg=cfg,
                catalog_df=catalog_df,
                item_store=item_store,
                profile=candidate.profile,
                eval_cfg=eval_cfg,
            )
            fold_scores.append(
                {
                    "fold_id": fold["fold_id"],
                    "validation_cutoff_date": fold["validation_cutoff_date"],
                    "label_end_date": fold["label_end_date"],
                    "ndcg@4": slot_metrics.get("ndcg@4"),
                    "hit@4": slot_metrics.get("hit@4"),
                    "recall@4": slot_metrics.get("recall@4"),
                    "ild@4": slot_metrics.get("ild@4"),
                    "candidate_recall": retrieval_metrics.get("candidate_recall"),
                }
            )
        candidate_results.append(
            {
                "label": candidate.label,
                "profile": candidate.profile,
                "fold_scores": fold_scores,
                "summary": _candidate_summary(fold_scores),
            }
        )

    tuning_cfg = cfg.get("discovery_tuning", {})
    guardrails_cfg = tuning_cfg.get("guardrails", {})
    max_candidate_recall_regression = float(guardrails_cfg.get("max_candidate_recall_regression", 0.05))
    min_ild_absolute = float(guardrails_cfg.get("min_ild_absolute", 0.85))

    selected = _select_best_candidate(
        candidates=candidate_results,
        max_candidate_recall_regression=max_candidate_recall_regression,
        min_ild_absolute=min_ild_absolute,
    )
    baseline = next(candidate for candidate in candidate_results if candidate["label"] == "baseline")

    return {
        "horizon_days": int(horizon_days),
        "fold_count": int(len(folds)),
        "snapshot_count": int(len(snapshots)),
        "selection_metric": "ndcg@4",
        "selection_tie_break_metric": "hit@4",
        "guardrails": {
            "max_candidate_recall_regression": max_candidate_recall_regression,
            "min_ild_absolute": min_ild_absolute,
        },
        "selected_candidate_label": selected["label"],
        "selected_profile": discovery_weight_profile_to_dict(selected["profile"]),
        "selected_metrics": dict(selected["summary"]),
        "baseline_metrics": dict(baseline["summary"]),
        "cv_scores_by_candidate": [
            {
                "label": candidate["label"],
                "summary": dict(candidate["summary"]),
                "passes_guardrails": bool(candidate.get("passes_guardrails", False)),
            }
            for candidate in candidate_results
        ],
    }


def _pick_recommended_horizon(horizon_reports: list[dict]) -> int:
    valid = [report for report in horizon_reports if report.get("selected_metrics", {}).get("ndcg@4") is not None]
    if not valid:
        return int(horizon_reports[0]["horizon_days"])
    ranked = sorted(
        valid,
        key=lambda report: (
            float(report["selected_metrics"].get("ndcg@4") or -1.0),
            float(report["selected_metrics"].get("hit@4") or -1.0),
            float(report["selected_metrics"].get("candidate_recall") or -1.0),
        ),
        reverse=True,
    )
    return int(ranked[0]["horizon_days"])


def tune_discovery_weights(cfg_path: str, run_id: str | None = None) -> dict:
    cfg = _load_cfg(cfg_path)
    data_dir = Path(cfg.get("paths", {}).get("data_dir", "data"))
    artifacts_dir = Path(cfg.get("paths", {}).get("artifacts_dir", "artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    catalog_path = data_dir / cfg.get("paths", {}).get("catalog_file", "MLA_150K_2025.json")
    user_glob = cfg.get("paths", {}).get("user_glob", "user*_activity.json")
    user_files = sorted(data_dir.glob(user_glob))
    if not user_files:
        raise ValueError(f"No user files found with pattern {user_glob} in {data_dir}")

    raw_catalog = load_catalog_ndjson(str(catalog_path))
    full_catalog_df = prepare_catalog_features(raw_catalog)

    cutoff = cfg.get("split", {}).get("cutoff_date", "2025-02-01")
    eval_end = cfg.get("split", {}).get("eval_end_date", "2025-03-01")
    rolling_cfg = resolve_rolling_windows_cfg(
        cfg=cfg,
        final_cutoff=cutoff,
        final_eval_end=eval_end,
    )

    per_user_full: dict[str, dict] = {}
    for user_file in user_files:
        user_id = user_file.stem.split("_")[0]
        events = load_user_events(str(user_file), user_id=user_id)
        train_df, eval_df = split_train_eval(events, cutoff=cutoff, eval_end=eval_end)
        per_user_full[user_id] = {
            "events": events,
            "train": train_df,
            "eval": eval_df,
        }

    base_profile = resolve_static_discovery_weight_profile(cfg)
    horizon_reports = []
    for horizon_days in rolling_cfg["horizon_grid_days"]:
        horizon_reports.append(
            _evaluate_horizon(
                cfg=cfg,
                per_user_full=per_user_full,
                catalog_df=full_catalog_df,
                artifacts_dir=artifacts_dir,
                rolling_cfg=rolling_cfg,
                horizon_days=int(horizon_days),
                base_profile=base_profile,
            )
        )

    recommended_horizon_days = _pick_recommended_horizon(horizon_reports)
    configured_horizon_days = int(rolling_cfg["label_horizon_days"])
    configured_horizon_report = next(
        (report for report in horizon_reports if int(report["horizon_days"]) == configured_horizon_days),
        None,
    )
    if configured_horizon_report is None:
        configured_horizon_report = next(
            report for report in horizon_reports if int(report["horizon_days"]) == recommended_horizon_days
        )
        configured_horizon_days = int(configured_horizon_report["horizon_days"])

    generated_run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    generated_at = datetime.now(timezone.utc).isoformat()
    active_profile = configured_horizon_report["selected_profile"]

    weights_payload = {
        "version": 1,
        "run_id": generated_run_id,
        "generated_at": generated_at,
        "mode": "learned",
        "config": {
            "cfg_path": str(Path(cfg_path).resolve()),
            "embeddings_provider": _canonical_provider_name(cfg.get("embeddings", {}).get("provider", "tfidf_svd")),
            "label_horizon_days": configured_horizon_days,
            "recommended_horizon_days": int(recommended_horizon_days),
            "selection_metric": "ndcg@4",
            "selection_tie_break_metric": "hit@4",
        },
        "weights": {
            "component_weights": dict(active_profile["component_weights"]),
            "semantic_feature_weights": dict(active_profile["semantic_feature_weights"]),
            "content_blend_weight": float(active_profile["content_blend_weight"]),
        },
        "metrics": dict(configured_horizon_report["selected_metrics"]),
        "source": {
            "selected_candidate_label": configured_horizon_report["selected_candidate_label"],
            "selected_horizon_days": configured_horizon_days,
        },
    }
    horizon_report_payload = {
        "version": 1,
        "run_id": generated_run_id,
        "generated_at": generated_at,
        "configured_horizon_days": int(rolling_cfg["label_horizon_days"]),
        "recommended_horizon_days": int(recommended_horizon_days),
        "horizons": horizon_reports,
    }
    weights_report_payload = {
        "version": 1,
        "run_id": generated_run_id,
        "generated_at": generated_at,
        "configured_horizon_days": int(configured_horizon_days),
        "recommended_horizon_days": int(recommended_horizon_days),
        "selected_profile": active_profile,
        "configured_horizon_report": configured_horizon_report,
    }

    weights_path = artifacts_dir / "discovery_weights.json"
    weights_report_path = artifacts_dir / "discovery_weights_report.json"
    horizon_report_path = artifacts_dir / "discovery_horizon_report.json"
    _write_json(weights_path, weights_payload)
    _write_json(weights_report_path, weights_report_payload)
    _write_json(horizon_report_path, horizon_report_payload)

    return {
        "run_id": generated_run_id,
        "artifacts_dir": str(artifacts_dir.resolve()),
        "weights_path": str(weights_path.resolve()),
        "weights_report_path": str(weights_report_path.resolve()),
        "horizon_report_path": str(horizon_report_path.resolve()),
        "configured_horizon_days": int(configured_horizon_days),
        "recommended_horizon_days": int(recommended_horizon_days),
        "selected_profile": active_profile,
    }
