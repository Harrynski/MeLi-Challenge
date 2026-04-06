from __future__ import annotations

"""
End-to-end orchestration for the 5-slot recommender.

High-level flow (called by `run.py`):
1) Load config + input data (catalog + per-user events).
2) Prepare catalog features and (optionally) item embeddings for semantic retrieval.
3) Train/enable an optional supervised Slot-1 model (logistic/CatBoost), otherwise use heuristic Slot-1.
4) For each user:
   - pick Slot 1 (repurchase),
   - retrieve + score + diversify Slots 2-5 (discovery),
   - evaluate offline metrics for Slot 1 and discovery,
   - write JSON artifacts (latest + per-run snapshots).
"""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.discovery import build_user_intent, mmr_rerank_topk, retrieve_candidates, score_discovery_candidates
from src.embeddings import build_user_embedding_profile, ensure_item_embeddings
from src.eval import aggregate_metrics, analyze_candidate_pool, eval_slot1, eval_slots_2_5, split_train_eval
from src.io_utils import load_catalog_ndjson, load_user_events, prepare_catalog_features
from src.rolling_windows import resolve_rolling_windows_cfg
from src.slot1 import build_slot1_stats, score_slot1_candidates, select_slot1
from src.slot1_catboost import train_slot1_catboost_model
from src.slot1_logistic import score_slot1_candidates_with_model, train_slot1_logistic_model

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None  # type: ignore[assignment]

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyYAML is required to read configs/default.yaml") from exc


def _load_cfg(cfg_path: str) -> dict:
    """Load a YAML config file into a plain dict (empty dict on empty file)."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


def _fill_top_quality(
    current_ids: list[int],
    catalog_df: pd.DataFrame,
    exclude_ids: set[int],
    k: int,
) -> list[int]:
    """
    Fill a list of item_ids up to k items by taking top `quality_prior` items
    from the catalog, skipping duplicates and explicit excludes.
    """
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


def _make_run_artifacts_dir(base_dir: Path, requested_run_id: str | None = None) -> tuple[Path, str]:
    """Create or reuse a `runs/<run_id>/` directory and return (path, run_id)."""
    runs_dir = base_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    if requested_run_id is not None:
        run_id = str(requested_run_id).strip()
        if not run_id:
            raise ValueError("requested_run_id cannot be empty")
        run_dir = runs_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir, run_id

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = runs_dir / run_id
    suffix = 1
    while run_dir.exists():
        run_id = f"{run_id}-{suffix}"
        run_dir = runs_dir / run_id
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, run_id


def _resolve_embedding_scope_catalog(
    full_catalog_df: pd.DataFrame,
    per_user: dict[str, dict],
    cutoff: str,
    cfg: dict,
) -> pd.DataFrame:
    """
    Resolve which catalog items should receive embeddings for discovery.

    Supported scopes:
    - `full_catalog` (default): embed the full prepared catalog
    - `train_candidate_union`: embed a reduced catalog used only for the embedding store:
      all train-time interacted items needed for user semantic profiles plus the union of
      heuristic discovery candidates built from train-only user histories at the main cutoff
    """
    emb_cfg = cfg.get("embeddings", {})
    scope = str(emb_cfg.get("scope", "full_catalog")).strip().lower()
    if scope in {"", "full_catalog"}:
        return full_catalog_df

    if scope != "train_candidate_union":
        raise ValueError(
            f"Unsupported embeddings.scope '{scope}'. "
            "Expected one of: full_catalog, train_candidate_union."
        )

    prepared_catalog = full_catalog_df.drop_duplicates(subset=["item_id"]).reset_index(drop=True)
    available_item_ids = set(prepared_catalog["item_id"].astype(int).tolist())

    mandatory_seed_set: set[int] = set()
    for data in per_user.values():
        train_df = data.get("train", pd.DataFrame())
        if train_df.empty or "item_id" not in train_df.columns or "type" not in train_df.columns:
            continue
        interacted = train_df[train_df["type"].isin(["buy", "view"])]["item_id"].dropna().astype(int).tolist()
        mandatory_seed_set.update(int(item_id) for item_id in interacted if int(item_id) in available_item_ids)
    mandatory_seed_ids = sorted(mandatory_seed_set)

    ref_date = pd.to_datetime(cutoff)
    candidate_ids: set[int] = set()
    candidate_frequency: Counter[int] = Counter()
    for user_id, data in per_user.items():
        user_train = data["train"]
        intent = build_user_intent(user_train, full_catalog_df, ref_date=ref_date, cfg=cfg)
        candidates = retrieve_candidates(
            user_id=user_id,
            user_train_df=user_train,
            catalog_df=full_catalog_df,
            intent=intent,
            cfg=cfg,
            item_store=None,
            embedding_profile=None,
        )
        batch_ids = candidates["item_id"].astype(int).tolist()
        candidate_ids.update(batch_ids)
        candidate_frequency.update(batch_ids)

    optional_candidate_ids = sorted(candidate_ids - mandatory_seed_set)
    if not mandatory_seed_ids and not optional_candidate_ids:
        return full_catalog_df

    scope_max_items = int(emb_cfg.get("scope_max_items", 0) or 0)
    if scope_max_items > 0 and len(mandatory_seed_ids) > scope_max_items:
        raise ValueError(
            "embeddings.scope_max_items="
            f"{scope_max_items} is too small for embeddings.scope=train_candidate_union; "
            f"mandatory train-interaction seeds require {len(mandatory_seed_ids)} items."
        )

    optional_order = (
        prepared_catalog.loc[prepared_catalog["item_id"].astype(int).isin(optional_candidate_ids), ["item_id", "quality_prior"]]
        .assign(scope_candidate_frequency=lambda df: df["item_id"].map(lambda item_id: int(candidate_frequency.get(int(item_id), 0))))
        .sort_values(
            ["scope_candidate_frequency", "quality_prior", "item_id"],
            ascending=[False, False, True],
        )
    )
    optional_ids_ordered = optional_order["item_id"].astype(int).tolist()

    if scope_max_items > 0:
        remaining_optional_slots = scope_max_items - len(mandatory_seed_ids)
        optional_ids_ordered = optional_ids_ordered[:remaining_optional_slots]

    selected_ids = mandatory_seed_ids + [
        item_id for item_id in optional_ids_ordered if item_id not in mandatory_seed_set
    ]
    if not selected_ids:
        return full_catalog_df

    catalog_lookup = prepared_catalog.set_index("item_id", drop=False)
    scoped_catalog_df = catalog_lookup.loc[selected_ids].reset_index(drop=True)
    if scope_max_items > 0 and len(scoped_catalog_df) > scope_max_items:
        raise AssertionError("Internal error: scoped embedding catalog exceeded validated scope_max_items")
    return scoped_catalog_df.reset_index(drop=True)


def _write_json_outputs(base_dir: Path, run_dir: Path, filename: str, payload: dict | list) -> None:
    """Write the same JSON payload both to stable latest path and per-run snapshot path."""
    # Keep stable top-level files for convenience while preserving each run in runs/<timestamp>/.
    for out_dir in (base_dir, run_dir):
        with (out_dir / filename).open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _empty_model_artifact() -> dict:
    return {
        "created": False,
        "path": None,
        "format": None,
        "sha256": None,
        "size_bytes": None,
    }


def _persist_slot1_model_artifact(model_bundle: dict | None, run_dir: Path) -> dict:
    artifact = _empty_model_artifact()
    if not model_bundle or not bool(model_bundle.get("enabled", False)):
        return artifact

    model = model_bundle.get("model")
    if model is None:
        return artifact

    model_name = str(model_bundle.get("model_name", "")).strip().lower()
    models_dir = run_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    if model_name == "logistic_regression":
        if joblib is None:  # pragma: no cover
            raise RuntimeError("Persisting slot1 logistic models requires the 'joblib' package.")
        artifact_path = models_dir / "slot1_model.joblib"
        joblib.dump(model, artifact_path)
        artifact_format = "joblib"
    elif model_name == "catboost_classifier":
        artifact_path = models_dir / "slot1_model.cbm"
        model.save_model(str(artifact_path))
        artifact_format = "cbm"
    else:
        return artifact

    artifact.update(
        {
            "created": True,
            "path": str(artifact_path.resolve()),
            "format": artifact_format,
            "sha256": _sha256_file(artifact_path),
            "size_bytes": int(artifact_path.stat().st_size),
        }
    )
    return artifact


def run(
    cfg_path: str,
    slot1_model_override: str | None = None,
    run_id: str | None = None,
    verbose: bool = False,
) -> dict:
    """
    Run the full offline pipeline and write artifacts under `artifacts/`.

    Outputs include:
    - `recommendations.json`: per-user 5-item carousel + explanations
    - `metrics.json`: macro + per-user slot1/discovery metrics
    - `retrieval_metrics.json`: candidate pool diagnostics
    - Slot-1 model reports (when supervised paths are enabled)

    When `verbose=True`, prints timestamped progress logs to stdout.
    """
    def vlog(message: str) -> None:
        if not verbose:
            return
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts} UTC] {message}", flush=True)

    vlog(f"Starting pipeline run with config: {Path(cfg_path).resolve()}")
    cfg = _load_cfg(cfg_path)
    if slot1_model_override:
        cfg.setdefault("slot1", {})
        cfg["slot1"] = dict(cfg["slot1"])
        cfg["slot1"]["model"] = str(slot1_model_override).strip().lower()
        vlog(f"Applied slot1 model override: {cfg['slot1']['model']}")

    # Resolve paths and create a unique run directory.
    data_dir = Path(cfg.get("paths", {}).get("data_dir", "data"))
    artifacts_dir = Path(cfg.get("paths", {}).get("artifacts_dir", "artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    run_artifacts_dir, run_id = _make_run_artifacts_dir(artifacts_dir, requested_run_id=run_id)
    vlog(f"Run id: {run_id}")
    vlog(f"Artifacts directory: {run_artifacts_dir.resolve()}")

    catalog_path = data_dir / cfg.get("paths", {}).get("catalog_file", "MLA_150K_2025.json")
    user_glob = cfg.get("paths", {}).get("user_glob", "user*_activity.json")

    # Prepare shared catalog features.
    vlog(f"Loading catalog: {catalog_path.resolve()}")
    raw_catalog = load_catalog_ndjson(str(catalog_path))
    full_catalog_df = prepare_catalog_features(raw_catalog)
    vlog(f"Prepared catalog features for {len(full_catalog_df)} items")

    user_files = sorted(data_dir.glob(user_glob))
    if not user_files:
        raise ValueError(f"No user files found with pattern {user_glob} in {data_dir}")
    vlog(f"Found {len(user_files)} user activity files with pattern '{user_glob}'")

    # Temporal split boundaries. All training must use dates strictly before cutoff.
    cutoff = cfg.get("split", {}).get("cutoff_date", "2025-02-01")
    eval_end = cfg.get("split", {}).get("eval_end_date", "2025-03-01")
    rolling_windows_cfg = resolve_rolling_windows_cfg(
        cfg=cfg,
        final_cutoff=cutoff,
        final_eval_end=eval_end,
    )
    slot1_eval_end = rolling_windows_cfg["configured_label_end_date"]
    vlog(
        "Resolved temporal windows: "
        f"cutoff={cutoff}, eval_end={eval_end}, "
        f"slot1_horizon_days={rolling_windows_cfg['label_horizon_days']}, "
        f"slot1_eval_end={slot1_eval_end}, cadence={rolling_windows_cfg['snapshot_cadence']}"
    )

    # Load user events and build train/eval slices for each user.
    per_user: dict[str, dict] = {}
    train_events_by_user: dict[str, pd.DataFrame] = {}

    for idx, user_file in enumerate(user_files, start=1):
        user_id = user_file.stem.split("_")[0]
        vlog(f"[{idx}/{len(user_files)}] Loading user events for {user_id}")
        events = load_user_events(str(user_file), user_id=user_id)
        train_df, eval_df = split_train_eval(events, cutoff=cutoff, eval_end=eval_end)
        _, slot1_eval_df = split_train_eval(events, cutoff=cutoff, eval_end=slot1_eval_end)
        per_user[user_id] = {
            "events": events,
            "train": train_df,
            "eval": eval_df,
            "slot1_eval": slot1_eval_df,
        }
        train_events_by_user[user_id] = train_df

    # Discovery can optionally use a reduced embedding catalog for item embeddings only.
    embedding_catalog_df = _resolve_embedding_scope_catalog(
        full_catalog_df=full_catalog_df,
        per_user=per_user,
        cutoff=cutoff,
        cfg=cfg,
    )
    vlog(
        "Resolved embedding scope catalog size: "
        f"{len(embedding_catalog_df)} items (full catalog: {len(full_catalog_df)})"
    )
    vlog("Ensuring item embeddings are available")
    item_store = ensure_item_embeddings(embedding_catalog_df, artifacts_dir=artifacts_dir, cfg=cfg)
    if item_store is None:
        vlog("Embeddings disabled for this run")
    else:
        provider = str(cfg.get("embeddings", {}).get("provider", "unknown"))
        vlog(f"Embeddings ready (provider: {provider})")

    # Slot 1: compute shared stats once, then optionally train a supervised rescoring model.
    vlog("Building slot-1 statistics")
    slot1_stats = build_slot1_stats(train_events_by_user, full_catalog_df)
    slot1_model_type = str(cfg.get("slot1", {}).get("model", "heuristic")).strip().lower()
    if slot1_model_type not in {"heuristic", "logistic", "catboost"}:
        raise ValueError(f"Unsupported slot1.model '{slot1_model_type}'")
    vlog(f"Slot-1 model mode: {slot1_model_type}")
    slot1_model_bundle: dict | None = None
    if slot1_model_type == "logistic":
        vlog("Training logistic slot-1 model")
        slot1_model_bundle = train_slot1_logistic_model(
            per_user=per_user,
            cutoff=cutoff,
            stats=slot1_stats,
            catalog_df=full_catalog_df,
            cfg=cfg,
        )
    elif slot1_model_type == "catboost":
        vlog("Training CatBoost slot-1 model")
        slot1_model_bundle = train_slot1_catboost_model(
            per_user=per_user,
            cutoff=cutoff,
            stats=slot1_stats,
            catalog_df=full_catalog_df,
            cfg=cfg,
        )
        if slot1_model_bundle.get("reason") == "catboost_not_installed":
            raise RuntimeError(
                "slot1.model=catboost requires the 'catboost' package. "
                "Install the updated requirements and rerun the pipeline."
            )
    if slot1_model_bundle and slot1_model_bundle.get("enabled", False):
        vlog(
            "Slot-1 supervised model enabled: "
            f"{slot1_model_bundle.get('model_name')} "
            f"(training_rows={slot1_model_bundle.get('training_rows')})"
        )
    else:
        vlog("Slot-1 heuristic mode active (no supervised model artifact)")

    slot1_model_artifact = _persist_slot1_model_artifact(slot1_model_bundle, run_artifacts_dir)
    if slot1_model_artifact.get("created"):
        vlog(f"Persisted slot-1 model artifact: {slot1_model_artifact.get('path')}")

    # Emit a model report even when falling back to heuristic (for reproducibility).
    slot1_model_report = {
        "run_id": run_id,
        "requested_model": slot1_model_type,
        "active_model": (
            str(slot1_model_bundle.get("model_name", "supervised_model"))
            if slot1_model_bundle and bool(slot1_model_bundle.get("enabled", False))
            else "heuristic"
        ),
        "model_artifact": dict(slot1_model_artifact),
    }
    if slot1_model_bundle:
        slot1_model_report.update(
            {
                k: v
                for k, v in slot1_model_bundle.items()
                if k not in {"model", "horizon_report"}
            }
        )
    slot1_model_report.update(
        {
            "slot1_horizon_days": int(rolling_windows_cfg["label_horizon_days"]),
            "slot1_eval_end_date": slot1_eval_end,
            "configured_horizon_days": int(rolling_windows_cfg["label_horizon_days"]),
            "recommended_horizon_days": int(
                slot1_model_bundle.get("recommended_horizon_days", rolling_windows_cfg["label_horizon_days"])
            )
            if slot1_model_bundle
            else int(rolling_windows_cfg["label_horizon_days"]),
        }
    )
    _write_json_outputs(
        base_dir=artifacts_dir,
        run_dir=run_artifacts_dir,
        filename="slot1_model_report.json",
        payload=slot1_model_report,
    )
    if slot1_model_bundle and isinstance(slot1_model_bundle.get("horizon_report"), dict):
        horizon_report = dict(slot1_model_bundle["horizon_report"])
        horizon_report["run_id"] = run_id
        _write_json_outputs(
            base_dir=artifacts_dir,
            run_dir=run_artifacts_dir,
            filename="slot1_horizon_report.json",
            payload=horizon_report,
        )

    # Enrich evaluation cfg with lightweight metadata lookup for ILD (titles + categories).
    item_lookup = {
        int(row.item_id): {"title": row.title, "category_id": int(row.category_id)}
        for row in full_catalog_df[["item_id", "title", "category_id"]].itertuples(index=False)
    }
    eval_cfg = dict(cfg)
    eval_cfg.setdefault("evaluation", {})
    eval_cfg["evaluation"] = dict(eval_cfg["evaluation"])  # shallow copy
    eval_cfg["evaluation"]["item_lookup"] = item_lookup

    recommendations = []
    metric_rows = []
    retrieval_rows = []

    vlog(f"Generating recommendations for {len(per_user)} users")
    for idx, (user_id, data) in enumerate(per_user.items(), start=1):
        vlog(f"[{idx}/{len(per_user)}] Scoring user {user_id}")
        # For each user:
        # - pick Slot 1 repurchase item,
        # - retrieve/score/rerank discovery candidates for Slots 2-5,
        # - assemble the final 5-item carousel,
        # - evaluate and store artifacts.
        user_train = data["train"]
        user_eval = data["eval"]
        slot1_user_eval = data.get("slot1_eval", user_eval)
        ref_date = pd.to_datetime(cutoff)

        # Slot 1 candidate scoring is heuristic; supervised models (if enabled) only rescore.
        slot1_scored = score_slot1_candidates(
            user_id=user_id,
            user_train_df=user_train,
            ref_date=ref_date,
            stats=slot1_stats,
            catalog_df=full_catalog_df,
            cfg=cfg,
        )
        slot1_scored = score_slot1_candidates_with_model(slot1_scored, slot1_model_bundle)
        slot1_pick = select_slot1(slot1_scored, cfg)
        if slot1_model_bundle and bool(slot1_model_bundle.get("enabled", False)):
            model_name = str(slot1_model_bundle.get("model_name", "supervised_model"))
            method_prefix = {
                "logistic_regression": "logistic",
                "catboost_classifier": "catboost",
            }.get(model_name, "model")
            if slot1_pick["method"] == "probability":
                slot1_pick["method"] = f"{method_prefix}_probability"
            elif slot1_pick["method"] == "fallback_due_freq":
                slot1_pick["method"] = f"{method_prefix}_fallback_due_freq"
            slot1_pick["explanation"]["model"] = model_name
        slot1_item = slot1_pick["item_id"]

        # Slots 2-5:
        # - build intent and (train-only) user embedding profile,
        # - retrieve candidates (heuristic + optional semantic expansion),
        # - compute component scores (B,C,P,Q,F) and a weighted final score,
        # - diversify top-k with MMR to avoid near-duplicates.
        intent = build_user_intent(user_train, full_catalog_df, ref_date=ref_date, cfg=cfg)
        embedding_profile = build_user_embedding_profile(
            user_events_df=user_train,
            ref_date=ref_date,
            item_store=item_store,
            cfg=cfg,
        )
        candidates = retrieve_candidates(
            user_id,
            user_train,
            full_catalog_df,
            intent,
            cfg,
            item_store=item_store,
            embedding_profile=embedding_profile,
        )
        scored = score_discovery_candidates(
            candidates,
            intent,
            user_train,
            full_catalog_df,
            cfg,
            item_store=item_store,
            embedding_profile=embedding_profile,
        )
        reranked = mmr_rerank_topk(scored, full_catalog_df, k=4, cfg=cfg)

        discovery_items = reranked["item_id"].astype(int).tolist() if not reranked.empty else []

        # Ensure we always output 5 items even if retrieval/reranking returns fewer.
        exclude_items = set(intent.get("bought_items", set()))
        if slot1_item is not None:
            exclude_items.add(int(slot1_item))

        discovery_items = _fill_top_quality(discovery_items, full_catalog_df, exclude_ids=exclude_items, k=4)

        carousel = [int(slot1_item)] if slot1_item is not None else []
        carousel.extend(discovery_items)

        if len(carousel) < 5:
            carousel = _fill_top_quality(
                carousel,
                full_catalog_df,
                exclude_ids=set(exclude_items) | set(carousel),
                k=5,
            )

        carousel = carousel[:5]

        # Explainability: store per-item component contributions for slots 2-5 when available.
        discovery_explanations = []
        scored_by_item = scored.set_index("item_id") if not scored.empty else pd.DataFrame()
        for rank, item_id in enumerate(discovery_items, start=2):
            if item_id in scored_by_item.index:
                row = scored_by_item.loc[item_id]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                comp = {
                    "item_id": int(item_id),
                    "slot": rank,
                    "score": float(row["score"]),
                    "B": float(row["B"]),
                    "C": float(row["C"]),
                    "P": float(row["P"]),
                    "Q": float(row["Q"]),
                    "F": float(row["F"]),
                }
            else:
                comp = {
                    "item_id": int(item_id),
                    "slot": rank,
                    "score": None,
                    "B": None,
                    "C": None,
                    "P": None,
                    "Q": None,
                    "F": None,
                }
            discovery_explanations.append(comp)

        # Persist recommendations + evaluation metrics.
        recommendations.append(
            {
                "user_id": user_id,
                "recommended_items": [int(x) for x in carousel],
                "slot1": {
                    "item_id": int(slot1_item) if slot1_item is not None else None,
                    "score": float(slot1_pick["score"]),
                    "method": slot1_pick["method"],
                    "explanation": slot1_pick["explanation"],
                },
                "slots_2_5": discovery_explanations,
            }
        )

        slot1_metrics = eval_slot1(slot1_item, slot1_user_eval)
        slot2_5_metrics = eval_slots_2_5(discovery_items, user_eval, eval_cfg)
        retrieval_metrics = analyze_candidate_pool(candidates, scored, user_eval)

        metric_rows.append({
            "user_id": user_id,
            **slot1_metrics,
            **slot2_5_metrics,
        })
        retrieval_rows.append({
            "user_id": user_id,
            **retrieval_metrics,
        })

    vlog("Writing recommendations and metrics artifacts")
    _write_json_outputs(
        base_dir=artifacts_dir,
        run_dir=run_artifacts_dir,
        filename="recommendations.json",
        payload=recommendations,
    )

    metrics_payload = aggregate_metrics(metric_rows)
    metrics_payload["run_id"] = run_id
    metrics_payload["slot1_horizon_days"] = int(rolling_windows_cfg["label_horizon_days"])
    metrics_payload["slot1_eval_end_date"] = slot1_eval_end
    metrics_payload["configured_horizon_days"] = int(rolling_windows_cfg["label_horizon_days"])
    metrics_payload["recommended_horizon_days"] = int(
        slot1_model_bundle.get("recommended_horizon_days", rolling_windows_cfg["label_horizon_days"])
    ) if slot1_model_bundle else int(rolling_windows_cfg["label_horizon_days"])
    _write_json_outputs(
        base_dir=artifacts_dir,
        run_dir=run_artifacts_dir,
        filename="metrics.json",
        payload=metrics_payload,
    )

    retrieval_payload = aggregate_metrics(retrieval_rows)
    retrieval_payload["run_id"] = run_id
    _write_json_outputs(
        base_dir=artifacts_dir,
        run_dir=run_artifacts_dir,
        filename="retrieval_metrics.json",
        payload=retrieval_payload,
    )

    embedding_metadata = dict(item_store.metadata) if item_store is not None else None
    vlog(
        "Run complete: "
        f"slot1_hit@1={metrics_payload.get('macro', {}).get('slot1_hit@1')}, "
        f"hit@4={metrics_payload.get('macro', {}).get('hit@4')}, "
        f"run_dir={run_artifacts_dir.resolve()}"
    )
    return {
        "run_id": run_id,
        "artifacts_dir": str(artifacts_dir.resolve()),
        "run_artifacts_dir": str(run_artifacts_dir.resolve()),
        "paths": {
            "cfg_path": str(Path(cfg_path).resolve()),
            "data_dir": str(data_dir.resolve()),
            "catalog_path": str(catalog_path.resolve()),
            "user_glob": str(user_glob),
            "user_files": [str(path.resolve()) for path in user_files],
        },
        "slot1": {
            "requested_model": slot1_model_type,
            "active_model": slot1_model_report["active_model"],
            "report": slot1_model_report,
            "model_artifact": dict(slot1_model_artifact),
        },
        "embeddings": {
            "enabled": item_store is not None,
            "scope": str(cfg.get("embeddings", {}).get("scope", "full_catalog")),
            "catalog_item_count": int(len(embedding_catalog_df)),
            "full_catalog_item_count": int(len(full_catalog_df)),
            "metadata": embedding_metadata,
        },
    }
