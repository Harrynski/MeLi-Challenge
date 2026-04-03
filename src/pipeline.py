from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.discovery import build_user_intent, mmr_rerank_topk, retrieve_candidates, score_discovery_candidates
from src.embeddings import build_user_embedding_profile, ensure_item_embeddings
from src.eval import aggregate_metrics, analyze_candidate_pool, eval_slot1, eval_slots_2_5, split_train_eval
from src.io_utils import load_catalog_ndjson, load_user_events, prepare_catalog_features
from src.slot1 import build_slot1_stats, score_slot1_candidates, select_slot1

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("PyYAML is required to read configs/default.yaml") from exc


def _load_cfg(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg or {}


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


def run(cfg_path: str) -> None:
    cfg = _load_cfg(cfg_path)

    data_dir = Path(cfg.get("paths", {}).get("data_dir", "data"))
    artifacts_dir = Path(cfg.get("paths", {}).get("artifacts_dir", "artifacts"))
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    catalog_path = data_dir / cfg.get("paths", {}).get("catalog_file", "MLA_150K_2025.json")
    user_glob = cfg.get("paths", {}).get("user_glob", "user*_activity.json")

    raw_catalog = load_catalog_ndjson(str(catalog_path))
    catalog_df = prepare_catalog_features(raw_catalog)
    item_store = ensure_item_embeddings(catalog_df, artifacts_dir=artifacts_dir, cfg=cfg)

    user_files = sorted(data_dir.glob(user_glob))
    if not user_files:
        raise ValueError(f"No user files found with pattern {user_glob} in {data_dir}")

    cutoff = cfg.get("split", {}).get("cutoff_date", "2025-02-01")
    eval_end = cfg.get("split", {}).get("eval_end_date", "2025-03-01")

    per_user: dict[str, dict] = {}
    train_events_by_user: dict[str, pd.DataFrame] = {}

    for user_file in user_files:
        user_id = user_file.stem.split("_")[0]
        events = load_user_events(str(user_file), user_id=user_id)
        train_df, eval_df = split_train_eval(events, cutoff=cutoff, eval_end=eval_end)
        per_user[user_id] = {
            "events": events,
            "train": train_df,
            "eval": eval_df,
        }
        train_events_by_user[user_id] = train_df

    slot1_stats = build_slot1_stats(train_events_by_user, catalog_df)

    # Enrich evaluation cfg with lightweight metadata lookup for ILD.
    item_lookup = {
        int(row.item_id): {"title": row.title, "category_id": int(row.category_id)}
        for row in catalog_df[["item_id", "title", "category_id"]].itertuples(index=False)
    }
    eval_cfg = dict(cfg)
    eval_cfg.setdefault("evaluation", {})
    eval_cfg["evaluation"] = dict(eval_cfg["evaluation"])  # shallow copy
    eval_cfg["evaluation"]["item_lookup"] = item_lookup

    recommendations = []
    metric_rows = []
    retrieval_rows = []

    for user_id, data in per_user.items():
        user_train = data["train"]
        user_eval = data["eval"]
        ref_date = pd.to_datetime(cutoff)

        slot1_scored = score_slot1_candidates(
            user_id=user_id,
            user_train_df=user_train,
            ref_date=ref_date,
            stats=slot1_stats,
            catalog_df=catalog_df,
            cfg=cfg,
        )
        slot1_pick = select_slot1(slot1_scored, cfg)
        slot1_item = slot1_pick["item_id"]

        intent = build_user_intent(user_train, catalog_df, ref_date=ref_date, cfg=cfg)
        embedding_profile = build_user_embedding_profile(
            user_events_df=user_train,
            ref_date=ref_date,
            item_store=item_store,
            cfg=cfg,
        )
        candidates = retrieve_candidates(
            user_id,
            user_train,
            catalog_df,
            intent,
            cfg,
            item_store=item_store,
            embedding_profile=embedding_profile,
        )
        scored = score_discovery_candidates(
            candidates,
            intent,
            user_train,
            catalog_df,
            cfg,
            item_store=item_store,
            embedding_profile=embedding_profile,
        )
        reranked = mmr_rerank_topk(scored, catalog_df, k=4, cfg=cfg)

        discovery_items = reranked["item_id"].astype(int).tolist() if not reranked.empty else []

        exclude_items = set(intent.get("bought_items", set()))
        if slot1_item is not None:
            exclude_items.add(int(slot1_item))

        discovery_items = _fill_top_quality(discovery_items, catalog_df, exclude_ids=exclude_items, k=4)

        carousel = [int(slot1_item)] if slot1_item is not None else []
        carousel.extend(discovery_items)

        if len(carousel) < 5:
            carousel = _fill_top_quality(carousel, catalog_df, exclude_ids=set(exclude_items) | set(carousel), k=5)

        carousel = carousel[:5]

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

        slot1_metrics = eval_slot1(slot1_item, user_eval)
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

    with (artifacts_dir / "recommendations.json").open("w", encoding="utf-8") as f:
        json.dump(recommendations, f, ensure_ascii=False, indent=2)

    metrics_payload = aggregate_metrics(metric_rows)
    with (artifacts_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, ensure_ascii=False, indent=2)

    retrieval_payload = aggregate_metrics(retrieval_rows)
    with (artifacts_dir / "retrieval_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(retrieval_payload, f, ensure_ascii=False, indent=2)
