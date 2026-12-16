"""Low-latency model inference engine for Hybrid K-Means + PyTorch and Baseline models."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from personalization.config import settings
from personalization.ml.feature_engineering import build_pair_interaction_features
from personalization.schemas import ItemOnlineFeatures, RankedItem, UserOnlineFeatures


class HybridInferenceEngine:
    """Loads TorchScript hybrid ranker, K-Means pipeline, and baseline model for CPU serving."""

    def __init__(self, artifacts_dir: Optional[Path] = None) -> None:
        self.artifacts_dir = settings.artifacts_dir if artifacts_dir is None else artifacts_dir
        torch.set_num_threads(1)  # Avoid thread-pool contention under high FastAPI concurrency

        model_path = self.artifacts_dir / "hybrid_ranker.pt"
        pipe_path = self.artifacts_dir / "pipelines.pkl"
        catalog_path = self.artifacts_dir / "item_catalog.json"

        self.hybrid_model = torch.jit.load(str(model_path), map_location="cpu")
        self.hybrid_model.eval()

        with open(pipe_path, "rb") as f:
            bundle = pickle.load(f)
        self.cluster_pipe = bundle["cluster_pipe"]
        self.dense_scaler = bundle["dense_scaler"]
        self.baseline_scaler = bundle["baseline_scaler"]
        self.baseline_model = bundle["baseline_model"]

        with open(catalog_path, "r", encoding="utf-8") as f:
            raw_catalog = json.load(f)
        self.catalog: List[ItemOnlineFeatures] = [ItemOnlineFeatures(**x) for x in raw_catalog]
        self.catalog_ids: List[str] = [it.item_id for it in self.catalog]
        self.catalog_map: Dict[str, ItemOnlineFeatures] = {
            it.item_id: it for it in self.catalog
        }

    def default_candidate_ids(self, limit: int = 50) -> List[str]:
        return self.catalog_ids[:limit]

    def rank(
        self,
        user: UserOnlineFeatures,
        items: Sequence[ItemOnlineFeatures],
        device_tier: int,
        network_type: int,
        hour_of_day: int,
        variant: str = "treatment",
        top_k: int = 10,
    ) -> List[RankedItem]:
        """Score candidate items using either 'treatment' (Hybrid K-Means+DNN) or 'control'."""
        if not items:
            return []

        u_mat, i_mat, c_mat, cross = build_pair_interaction_features(
            user=user,
            items=items,
            device_tier=device_tier,
            network_type=network_type,
            hour_of_day=hour_of_day,
        )
        base_dense = np.hstack([u_mat, i_mat, c_mat, cross]).astype(np.float32)

        if variant == "control":
            x_base = self.baseline_scaler.transform(base_dense)
            scores = self.baseline_model.predict_proba(x_base)[:, 1]
            item_clusters = np.zeros(len(items), dtype=np.int64)
        else:
            u_cid, i_cid, c_feats = self.cluster_pipe.transform(u_mat, i_mat)
            x_hyb = self.dense_scaler.transform(
                np.hstack([base_dense, c_feats]).astype(np.float32)
            ).astype(np.float32)
            with torch.inference_mode():
                logits = self.hybrid_model(
                    torch.from_numpy(x_hyb),
                    torch.from_numpy(u_cid),
                    torch.from_numpy(i_cid),
                )
                scores = torch.sigmoid(logits).numpy()
            item_clusters = i_cid

        top_indices = np.argsort(-scores)[:top_k]
        return [
            RankedItem(
                item_id=items[idx].item_id,
                score=round(float(scores[idx]), 6),
                cluster_id=int(item_clusters[idx]),
                category_idx=int(items[idx].category_idx),
            )
            for idx in top_indices
        ]
