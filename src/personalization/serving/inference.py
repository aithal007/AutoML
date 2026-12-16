"""Low-latency model inference engine for Hybrid K-Means + PyTorch and Baseline models."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from personalization.config import settings
from personalization.ml.feature_engineering import (
    build_context_vector,
    build_item_vector,
    build_user_vector,
)
from personalization.ml.hybrid_ranker import HybridDeepRanker
from personalization.schemas import ItemOnlineFeatures, RankedItem, UserOnlineFeatures


def _silu(x: np.ndarray) -> np.ndarray:
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))))


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


class FastTorchMLPWeights:
    """Exact float32 BLAS evaluator extracted from trained PyTorch HybridDeepRanker weights."""

    def __init__(self, model: HybridDeepRanker) -> None:
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        self.u_emb = sd["user_cluster_emb.weight"]
        self.i_emb = sd["item_cluster_emb.weight"]

        self.in_w = sd["input_proj.0.weight"].T
        self.in_b = sd["input_proj.0.bias"]
        self.in_ln_w = sd["input_proj.1.weight"]
        self.in_ln_b = sd["input_proj.1.bias"]

        self.r1_ln_w = sd["res1.net.0.weight"]
        self.r1_ln_b = sd["res1.net.0.bias"]
        self.r1_w1 = sd["res1.net.1.weight"].T
        self.r1_b1 = sd["res1.net.1.bias"]
        self.r1_w2 = sd["res1.net.4.weight"].T
        self.r1_b2 = sd["res1.net.4.bias"]

        self.r2_ln_w = sd["res2.net.0.weight"]
        self.r2_ln_b = sd["res2.net.0.bias"]
        self.r2_w1 = sd["res2.net.1.weight"].T
        self.r2_b1 = sd["res2.net.1.bias"]
        self.r2_w2 = sd["res2.net.4.weight"].T
        self.r2_b2 = sd["res2.net.4.bias"]

        self.head_ln_w = sd["head.0.weight"]
        self.head_ln_b = sd["head.0.bias"]
        self.head_w1 = sd["head.1.weight"].T
        self.head_b1 = sd["head.1.bias"]
        self.head_w2 = sd["head.3.weight"].T
        self.head_b2 = sd["head.3.bias"]

    def forward(
        self,
        dense_scaled: np.ndarray,
        u_cid_scalar: int,
        i_cids: np.ndarray,
    ) -> np.ndarray:
        u_e = self.u_emb[u_cid_scalar]  # (16,)
        i_e = self.i_emb[i_cids]        # (N, 16)
        inter_e = i_e * u_e             # (N, 16)

        n = dense_scaled.shape[0]
        d = dense_scaled.shape[1]
        e_dim = u_e.shape[0]
        x = np.empty((n, d + e_dim * 3), dtype=np.float32)
        x[:, :d] = dense_scaled
        x[:, d : d + e_dim] = u_e
        x[:, d + e_dim : d + 2 * e_dim] = i_e
        x[:, d + 2 * e_dim :] = inter_e

        h = _silu(_layer_norm(x @ self.in_w + self.in_b, self.in_ln_w, self.in_ln_b))

        r1 = _silu(_layer_norm(h, self.r1_ln_w, self.r1_ln_b) @ self.r1_w1 + self.r1_b1)
        h = h + (r1 @ self.r1_w2 + self.r1_b2)

        r2 = _silu(_layer_norm(h, self.r2_ln_w, self.r2_ln_b) @ self.r2_w1 + self.r2_b1)
        h = h + (r2 @ self.r2_w2 + self.r2_b2)

        h = _silu(_layer_norm(h, self.head_ln_w, self.head_ln_b) @ self.head_w1 + self.head_b1)
        return (h @ self.head_w2 + self.head_b2).ravel()


class HybridInferenceEngine:
    """Precomputed-catalog CPU inference engine for Hybrid K-Means + PyTorch Ranker."""

    def __init__(self, artifacts_dir: Optional[Path] = None) -> None:
        self.artifacts_dir = settings.artifacts_dir if artifacts_dir is None else artifacts_dir
        torch.set_num_threads(1)

        model_path = self.artifacts_dir / "hybrid_ranker.pt"
        pipe_path = self.artifacts_dir / "pipelines.pkl"
        catalog_path = self.artifacts_dir / "item_catalog.json"

        ckpt = torch.load(str(model_path), map_location="cpu", weights_only=True)
        self.hybrid_model = HybridDeepRanker(
            dense_dim=int(ckpt["dense_dim"]),
            num_user_clusters=int(ckpt["num_user_clusters"]),
            num_item_clusters=int(ckpt["num_item_clusters"]),
            cluster_emb_dim=int(ckpt["cluster_emb_dim"]),
            hidden_dim=int(ckpt["hidden_dim"]),
        )
        self.hybrid_model.load_state_dict(ckpt["state_dict"])
        self.hybrid_model.eval()
        self.fast_mlp = FastTorchMLPWeights(self.hybrid_model)

        with open(pipe_path, "rb") as f:
            bundle = pickle.load(f)
        self.cluster_pipe = bundle["cluster_pipe"]
        self.dense_scaler = bundle["dense_scaler"]
        self.baseline_scaler = bundle["baseline_scaler"]
        self.baseline_model = bundle["baseline_model"]

        # Precompute exact numpy parameters for user K-Means (avoid sklearn validation overhead)
        self._u_mean = self.cluster_pipe.user_scaler.mean_.astype(np.float32)
        self._u_inv_std = (
            1.0
            / np.where(
                self.cluster_pipe.user_scaler.scale_ == 0,
                1.0,
                self.cluster_pipe.user_scaler.scale_,
            )
        ).astype(np.float32)
        self._u_centers = self.cluster_pipe.user_kmeans.cluster_centers_.astype(np.float32)

        self._hyb_mean = self.dense_scaler.mean_.astype(np.float32)
        self._hyb_inv_std = (
            1.0 / np.where(self.dense_scaler.scale_ == 0, 1.0, self.dense_scaler.scale_)
        ).astype(np.float32)
        self._base_mean = self.baseline_scaler.mean_.astype(np.float32)
        self._base_inv_std = (
            1.0 / np.where(self.baseline_scaler.scale_ == 0, 1.0, self.baseline_scaler.scale_)
        ).astype(np.float32)
        self._base_coef = self.baseline_model.coef_[0].astype(np.float32)
        self._base_intercept = float(self.baseline_model.intercept_[0])

        with open(catalog_path, "r", encoding="utf-8") as f:
            raw_catalog = json.load(f)
        self.catalog: List[ItemOnlineFeatures] = [ItemOnlineFeatures(**x) for x in raw_catalog]
        self.catalog_ids: List[str] = [it.item_id for it in self.catalog]
        self.catalog_index: Dict[str, int] = {it.item_id: idx for idx, it in enumerate(self.catalog)}

        # Precompute item feature matrix and item K-Means cluster assignments/distances once
        self._cat_item_vecs = np.vstack([build_item_vector(it) for it in self.catalog]).astype(
            np.float32
        )
        self._cat_item_cids, self._cat_i_min_dist, self._cat_i_soft = (
            self.cluster_pipe.transform_items(self._cat_item_vecs)
        )
        self._cat_cats = np.array(
            [int(np.clip(it.category_idx, 0, 7)) for it in self.catalog], dtype=np.int64
        )
        self._default_pool_n = min(settings.candidate_pool_size, len(self.catalog))

    def default_candidate_ids(self, limit: int = 50) -> List[str]:
        return self.catalog_ids[:limit]

    def _fast_user_cluster(self, u_vec: np.ndarray) -> Tuple[int, float, np.ndarray]:
        u_scaled = (u_vec - self._u_mean) * self._u_inv_std
        diffs = self._u_centers - u_scaled
        u_dists = np.sqrt(np.sum(diffs * diffs, axis=1))
        u_cid = int(np.argmin(u_dists))
        u_min = float(u_dists[u_cid])
        u_soft = np.exp(-u_dists * 0.5)
        u_soft /= float(np.sum(u_soft)) + 1e-8
        return u_cid, u_min, u_soft

    def _get_item_arrays(
        self, items: Sequence[ItemOnlineFeatures]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(items)
        # Fast path for default pool slice (exact slice match)
        if (
            n == self._default_pool_n
            and items[0] is self.catalog[0]
            and items[-1] is self.catalog[n - 1]
        ):
            return (
                self._cat_item_vecs[:n],
                self._cat_item_cids[:n],
                self._cat_i_min_dist[:n],
                self._cat_i_soft[:n],
                self._cat_cats[:n],
            )

        indices: List[int] = []
        all_cached = True
        for it in items:
            idx = self.catalog_index.get(it.item_id)
            if (
                idx is None
                or it.category_idx != self.catalog[idx].category_idx
                or it.global_ctr_15m != self.catalog[idx].global_ctr_15m
            ):
                all_cached = False
                break
            indices.append(idx)

        if all_cached:
            idx_arr = np.array(indices, dtype=np.int64)
            return (
                self._cat_item_vecs[idx_arr],
                self._cat_item_cids[idx_arr],
                self._cat_i_min_dist[idx_arr],
                self._cat_i_soft[idx_arr],
                self._cat_cats[idx_arr],
            )

        i_mat = np.vstack([build_item_vector(it) for it in items]).astype(np.float32)
        i_cid, i_min_dist, i_soft = self.cluster_pipe.transform_items(i_mat)
        cats = np.array([int(np.clip(it.category_idx, 0, 7)) for it in items], dtype=np.int64)
        return i_mat, i_cid, i_min_dist, i_soft, cats

    def rank_raw(
        self,
        user: UserOnlineFeatures,
        items: Sequence[ItemOnlineFeatures],
        device_tier: int,
        network_type: int,
        hour_of_day: int,
        variant: str = "treatment",
        top_k: int = 10,
    ) -> List[Dict[str, object]]:
        """Score candidate items and return lightweight dicts for ultra-fast JSON serialization."""
        n = len(items)
        if n == 0:
            return []

        u_vec = build_user_vector(user)
        c_vec = build_context_vector(device_tier, network_type, hour_of_day)
        i_mat, i_cid, i_min_dist, i_soft, cats = self._get_item_arrays(items)

        if variant == "control":
            # V1 baseline: user(16) + item(15) + context(6) + matched_affinity(1) = 38
            x_v1 = np.empty((n, 38), dtype=np.float32)
            x_v1[:, :16] = u_vec
            x_v1[:, 16:31] = i_mat
            x_v1[:, 31:37] = c_vec
            x_v1[:, 37] = u_vec[8 + cats]
            x_v1_scaled = (x_v1 - self._base_mean) * self._base_inv_std
            scores = x_v1_scaled @ self._base_coef + self._base_intercept
            item_clusters = np.zeros(n, dtype=np.int64)
        else:
            u_cid_scalar, u_min_val, u_soft_1 = self._fast_user_cluster(u_vec)

            matched_affinity = u_vec[8 + cats]
            ctr_product = u_vec[3] * i_mat[:, 2]
            dwell_ratio = np.minimum(u_vec[5] / (i_mat[:, 4] + 1e-4), 3.0) / 3.0
            prior = self.cluster_pipe.cluster_affinity_prior[u_cid_scalar, i_cid]

            x_full = np.empty((n, self._hyb_mean.shape[0]), dtype=np.float32)
            x_full[:, :16] = u_vec
            x_full[:, 16:31] = i_mat
            x_full[:, 31:37] = c_vec
            x_full[:, 37] = matched_affinity
            x_full[:, 38] = ctr_product
            x_full[:, 39] = dwell_ratio
            x_full[:, 40] = u_min_val
            x_full[:, 41] = i_min_dist[:, 0]
            x_full[:, 42] = prior
            x_full[:, 43 : 43 + u_soft_1.shape[0]] = u_soft_1
            x_full[:, 43 + u_soft_1.shape[0] :] = i_soft

            x_scaled = (x_full - self._hyb_mean) * self._hyb_inv_std
            scores = self.fast_mlp.forward(x_scaled, u_cid_scalar, i_cid)
            item_clusters = i_cid

        k = min(top_k, n)
        if k < n:
            top_part = np.argpartition(-scores, k)[:k]
            top_indices = top_part[np.argsort(-scores[top_part])]
        else:
            top_indices = np.argsort(-scores)

        top_logits = scores[top_indices]
        top_probs = 1.0 / (1.0 + np.exp(-np.clip(top_logits, -20.0, 20.0)))

        return [
            {
                "item_id": items[idx].item_id,
                "score": round(float(prob), 6),
                "cluster_id": int(item_clusters[idx]),
                "category_idx": int(items[idx].category_idx),
            }
            for idx, prob in zip(top_indices, top_probs)
        ]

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
        return [
            RankedItem(**row)
            for row in self.rank_raw(
                user=user,
                items=items,
                device_tier=device_tier,
                network_type=network_type,
                hour_of_day=hour_of_day,
                variant=variant,
                top_k=top_k,
            )
        ]
