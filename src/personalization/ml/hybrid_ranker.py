"""Hybrid Ranker combining K-Means behavioral clustering and a PyTorch Deep Neural Network."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler


class ResidualBlock(nn.Module):
    """Lightweight pre-norm residual block for sub-5ms CPU ranker inference."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class HybridDeepRanker(nn.Module):
    """Deep neural ranker fused with K-Means user/item cluster embeddings and distances."""

    def __init__(
        self,
        dense_dim: int,
        num_user_clusters: int = 16,
        num_item_clusters: int = 12,
        cluster_emb_dim: int = 16,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.user_cluster_emb = nn.Embedding(num_user_clusters, cluster_emb_dim)
        self.item_cluster_emb = nn.Embedding(num_item_clusters, cluster_emb_dim)

        # Bilinear cluster-affinity interaction + concatenation
        in_dim = dense_dim + (cluster_emb_dim * 3)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=0.1)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        dense_features: torch.Tensor,
        user_cluster_ids: torch.Tensor,
        item_cluster_ids: torch.Tensor,
    ) -> torch.Tensor:
        u_emb = self.user_cluster_emb(user_cluster_ids)
        i_emb = self.item_cluster_emb(item_cluster_ids)
        interaction_emb = u_emb * i_emb
        x = torch.cat([dense_features, u_emb, i_emb, interaction_emb], dim=-1)
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class HybridClusterPipeline:
    """Two-sided K-Means clusterer (User segments + Content clusters) with distance features."""

    def __init__(
        self,
        num_user_clusters: int = 16,
        num_item_clusters: int = 12,
        random_state: int = 42,
    ) -> None:
        self.num_user_clusters = num_user_clusters
        self.num_item_clusters = num_item_clusters
        self.user_scaler = StandardScaler()
        self.item_scaler = StandardScaler()
        self.user_kmeans = MiniBatchKMeans(
            n_clusters=num_user_clusters,
            random_state=random_state,
            batch_size=1024,
            n_init=5,
        )
        self.item_kmeans = MiniBatchKMeans(
            n_clusters=num_item_clusters,
            random_state=random_state,
            batch_size=1024,
            n_init=5,
        )
        self.cluster_affinity_prior: np.ndarray = np.full(
            (num_user_clusters, num_item_clusters), 0.1, dtype=np.float32
        )

    def fit(
        self,
        user_vecs: np.ndarray,
        item_vecs: np.ndarray,
        labels: np.ndarray,
    ) -> "HybridClusterPipeline":
        u_scaled = self.user_scaler.fit_transform(user_vecs)
        i_scaled = self.item_scaler.fit_transform(item_vecs)

        u_clusters = self.user_kmeans.fit_predict(u_scaled)
        i_clusters = self.item_kmeans.fit_predict(i_scaled)

        # Compute smoothed empirical cluster-to-cluster CTR/relevance prior
        counts = np.full((self.num_user_clusters, self.num_item_clusters), 5.0, dtype=np.float32)
        sums = np.full((self.num_user_clusters, self.num_item_clusters), 0.5, dtype=np.float32)
        np.add.at(counts, (u_clusters, i_clusters), 1.0)
        np.add.at(sums, (u_clusters, i_clusters), labels.astype(np.float32))
        self.cluster_affinity_prior = sums / counts
        return self

    def transform_users(self, user_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (u_ids, u_min_dist, u_soft) for a batch of unique users."""
        u_scaled = self.user_scaler.transform(user_vecs)
        u_dists = self.user_kmeans.transform(u_scaled).astype(np.float32)
        u_ids = np.argmin(u_dists, axis=1).astype(np.int64)
        u_min_dist = np.min(u_dists, axis=1, keepdims=True)
        u_soft = np.exp(-u_dists * 0.5)
        u_soft /= np.sum(u_soft, axis=1, keepdims=True) + 1e-8
        return u_ids, u_min_dist, u_soft

    def transform_items(self, item_vecs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (i_ids, i_min_dist, i_soft) for candidate items (cacheable)."""
        i_scaled = self.item_scaler.transform(item_vecs)
        i_dists = self.item_kmeans.transform(i_scaled).astype(np.float32)
        i_ids = np.argmin(i_dists, axis=1).astype(np.int64)
        i_min_dist = np.min(i_dists, axis=1, keepdims=True)
        i_soft = np.exp(-i_dists * 0.5)
        i_soft /= np.sum(i_soft, axis=1, keepdims=True) + 1e-8
        return i_ids, i_min_dist, i_soft

    def transform(
        self,
        user_vecs: np.ndarray,
        item_vecs: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (user_cluster_ids, item_cluster_ids, cluster_distance_and_prior_feats)."""
        u_ids, u_min_dist, u_soft = self.transform_users(user_vecs)
        i_ids, i_min_dist, i_soft = self.transform_items(item_vecs)

        prior = self.cluster_affinity_prior[u_ids, i_ids][:, None]
        cluster_feats = np.hstack([u_min_dist, i_min_dist, prior, u_soft, i_soft]).astype(
            np.float32
        )
        return u_ids, i_ids, cluster_feats


@dataclass
class RankingMetrics:
    ndcg_at_5: float
    ndcg_at_10: float
    mrr_at_10: float


def compute_ndcg_for_session(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain @ K for one ranked session."""
    order = np.argsort(-y_score)[:k]
    gains = (2.0 ** y_true[order]) - 1.0
    discounts = np.log2(np.arange(2, len(order) + 2))
    dcg = float(np.sum(gains / discounts))

    ideal_order = np.argsort(-y_true)[:k]
    ideal_gains = (2.0 ** y_true[ideal_order]) - 1.0
    ideal_discounts = np.log2(np.arange(2, len(ideal_order) + 2))
    idcg = float(np.sum(ideal_gains / ideal_discounts))
    if idcg <= 1e-12:
        return 0.0
    return dcg / idcg


def evaluate_ranking_sessions(
    session_ids: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> RankingMetrics:
    """Aggregate NDCG@5, NDCG@10, and MRR@10 across all evaluation sessions."""
    ndcg5_list: List[float] = []
    ndcg10_list: List[float] = []
    mrr10_list: List[float] = []

    # Group by contiguous or unique session_ids
    unique_sessions, start_idx = np.unique(session_ids, return_index=True)
    order_by_session = np.argsort(session_ids, kind="mergesort")
    sorted_sids = session_ids[order_by_session]
    sorted_true = y_true[order_by_session]
    sorted_score = y_score[order_by_session]

    _, boundaries = np.unique(sorted_sids, return_index=True)
    boundaries = list(boundaries) + [len(sorted_sids)]

    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        yt = sorted_true[s:e]
        ys = sorted_score[s:e]
        if np.sum(yt) <= 0:
            continue
        ndcg5_list.append(compute_ndcg_for_session(yt, ys, k=5))
        ndcg10_list.append(compute_ndcg_for_session(yt, ys, k=10))

        top10 = np.argsort(-ys)[:10]
        hits = np.where(yt[top10] > 0)[0]
        mrr10_list.append(1.0 / (hits[0] + 1) if len(hits) > 0 else 0.0)

    return RankingMetrics(
        ndcg_at_5=float(np.mean(ndcg5_list)) if ndcg5_list else 0.0,
        ndcg_at_10=float(np.mean(ndcg10_list)) if ndcg10_list else 0.0,
        mrr_at_10=float(np.mean(mrr10_list)) if mrr10_list else 0.0,
    )
