"""Tests for K-Means clustering, PyTorch HybridDeepRanker, and NDCG evaluation."""

from __future__ import annotations

import numpy as np
import torch

from personalization.ml.hybrid_ranker import (
    HybridClusterPipeline,
    HybridDeepRanker,
    compute_ndcg_for_session,
    evaluate_ranking_sessions,
)
from personalization.ml.train import train_and_evaluate


def test_ndcg_perfect_and_reversed_order():
    y_true = np.array([2.0, 1.0, 0.0, 0.0])
    perfect_scores = np.array([0.9, 0.7, 0.2, 0.1])
    bad_scores = np.array([0.1, 0.2, 0.7, 0.9])

    assert np.isclose(compute_ndcg_for_session(y_true, perfect_scores, k=10), 1.0)
    assert compute_ndcg_for_session(y_true, bad_scores, k=10) < 0.6


def test_hybrid_cluster_and_ranker_forward_pass():
    rng = np.random.default_rng(11)
    u_vecs = rng.normal(size=(120, 16)).astype(np.float32)
    i_vecs = rng.normal(size=(120, 15)).astype(np.float32)
    labels = rng.integers(0, 2, size=120).astype(np.float32)

    cluster_pipe = HybridClusterPipeline(num_user_clusters=4, num_item_clusters=3, random_state=11)
    cluster_pipe.fit(u_vecs, i_vecs, labels)
    u_cid, i_cid, c_feats = cluster_pipe.transform(u_vecs, i_vecs)

    assert u_cid.shape == (120,)
    assert i_cid.shape == (120,)
    assert c_feats.shape == (120, 10)  # 2 min dists + 1 prior + 4 u_soft + 3 i_soft

    dense = np.hstack([u_vecs, i_vecs, c_feats]).astype(np.float32)
    model = HybridDeepRanker(
        dense_dim=dense.shape[1],
        num_user_clusters=4,
        num_item_clusters=3,
    )
    out = model(
        torch.from_numpy(dense),
        torch.from_numpy(u_cid),
        torch.from_numpy(i_cid),
    )
    assert out.shape == (120,)


def test_evaluate_ranking_sessions():
    sids = np.array([0, 0, 0, 1, 1, 1])
    y_true = np.array([1.0, 0.0, 0.0, 2.0, 1.0, 0.0])
    y_score = np.array([0.9, 0.2, 0.1, 0.8, 0.5, 0.1])
    metrics = evaluate_ranking_sessions(sids, y_true, y_score)
    assert np.isclose(metrics.ndcg_at_10, 1.0)
    assert np.isclose(metrics.mrr_at_10, 1.0)


def test_train_and_evaluate_beats_baseline(tmp_path):
    summary = train_and_evaluate(artifacts_dir=tmp_path, epochs=6, seed=42)
    assert summary["hybrid_ndcg_at_10"] > summary["baseline_ndcg_at_10"]
    assert summary["ndcg_at_10_relative_lift_pct"] > 0.0
    assert (tmp_path / "hybrid_ranker.pt").exists()
    assert (tmp_path / "pipelines.pkl").exists()
    assert (tmp_path / "model_metrics.json").exists()
