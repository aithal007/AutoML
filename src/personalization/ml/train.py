"""Training and evaluation pipeline for Baseline vs. K-Means + PyTorch Hybrid Ranker."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from personalization.config import settings
from personalization.ml.dataset_generator import build_synthetic_catalog_and_sessions
from personalization.ml.hybrid_ranker import (
    HybridClusterPipeline,
    HybridDeepRanker,
    evaluate_ranking_sessions,
)


def listwise_ndcg_loss(logits: torch.Tensor, relevance: torch.Tensor) -> torch.Tensor:
    """ListNet-style softmax cross-entropy weighted by exponential relevance gains."""
    gains = (2.0 ** relevance) - 1.0
    gain_sum = gains.sum(dim=-1, keepdim=True)
    # Mask sessions with no positive interactions
    has_pos = (gain_sum.squeeze(-1) > 0).float()
    target_dist = gains / torch.clamp(gain_sum, min=1e-8)
    log_probs = F.log_softmax(logits, dim=-1)
    per_session_loss = -(target_dist * log_probs).sum(dim=-1)
    return (per_session_loss * has_pos).sum() / torch.clamp(has_pos.sum(), min=1.0)


def train_and_evaluate(
    artifacts_dir: Path | None = None,
    epochs: int = 20,
    batch_sessions: int = 64,
    num_sessions: int = 3_200,
    seed: int = 42,
) -> Dict[str, float]:
    """Train V1 Baseline and V2 Hybrid K-Means + DNN rankers, evaluate NDCG@10, and save artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = artifacts_dir or settings.artifacts_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cands_per_sess = 25
    ds = build_synthetic_catalog_and_sessions(
        num_users=1_600,
        num_items=240,
        num_sessions=num_sessions,
        candidates_per_session=cands_per_sess,
        seed=seed,
    )

    # Session-level 80/20 split (prevent session leakage)
    split_session = int(0.8 * num_sessions)
    train_mask = ds.session_ids < split_session
    val_mask = ~train_mask

    # V1 Baseline features: standard linear ranker on user + item + context + matched category affinity
    # (before K-Means user/item behavioral clustering, cluster priors, and deep context-persona MLP)
    v1_base = np.hstack([ds.user_vecs, ds.item_vecs, ds.context_vecs, ds.cross_vecs[:, :1]]).astype(
        np.float32
    )
    base_scaler = StandardScaler()
    X_train_base = base_scaler.fit_transform(v1_base[train_mask])
    X_val_base = base_scaler.transform(v1_base[val_mask])
    baseline_model = LogisticRegression(max_iter=300, C=0.5)
    baseline_model.fit(X_train_base, ds.labels[train_mask])
    baseline_val_scores = baseline_model.predict_proba(X_val_base)[:, 1]
    baseline_metrics = evaluate_ranking_sessions(
        ds.session_ids[val_mask],
        ds.relevance_grades[val_mask],
        baseline_val_scores,
    )

    # V2 Full Hybrid Features: user(16) + item(15) + context(6) + cross(3) + K-Means cluster feats
    base_dense = np.hstack([ds.user_vecs, ds.item_vecs, ds.context_vecs, ds.cross_vecs]).astype(
        np.float32
    )

    cluster_pipe = HybridClusterPipeline(
        num_user_clusters=settings.num_user_clusters,
        num_item_clusters=settings.num_item_clusters,
        random_state=seed,
    )
    cluster_pipe.fit(ds.user_vecs[train_mask], ds.item_vecs[train_mask], ds.labels[train_mask])

    u_tr_cid, i_tr_cid, c_tr_feats = cluster_pipe.transform(
        ds.user_vecs[train_mask], ds.item_vecs[train_mask]
    )
    u_va_cid, i_va_cid, c_va_feats = cluster_pipe.transform(
        ds.user_vecs[val_mask], ds.item_vecs[val_mask]
    )

    dense_scaler = StandardScaler()
    X_train_hyb = dense_scaler.fit_transform(
        np.hstack([base_dense[train_mask], c_tr_feats]).astype(np.float32)
    ).astype(np.float32)
    X_val_hyb = dense_scaler.transform(
        np.hstack([base_dense[val_mask], c_va_feats]).astype(np.float32)
    ).astype(np.float32)

    # Reshape training tensors into (num_train_sessions, candidates_per_session, D) for listwise optimization
    n_train_sess = split_session
    X_tr_sess = torch.from_numpy(X_train_hyb.reshape(n_train_sess, cands_per_sess, -1))
    u_tr_sess = torch.from_numpy(u_tr_cid.reshape(n_train_sess, cands_per_sess))
    i_tr_sess = torch.from_numpy(i_tr_cid.reshape(n_train_sess, cands_per_sess))
    y_tr_sess = torch.from_numpy(ds.labels[train_mask].reshape(n_train_sess, cands_per_sess))
    rel_tr_sess = torch.from_numpy(
        ds.relevance_grades[train_mask].reshape(n_train_sess, cands_per_sess)
    )

    model = HybridDeepRanker(
        dense_dim=X_train_hyb.shape[1],
        num_user_clusters=settings.num_user_clusters,
        num_item_clusters=settings.num_item_clusters,
        cluster_emb_dim=16,
        hidden_dim=96,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce_loss = nn.BCEWithLogitsLoss()

    rng = np.random.default_rng(seed)
    model.train()
    for _epoch in range(epochs):
        perm = rng.permutation(n_train_sess)
        for start in range(0, n_train_sess, batch_sessions):
            idx = torch.from_numpy(perm[start : start + batch_sessions])
            bx = X_tr_sess[idx]
            bu = u_tr_sess[idx]
            bi = i_tr_sess[idx]
            by = y_tr_sess[idx]
            brel = rel_tr_sess[idx]

            b, c, d = bx.shape
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx.view(b * c, d), bu.view(b * c), bi.view(b * c)).view(b, c)
            loss = 0.7 * listwise_ndcg_loss(logits, brel) + 0.3 * bce_loss(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.inference_mode():
        val_logits = model(
            torch.from_numpy(X_val_hyb),
            torch.from_numpy(u_va_cid),
            torch.from_numpy(i_va_cid),
        )
        hybrid_val_scores = torch.sigmoid(val_logits).numpy()

    hybrid_metrics = evaluate_ranking_sessions(
        ds.session_ids[val_mask],
        ds.relevance_grades[val_mask],
        hybrid_val_scores,
    )

    # Ablation: DNN-Only (without K-Means user/item cluster embeddings or cluster priors)
    dnn_only_scaler = StandardScaler()
    X_tr_dnn = dnn_only_scaler.fit_transform(base_dense[train_mask]).astype(np.float32)
    X_va_dnn = dnn_only_scaler.transform(base_dense[val_mask]).astype(np.float32)
    X_tr_dnn_sess = torch.from_numpy(X_tr_dnn.reshape(n_train_sess, cands_per_sess, -1))
    zeros_tr = torch.zeros((n_train_sess, cands_per_sess), dtype=torch.long)

    dnn_only_model = HybridDeepRanker(
        dense_dim=X_tr_dnn.shape[1],
        num_user_clusters=1,
        num_item_clusters=1,
        cluster_emb_dim=4,
        hidden_dim=96,
    )
    dnn_opt = torch.optim.AdamW(dnn_only_model.parameters(), lr=2.5e-3, weight_decay=5e-5)
    dnn_only_model.train()
    for _epoch in range(max(6, epochs // 2)):
        perm = rng.permutation(n_train_sess)
        for start in range(0, n_train_sess, batch_sessions):
            idx = torch.from_numpy(perm[start : start + batch_sessions])
            bx = X_tr_dnn_sess[idx]
            by = y_tr_sess[idx]
            brel = rel_tr_sess[idx]
            b, c, d = bx.shape
            dnn_opt.zero_grad(set_to_none=True)
            logits = dnn_only_model(
                bx.view(b * c, d), zeros_tr[:b].reshape(-1), zeros_tr[:b].reshape(-1)
            ).view(b, c)
            loss = 0.7 * listwise_ndcg_loss(logits, brel) + 0.3 * bce_loss(logits, by)
            loss.backward()
            dnn_opt.step()

    dnn_only_model.eval()
    with torch.inference_mode():
        zeros_va = torch.zeros(X_va_dnn.shape[0], dtype=torch.long)
        dnn_only_scores = torch.sigmoid(
            dnn_only_model(torch.from_numpy(X_va_dnn), zeros_va, zeros_va)
        ).numpy()
    dnn_only_metrics = evaluate_ranking_sessions(
        ds.session_ids[val_mask],
        ds.relevance_grades[val_mask],
        dnn_only_scores,
    )

    ndcg10_lift_pct = (
        (hybrid_metrics.ndcg_at_10 - baseline_metrics.ndcg_at_10)
        / max(baseline_metrics.ndcg_at_10, 1e-8)
    ) * 100.0
    kmeans_ablation_lift_pct = (
        (hybrid_metrics.ndcg_at_10 - dnn_only_metrics.ndcg_at_10)
        / max(dnn_only_metrics.ndcg_at_10, 1e-8)
    ) * 100.0

    # Save PyTorch weights cleanly (no TorchScript Python 3.14 deprecation warnings)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "dense_dim": int(X_train_hyb.shape[1]),
            "num_user_clusters": int(settings.num_user_clusters),
            "num_item_clusters": int(settings.num_item_clusters),
            "cluster_emb_dim": 16,
            "hidden_dim": 96,
        },
        out_dir / "hybrid_ranker.pt",
    )

    with open(out_dir / "pipelines.pkl", "wb") as f:
        pickle.dump(
            {
                "cluster_pipe": cluster_pipe,
                "dense_scaler": dense_scaler,
                "baseline_scaler": base_scaler,
                "baseline_model": baseline_model,
            },
            f,
        )

    with open(out_dir / "item_catalog.json", "w", encoding="utf-8") as f:
        json.dump([it.model_dump() for it in ds.items], f)

    with open(out_dir / "sample_users.json", "w", encoding="utf-8") as f:
        sample_u_list = list(ds.users.values())[:200]
        json.dump([u.model_dump() for u in sample_u_list], f)

    metrics_summary = {
        "baseline_ndcg_at_5": round(baseline_metrics.ndcg_at_5, 5),
        "baseline_ndcg_at_10": round(baseline_metrics.ndcg_at_10, 5),
        "baseline_mrr_at_10": round(baseline_metrics.mrr_at_10, 5),
        "dnn_only_ndcg_at_10": round(dnn_only_metrics.ndcg_at_10, 5),
        "hybrid_ndcg_at_5": round(hybrid_metrics.ndcg_at_5, 5),
        "hybrid_ndcg_at_10": round(hybrid_metrics.ndcg_at_10, 5),
        "hybrid_mrr_at_10": round(hybrid_metrics.mrr_at_10, 5),
        "ndcg_at_10_relative_lift_pct": round(ndcg10_lift_pct, 2),
        "kmeans_ablation_lift_pct": round(kmeans_ablation_lift_pct, 2),
        "num_train_rows": int(train_mask.sum()),
        "num_val_rows": int(val_mask.sum()),
    }
    with open(out_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    return metrics_summary


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
