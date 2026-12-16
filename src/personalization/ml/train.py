"""Training and evaluation pipeline for Baseline vs. K-Means + PyTorch Hybrid Ranker."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from personalization.config import settings
from personalization.ml.dataset_generator import build_synthetic_catalog_and_sessions
from personalization.ml.hybrid_ranker import (
    HybridClusterPipeline,
    HybridDeepRanker,
    evaluate_ranking_sessions,
)


def train_and_evaluate(
    artifacts_dir: Path | None = None,
    epochs: int = 12,
    batch_size: int = 1024,
    seed: int = 42,
) -> Dict[str, float]:
    """Train Baseline and Hybrid K-Means + DNN rankers, evaluate NDCG@10, and save artifacts."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = artifacts_dir or settings.artifacts_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = build_synthetic_catalog_and_sessions(
        num_users=800,
        num_items=240,
        num_sessions=1_600,
        candidates_per_session=25,
        seed=seed,
    )

    # Session-level 80/20 split (prevent session leakage)
    max_session = int(ds.session_ids.max())
    split_session = int(0.8 * (max_session + 1))
    train_mask = ds.session_ids < split_session
    val_mask = ~train_mask

    base_dense = np.hstack([ds.user_vecs, ds.item_vecs, ds.context_vecs, ds.cross_vecs]).astype(
        np.float32
    )

    # 1) Train Baseline Ranker (LogisticRegression on dense features without K-Means/DNN)
    base_scaler = StandardScaler()
    X_train_base = base_scaler.fit_transform(base_dense[train_mask])
    X_val_base = base_scaler.transform(base_dense[val_mask])
    baseline_model = LogisticRegression(max_iter=300, C=0.5)
    baseline_model.fit(X_train_base, ds.labels[train_mask])
    baseline_val_scores = baseline_model.predict_proba(X_val_base)[:, 1]
    baseline_metrics = evaluate_ranking_sessions(
        ds.session_ids[val_mask],
        ds.relevance_grades[val_mask],
        baseline_val_scores,
    )

    # 2) Fit K-Means Hybrid Cluster Pipeline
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

    # 3) Train PyTorch HybridDeepRanker
    model = HybridDeepRanker(
        dense_dim=X_train_hyb.shape[1],
        num_user_clusters=settings.num_user_clusters,
        num_item_clusters=settings.num_item_clusters,
        cluster_emb_dim=16,
        hidden_dim=128,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_train_hyb),
            torch.from_numpy(u_tr_cid),
            torch.from_numpy(i_tr_cid),
            torch.from_numpy(ds.labels[train_mask]),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    model.train()
    for _epoch in range(epochs):
        for bx, bu, bi, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx, bu, bi)
            loss = criterion(logits, by)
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

    ndcg10_lift_pct = (
        (hybrid_metrics.ndcg_at_10 - baseline_metrics.ndcg_at_10)
        / max(baseline_metrics.ndcg_at_10, 1e-8)
    ) * 100.0

    # Export TorchScript model for fast CPU serving
    sample_x = torch.zeros((1, X_train_hyb.shape[1]), dtype=torch.float32)
    sample_u = torch.zeros((1,), dtype=torch.long)
    sample_i = torch.zeros((1,), dtype=torch.long)
    traced_model = torch.jit.trace(model, (sample_x, sample_u, sample_i))
    traced_model.save(str(out_dir / "hybrid_ranker.pt"))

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
        "hybrid_ndcg_at_5": round(hybrid_metrics.ndcg_at_5, 5),
        "hybrid_ndcg_at_10": round(hybrid_metrics.ndcg_at_10, 5),
        "hybrid_mrr_at_10": round(hybrid_metrics.mrr_at_10, 5),
        "ndcg_at_10_relative_lift_pct": round(ndcg10_lift_pct, 2),
        "num_train_rows": int(train_mask.sum()),
        "num_val_rows": int(val_mask.sum()),
    }
    with open(out_dir / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    return metrics_summary


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))
