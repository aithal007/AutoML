"""Shared feature extraction logic for offline training and online Redis serving."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np

from personalization.schemas import ItemOnlineFeatures, UserOnlineFeatures

USER_DENSE_DIM = 16
ITEM_DENSE_DIM = 15
CONTEXT_DENSE_DIM = 6


def build_user_vector(user: UserOnlineFeatures) -> np.ndarray:
    """Convert UserOnlineFeatures into a normalized 16-D float32 behavioral vector."""
    affinity = list(user.category_affinity[:8])
    if len(affinity) < 8:
        affinity.extend([0.125] * (8 - len(affinity)))

    vec = np.array(
        [
            np.log1p(max(user.total_impressions, 0.0)) / 10.0,
            np.log1p(max(user.total_clicks, 0.0)) / 8.0,
            float(np.clip(user.ctr_1m, 0.0, 1.0)),
            float(np.clip(user.ctr_15m, 0.0, 1.0)),
            float(np.clip(user.ctr_1h, 0.0, 1.0)),
            np.log1p(max(user.avg_dwell_ms, 0.0)) / 10.0,
            1.0 / (1.0 + max(user.recency_seconds, 0.0) / 3600.0),
            np.log1p(max(user.unlock_frequency_1h, 0.0)) / 5.0,
            *affinity,
        ],
        dtype=np.float32,
    )
    return vec


def build_item_vector(item: ItemOnlineFeatures) -> np.ndarray:
    """Convert ItemOnlineFeatures into a normalized 15-D float32 content vector."""
    emb = list(item.content_embedding[:8])
    if len(emb) < 8:
        emb.extend([0.0] * (8 - len(emb)))

    vec = np.array(
        [
            float(item.category_idx) / 7.0,
            1.0 / (1.0 + max(item.freshness_hours, 0.0) / 12.0),
            float(np.clip(item.global_ctr_15m, 0.0, 1.0)),
            float(np.clip(item.global_ctr_1h, 0.0, 1.0)),
            np.log1p(max(item.avg_dwell_ms, 0.0)) / 10.0,
            np.log1p(max(item.impression_velocity_1m, 0.0)) / 8.0,
            float(np.clip(item.quality_score, 0.0, 1.0)),
            *emb,
        ],
        dtype=np.float32,
    )
    return vec


def build_context_vector(device_tier: int, network_type: int, hour_of_day: int) -> np.ndarray:
    """Encode cyclical time and device/network context into a 6-D float32 vector."""
    angle = 2.0 * np.pi * (hour_of_day % 24) / 24.0
    return np.array(
        [
            float(np.clip(device_tier, 0, 2)) / 2.0,
            float(np.clip(network_type, 0, 2)) / 2.0,
            np.sin(angle),
            np.cos(angle),
            1.0 if 7 <= hour_of_day <= 10 else 0.0,  # morning commute lock-screen spike
            1.0 if 20 <= hour_of_day <= 23 else 0.0,  # evening leisure peak
        ],
        dtype=np.float32,
    )


def build_pair_interaction_features(
    user: UserOnlineFeatures,
    items: Sequence[ItemOnlineFeatures],
    device_tier: int,
    network_type: int,
    hour_of_day: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build vectorized (N, D) user, item, context, and cross-interaction arrays."""
    n = len(items)
    u_vec = build_user_vector(user)
    u_mat = np.broadcast_to(u_vec, (n, USER_DENSE_DIM)).copy()
    i_mat = np.vstack([build_item_vector(it) for it in items]).astype(np.float32)
    c_vec = build_context_vector(device_tier, network_type, hour_of_day)
    c_mat = np.broadcast_to(c_vec, (n, CONTEXT_DENSE_DIM)).copy()

    # Explicit cross features: user's affinity for each item's category + CTR product
    user_aff = u_vec[8:16]
    cat_indices = np.array([int(np.clip(it.category_idx, 0, 7)) for it in items], dtype=np.int64)
    matched_affinity = user_aff[cat_indices]
    ctr_product = u_vec[3] * i_mat[:, 2]
    dwell_ratio = np.minimum(u_vec[5] / (i_mat[:, 4] + 1e-4), 3.0) / 3.0
    cross = np.stack([matched_affinity, ctr_product, dwell_ratio], axis=1).astype(np.float32)

    return u_mat, i_mat, c_mat, cross
