"""Synthetic multi-segment lock-screen session dataset generator for training & evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from personalization.ml.feature_engineering import (
    build_context_vector,
    build_item_vector,
    build_user_vector,
)
from personalization.schemas import ItemOnlineFeatures, UserOnlineFeatures


@dataclass
class SessionDataset:
    session_ids: np.ndarray
    user_ids: List[str]
    item_indices: np.ndarray
    user_vecs: np.ndarray
    item_vecs: np.ndarray
    context_vecs: np.ndarray
    cross_vecs: np.ndarray
    labels: np.ndarray
    relevance_grades: np.ndarray
    users: Dict[str, UserOnlineFeatures]
    items: List[ItemOnlineFeatures]


def build_synthetic_catalog_and_sessions(
    num_users: int = 800,
    num_items: int = 240,
    num_sessions: int = 1_600,
    candidates_per_session: int = 25,
    seed: int = 42,
) -> SessionDataset:
    """Create realistic lock-screen user/item catalog with latent behavioral segments.

    Each user belongs to one of 8 behavioral personas (e.g., morning finance commuter,
    late-night gamer/entertainment, sports follower) with nonlinear cluster-context
    engagement dynamics that a K-Means + DNN hybrid ranker models much better than
    a simple linear/popularity baseline.
    """
    rng = np.random.default_rng(seed)
    num_personas = 8

    # Generate diverse item catalog with 8 latent embeddings per category
    items: List[ItemOnlineFeatures] = []
    item_vecs_list: List[np.ndarray] = []
    item_personas = rng.integers(0, num_personas, size=num_items)
    for idx in range(num_items):
        cat_idx = int(item_personas[idx] % 8)
        emb = rng.normal(0.0, 0.25, size=8)
        emb[cat_idx] += 1.25  # distinctive topic signature
        freshness = float(rng.exponential(scale=4.0))
        quality = float(np.clip(rng.beta(2.2, 2.5), 0.1, 0.98))
        global_ctr = float(np.clip(0.03 + 0.10 * quality + rng.normal(0, 0.015), 0.01, 0.35))
        item = ItemOnlineFeatures(
            item_id=f"item_{idx:04d}",
            category_idx=cat_idx,
            freshness_hours=round(freshness, 3),
            global_ctr_15m=round(global_ctr, 4),
            global_ctr_1h=round(global_ctr * rng.uniform(0.9, 1.1), 4),
            avg_dwell_ms=float(rng.integers(900, 9500)),
            impression_velocity_1m=float(rng.uniform(0.5, 45.0)),
            quality_score=round(quality, 4),
            content_embedding=[round(float(x), 4) for x in emb],
            updated_at_ms=1_780_000_000_000,
        )
        items.append(item)
        item_vecs_list.append(build_item_vector(item))

    item_bank = np.vstack(item_vecs_list)

    # Generate users across personas
    users: Dict[str, UserOnlineFeatures] = {}
    user_list: List[UserOnlineFeatures] = []
    user_personas = rng.integers(0, num_personas, size=num_users)
    user_vecs_list: List[np.ndarray] = []
    for uid in range(num_users):
        persona = int(user_personas[uid])
        aff = rng.dirichlet(np.ones(8) * 0.4)
        aff[persona] += 0.45
        aff[(persona + 3) % 8] += 0.20
        aff /= aff.sum()

        base_ctr = float(np.clip(0.04 + 0.06 * (persona % 3) + rng.normal(0, 0.015), 0.015, 0.3))
        u = UserOnlineFeatures(
            user_id=f"u_{uid:06d}",
            total_impressions=float(rng.integers(20, 2500)),
            total_clicks=float(rng.integers(2, 350)),
            ctr_1m=round(base_ctr * rng.uniform(0.85, 1.25), 4),
            ctr_15m=round(base_ctr, 4),
            ctr_1h=round(base_ctr * rng.uniform(0.9, 1.1), 4),
            avg_dwell_ms=float(rng.integers(800, 11000)),
            recency_seconds=float(rng.integers(10, 7200)),
            unlock_frequency_1h=float(rng.integers(1, 22)),
            category_affinity=[round(float(x), 5) for x in aff],
            updated_at_ms=1_780_000_000_000,
        )
        users[u.user_id] = u
        user_list.append(u)
        user_vecs_list.append(build_user_vector(u))

    user_bank = np.vstack(user_vecs_list)

    total_rows = num_sessions * candidates_per_session
    session_ids = np.repeat(np.arange(num_sessions, dtype=np.int64), candidates_per_session)
    sess_user_idx = rng.integers(0, num_users, size=num_sessions)
    row_user_idx = np.repeat(sess_user_idx, candidates_per_session)

    # Sample unique-ish candidate items per session
    row_item_idx = np.empty(total_rows, dtype=np.int64)
    for s in range(num_sessions):
        chosen = rng.choice(num_items, size=candidates_per_session, replace=False)
        row_item_idx[s * candidates_per_session : (s + 1) * candidates_per_session] = chosen

    sess_device = rng.choice([0, 1, 2], size=num_sessions, p=[0.2, 0.55, 0.25])
    sess_network = rng.choice([0, 1, 2], size=num_sessions, p=[0.1, 0.45, 0.45])
    sess_hour = rng.integers(0, 24, size=num_sessions)

    row_device = np.repeat(sess_device, candidates_per_session)
    row_network = np.repeat(sess_network, candidates_per_session)
    row_hour = np.repeat(sess_hour, candidates_per_session)

    user_vecs = user_bank[row_user_idx]
    item_vecs = item_bank[row_item_idx]
    context_vecs = np.vstack(
        [
            build_context_vector(int(d), int(n), int(h))
            for d, n, h in zip(sess_device, sess_network, sess_hour)
        ]
    )
    context_vecs = np.repeat(context_vecs, candidates_per_session, axis=0)

    # Compute cross features
    row_cat = np.array([items[i].category_idx for i in row_item_idx], dtype=np.int64)
    matched_aff = user_vecs[np.arange(total_rows), 8 + row_cat]
    ctr_prod = user_vecs[:, 3] * item_vecs[:, 2]
    dwell_ratio = np.minimum(user_vecs[:, 5] / (item_vecs[:, 4] + 1e-4), 3.0) / 3.0
    cross_vecs = np.stack([matched_aff, ctr_prod, dwell_ratio], axis=1).astype(np.float32)

    u_persona = user_personas[row_user_idx]
    i_persona = item_personas[row_item_idx]

    # Nonlinear context-persona interactions:
    # Each persona shifts preferred topics across morning commute, workday, and evening leisure
    morning_mask = (row_hour >= 6) & (row_hour <= 10)
    workday_mask = (row_hour >= 11) & (row_hour <= 18)
    evening_mask = (row_hour >= 19) | (row_hour <= 5)

    # Time-conditioned target persona for each user segment
    active_target_persona = np.where(
        morning_mask,
        (u_persona + 1) % num_personas,
        np.where(workday_mask, u_persona, (u_persona + 4) % num_personas),
    )
    exact_persona_match = (u_persona == i_persona).astype(np.float32)
    contextual_persona_match = (active_target_persona == i_persona).astype(np.float32)
    secondary_match = ((u_persona + 3) % num_personas == i_persona).astype(np.float32)

    wifi_dwell_boost = ((row_network == 2) & (item_vecs[:, 4] > 0.72)).astype(np.float32)
    flagship_tech_boost = ((row_device == 2) & (row_cat == 1)).astype(np.float32)
    low_net_short_boost = ((row_network == 0) & (item_vecs[:, 4] < 0.72)).astype(np.float32)

    emb_dot = np.sum(user_vecs[:, 8:16] * item_vecs[:, 7:15], axis=1)
    true_utility = (
        1.0 * exact_persona_match
        + 2.4 * contextual_persona_match
        + 0.9 * secondary_match
        + 0.9 * matched_aff
        + 0.6 * emb_dot
        + 1.0 * wifi_dwell_boost
        + 0.9 * flagship_tech_boost
        + 0.8 * low_net_short_boost
        + 0.5 * item_vecs[:, 1]  # freshness
        + 0.4 * item_vecs[:, 6]  # quality
        - 2.5
        + rng.normal(0.0, 0.25, size=total_rows)
    )

    prob = 1.0 / (1.0 + np.exp(-true_utility))
    labels = rng.binomial(1, np.clip(prob, 0.01, 0.99)).astype(np.float32)

    # Graded relevance (0=skip, 1=click, 2=deep dwell/share) for realistic NDCG@10
    deep_dwell = (labels == 1.0) & (prob > 0.55)
    relevance_grades = labels.copy()
    relevance_grades[deep_dwell] = 2.0

    session_user_ids = [f"u_{int(uid):06d}" for uid in sess_user_idx]

    return SessionDataset(
        session_ids=session_ids,
        user_ids=session_user_ids,
        item_indices=row_item_idx,
        user_vecs=user_vecs,
        item_vecs=item_vecs,
        context_vecs=context_vecs,
        cross_vecs=cross_vecs,
        labels=labels,
        relevance_grades=relevance_grades,
        users=users,
        items=items,
    )
