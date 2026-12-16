"""Pydantic schemas and event contracts for the personalization engine."""

from enum import Enum
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class EventType(str, Enum):
    IMPRESSION = "impression"
    CLICK = "click"
    DISMISS = "dismiss"
    DWELL = "dwell"
    SHARE = "share"


class ContentCategory(str, Enum):
    WORLD_NEWS = "world_news"
    TECH = "tech"
    SPORTS = "sports"
    FINANCE = "finance"
    ENTERTAINMENT = "entertainment"
    SCIENCE = "science"
    LIFESTYLE = "lifestyle"
    GAMING = "gaming"


class LockScreenEvent(BaseModel):
    """Schema for incoming lock-screen content interaction events."""

    event_id: str
    user_id: str
    item_id: str
    category: ContentCategory
    event_type: EventType
    dwell_time_ms: int = Field(default=0, ge=0)
    device_tier: int = Field(default=1, ge=0, le=2)  # 0=low, 1=mid, 2=flagship
    network_type: int = Field(default=1, ge=0, le=2)  # 0=3G, 1=4G/5G, 2=WiFi
    hour_of_day: int = Field(default=12, ge=0, le=23)
    position: int = Field(default=0, ge=0)
    timestamp_ms: int = Field(..., gt=0)


class UserOnlineFeatures(BaseModel):
    """Real-time user behavioral feature vector stored in Redis."""

    user_id: str
    total_impressions: float = 0.0
    total_clicks: float = 0.0
    ctr_1m: float = 0.05
    ctr_15m: float = 0.05
    ctr_1h: float = 0.05
    avg_dwell_ms: float = 1200.0
    recency_seconds: float = 3600.0
    unlock_frequency_1h: float = 1.0
    category_affinity: List[float] = Field(default_factory=lambda: [0.125] * 8)
    updated_at_ms: int = 0


class ItemOnlineFeatures(BaseModel):
    """Real-time content item feature vector stored in Redis."""

    item_id: str
    category_idx: int = 0
    freshness_hours: float = 1.0
    global_ctr_15m: float = 0.05
    global_ctr_1h: float = 0.05
    avg_dwell_ms: float = 1500.0
    impression_velocity_1m: float = 1.0
    quality_score: float = 0.5
    content_embedding: List[float] = Field(default_factory=lambda: [0.0] * 8)
    updated_at_ms: int = 0


class RankRequest(BaseModel):
    """Request payload for real-time lock-screen content ranking."""

    user_id: str
    candidate_item_ids: Optional[List[str]] = None
    top_k: int = Field(default=10, ge=1, le=50)
    device_tier: int = Field(default=1, ge=0, le=2)
    network_type: int = Field(default=2, ge=0, le=2)
    hour_of_day: int = Field(default=12, ge=0, le=23)
    force_variant: Optional[str] = None


class RankedItem(BaseModel):
    """Single ranked content item with score and explainability metadata."""

    item_id: str
    score: float
    cluster_id: int
    category_idx: int


class RankResponse(BaseModel):
    """Response payload returned by the FastAPI ranking microservice."""

    request_id: str
    user_id: str
    experiment_id: str
    variant: str
    items: List[RankedItem]
    redis_fetch_ms: float
    inference_ms: float
    total_latency_ms: float


class ABExperimentRecord(BaseModel):
    """Observation record logged for automated A/B experiment evaluation."""

    user_id: str
    variant: str  # "control" or "treatment"
    pre_experiment_ctr: float
    ndcg_at_10: float
    ctr: float
    dwell_time_ms: float


class ABReport(BaseModel):
    """Statistical evaluation summary for an A/B experiment."""

    experiment_id: str
    control_n: int
    treatment_n: int
    srm_p_value: float
    srm_passed: bool
    control_ndcg_mean: float
    treatment_ndcg_mean: float
    ndcg_relative_lift_pct: float
    cuped_ndcg_lift_pct: float
    p_value_ndcg: float
    cuped_p_value_ndcg: float
    ci_95_lower_pct: float
    ci_95_upper_pct: float
    control_ctr_mean: float
    treatment_ctr_mean: float
    ctr_relative_lift_pct: float
    p_value_ctr: float
    statistically_significant: bool
    decision: str
    summary: str
