"""FastAPI microservice serving real-time lock-screen personalization."""

from __future__ import annotations

import itertools
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List

import orjson
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from personalization.ab_testing.experiment_engine import (
    assign_variant,
    evaluate_experiment,
    required_sample_size_per_arm,
)
from personalization.config import settings
from personalization.schemas import (
    ABExperimentRecord,
    ABReport,
    ItemOnlineFeatures,
    LockScreenEvent,
    RankRequest,
    RankResponse,
    UserOnlineFeatures,
)
from personalization.serving.feature_store import RedisFeatureStore
from personalization.serving.inference import HybridInferenceEngine

REQUEST_COUNT = Counter(
    "personalization_rank_requests_total",
    "Total ranking requests",
    ["variant"],
)
_REQ_COUNT_CONTROL = REQUEST_COUNT.labels(variant="control")
_REQ_COUNT_TREATMENT = REQUEST_COUNT.labels(variant="treatment")
_REQ_PREFIX = uuid.uuid4().hex[:20]
_REQ_SEQ = itertools.count(1)
REQUEST_LATENCY = Histogram(
    "personalization_rank_latency_ms",
    "End-to-end ranking latency in milliseconds",
    buckets=(2, 5, 10, 15, 20, 30, 40, 60, 100, 250),
)
REDIS_LATENCY = Histogram(
    "personalization_redis_fetch_ms",
    "Redis feature fetch latency in milliseconds",
    buckets=(0.5, 1, 2, 3, 5, 10, 20, 50),
)


class AppState:
    feature_store: RedisFeatureStore
    engine: HybridInferenceEngine
    ab_records: List[ABExperimentRecord]


state = AppState()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.feature_store = RedisFeatureStore()
    await state.feature_store.connect()
    state.engine = HybridInferenceEngine()
    state.ab_records = []

    # Warm Redis with item catalog and sample user profiles if available
    await state.feature_store.upsert_items_batch(state.engine.catalog)
    sample_users_path = settings.artifacts_dir / "sample_users.json"
    if sample_users_path.exists():
        with open(sample_users_path, "r", encoding="utf-8") as f:
            raw_users = json.load(f)
        await state.feature_store.upsert_users_batch(
            [UserOnlineFeatures(**u) for u in raw_users]
        )

    yield
    await state.feature_store.close()


app = FastAPI(
    title="Real-Time Content Personalization Engine",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health_check() -> Dict[str, object]:
    redis_ok = await state.feature_store.ping()
    return {
        "status": "ok" if redis_ok else "degraded",
        "redis_connected": redis_ok,
        "catalog_size": len(state.engine.catalog),
        "experiment_id": settings.experiment_id,
    }


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/rank", response_model=RankResponse)
async def rank_content(request: Request) -> Response:
    t_start = time.perf_counter()
    raw_body = await request.body()
    try:
        data = orjson.loads(raw_body)
        user_id = str(data["user_id"])
        candidate_item_ids = data.get("candidate_item_ids")
        top_k = int(data.get("top_k", 10))
        device_tier = int(data.get("device_tier", 1))
        network_type = int(data.get("network_type", 2))
        hour_of_day = int(data.get("hour_of_day", 12))
        force_variant = data.get("force_variant")
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid RankRequest payload: {exc}") from exc

    variant = force_variant or assign_variant(
        user_id=user_id,
        experiment_id=settings.experiment_id,
        treatment_ratio=settings.traffic_split_treatment,
    )
    if candidate_item_ids is None:
        candidate_ids = state.engine.default_candidate_ids(settings.candidate_pool_size)
        user_feat, item_feats, redis_ms = await state.feature_store.get_user_and_items(
            user_id=user_id,
            item_ids=candidate_ids,
        )
    else:
        user_feat, item_feats, redis_ms = await state.feature_store.get_user_and_items(
            user_id=user_id,
            item_ids=candidate_item_ids,
        )

    t_inf0 = time.perf_counter()
    ranked = state.engine.rank_raw(
        user=user_feat,
        items=item_feats,
        device_tier=device_tier,
        network_type=network_type,
        hour_of_day=hour_of_day,
        variant=variant,
        top_k=top_k,
    )
    inference_ms = (time.perf_counter() - t_inf0) * 1000.0
    total_ms = (time.perf_counter() - t_start) * 1000.0

    (_REQ_COUNT_TREATMENT if variant == "treatment" else _REQ_COUNT_CONTROL).inc()
    REQUEST_LATENCY.observe(total_ms)
    REDIS_LATENCY.observe(redis_ms)

    payload = orjson.dumps(
        {
            "request_id": f"{_REQ_PREFIX}{next(_REQ_SEQ):012x}",
            "user_id": user_id,
            "experiment_id": settings.experiment_id,
            "variant": variant,
            "items": ranked,
            "redis_fetch_ms": round(redis_ms, 3),
            "inference_ms": round(inference_ms, 3),
            "total_latency_ms": round(total_ms, 3),
        }
    )
    return Response(content=payload, media_type="application/json")


@app.post("/v1/rank/batch")
async def rank_batch(requests_list: List[RankRequest]) -> Response:
    """Rank lock-screen feeds for a batch of up to 64 user contexts in one round-trip."""
    if len(requests_list) > 64:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 64 requests.")

    t_start = time.perf_counter()
    results = []
    for req in requests_list:
        variant = req.force_variant or assign_variant(
            user_id=req.user_id,
            experiment_id=settings.experiment_id,
            treatment_ratio=settings.traffic_split_treatment,
        )
        candidate_ids = req.candidate_item_ids or state.engine.default_candidate_ids(
            settings.candidate_pool_size
        )
        user_feat, item_feats, redis_ms = await state.feature_store.get_user_and_items(
            user_id=req.user_id,
            item_ids=candidate_ids,
        )
        t_inf0 = time.perf_counter()
        ranked = state.engine.rank_raw(
            user=user_feat,
            items=item_feats,
            device_tier=req.device_tier,
            network_type=req.network_type,
            hour_of_day=req.hour_of_day,
            variant=variant,
            top_k=req.top_k,
        )
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        (_REQ_COUNT_TREATMENT if variant == "treatment" else _REQ_COUNT_CONTROL).inc()
        results.append(
            {
                "request_id": f"{_REQ_PREFIX}{next(_REQ_SEQ):012x}",
                "user_id": req.user_id,
                "experiment_id": settings.experiment_id,
                "variant": variant,
                "items": ranked,
                "redis_fetch_ms": round(redis_ms, 3),
                "inference_ms": round(inf_ms, 3),
            }
        )

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return Response(
        content=orjson.dumps({"count": len(results), "total_latency_ms": round(total_ms, 3), "results": results}),
        media_type="application/json",
    )


@app.post("/v1/events")
async def ingest_event(event: LockScreenEvent) -> Dict[str, str]:
    """Direct HTTP event ingestion fallback updating Redis online counters."""
    user_feat, _, _ = await state.feature_store.get_user_and_items(
        event.user_id, []
    )
    user_feat.total_impressions += 1.0 if event.event_type.value == "impression" else 0.0
    user_feat.total_clicks += 1.0 if event.event_type.value in ("click", "share") else 0.0
    user_feat.ctr_15m = (user_feat.total_clicks + 1.0) / (
        user_feat.total_impressions + user_feat.total_clicks + 20.0
    )
    user_feat.updated_at_ms = event.timestamp_ms
    await state.feature_store.upsert_user(user_feat)
    return {"status": "accepted", "event_id": event.event_id}


@app.post("/v1/experiments/record")
async def record_experiment_observation(record: ABExperimentRecord) -> Dict[str, int]:
    """Stream an observed session metric into the live automated A/B experiment buffer."""
    state.ab_records.append(record)
    return {"total_records": len(state.ab_records)}


@app.get("/v1/experiments/status")
async def experiment_status() -> Dict[str, object]:
    """Report current A/B sample counts and statistical power readiness."""
    ctrl_n = sum(1 for r in state.ab_records if r.variant == "control")
    trt_n = sum(1 for r in state.ab_records if r.variant == "treatment")
    target_per_arm = required_sample_size_per_arm(
        baseline_mean=0.55,
        baseline_std=0.22,
        mde_relative_pct=5.0,
        alpha=settings.ab_significance_alpha,
    )
    return {
        "experiment_id": settings.experiment_id,
        "control_n": ctrl_n,
        "treatment_n": trt_n,
        "required_per_arm_for_5pct_mde": target_per_arm,
        "ready_for_evaluation": ctrl_n >= 2 and trt_n >= 2,
    }


@app.post("/v1/experiments/auto-evaluate", response_model=ABReport)
async def auto_evaluate_ab() -> ABReport:
    """Automatically evaluate buffered online A/B observations with SRM + CUPED."""
    if len(state.ab_records) < 4:
        raise HTTPException(status_code=400, detail="Need at least 4 buffered experiment records.")
    return evaluate_experiment(
        experiment_id=settings.experiment_id,
        records=state.ab_records,
        expected_treatment_ratio=settings.traffic_split_treatment,
        alpha=settings.ab_significance_alpha,
    )


@app.post("/v1/experiments/evaluate", response_model=ABReport)
async def evaluate_ab_records(records: List[ABExperimentRecord]) -> ABReport:
    if len(records) < 4:
        raise HTTPException(status_code=400, detail="Provide at least 4 experiment records.")
    return evaluate_experiment(
        experiment_id=settings.experiment_id,
        records=records,
        expected_treatment_ratio=settings.traffic_split_treatment,
        alpha=settings.ab_significance_alpha,
    )
