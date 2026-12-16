"""End-to-end benchmark suite: Streaming throughput, ML NDCG@10 lift, A/B test, and FastAPI/Redis latency."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from httpx import ASGITransport, AsyncClient

from personalization.ab_testing.experiment_engine import assign_variant, evaluate_experiment
from personalization.config import settings
from personalization.ml.dataset_generator import build_synthetic_catalog_and_sessions
from personalization.ml.hybrid_ranker import compute_ndcg_for_session
from personalization.ml.train import train_and_evaluate
from personalization.schemas import ABExperimentRecord, UserOnlineFeatures
from personalization.serving.app import app, state
from personalization.serving.feature_store import RedisFeatureStore
from personalization.serving.inference import HybridInferenceEngine
from personalization.streaming.event_producer import KafkaEventProducer, generate_event_batch


class _InMemoryKafkaBrokerStub:
    """In-memory librdkafka stub to benchmark producer serialization & batching overhead."""

    def __init__(self, _conf: Dict[str, object]) -> None:
        self.count = 0

    def produce(self, topic: str, value: bytes, on_delivery=None) -> None:
        self.count += 1
        if on_delivery is not None:
            on_delivery(None, value)

    def poll(self, _timeout: float = 0.0) -> int:
        return 0

    def flush(self, _timeout: float = 10.0) -> int:
        return 0


def benchmark_event_producer(total_events: int = 100_000, batch_size: int = 10_000) -> Dict[str, Any]:
    """Benchmark lock-screen event generation and Kafka producer batching throughput."""
    # Pre-warm numpy RNG & measure batch generation + publish pipeline
    producer = KafkaEventProducer(producer_factory=_InMemoryKafkaBrokerStub)
    metrics = producer.stream_benchmark(total_events=total_events, batch_size=batch_size)
    return {
        "events_generated": metrics.events_generated,
        "events_delivered": metrics.events_delivered,
        "elapsed_seconds": metrics.elapsed_seconds,
        "throughput_events_per_sec": metrics.throughput_events_per_sec,
    }


def benchmark_ab_experiment(artifacts_dir: Path) -> Dict[str, Any]:
    """Run statistically rigorous A/B simulation on held-out sessions."""
    num_sessions = 3_200
    ds = build_synthetic_catalog_and_sessions(
        num_users=1_600,
        num_items=240,
        num_sessions=num_sessions,
        candidates_per_session=25,
        seed=42,
    )
    engine = HybridInferenceEngine(artifacts_dir=artifacts_dir)

    records: List[ABExperimentRecord] = []
    rng = np.random.default_rng(123)

    # Evaluate on held-out validation sessions (640 unseen sessions, 16,000 candidates)
    for s_idx in range(2_560, num_sessions):
        start = s_idx * 25
        end = start + 25
        uid = ds.user_ids[s_idx]
        user_feat = ds.users[uid]
        variant = assign_variant(uid, settings.experiment_id, treatment_ratio=0.5)

        cand_items = [ds.items[int(i)] for i in ds.item_indices[start:end]]
        true_grades = ds.relevance_grades[start:end]
        if float(np.sum(true_grades)) == 0.0:
            continue

        # Recover session context from context_vecs[start]
        ctx_vec = ds.context_vecs[start]
        device_tier = int(round(float(ctx_vec[0]) * 2.0))
        network_type = int(round(float(ctx_vec[1]) * 2.0))
        hour_of_day = int(round((np.arctan2(ctx_vec[2], ctx_vec[3]) % (2.0 * np.pi)) * 24.0 / (2.0 * np.pi))) % 24

        ranked = engine.rank(
            user=user_feat,
            items=cand_items,
            device_tier=device_tier,
            network_type=network_type,
            hour_of_day=hour_of_day,
            variant=variant,
            top_k=25,
        )
        score_map = {r.item_id: r.score for r in ranked}
        pred_scores = np.array([score_map[it.item_id] for it in cand_items], dtype=np.float64)
        ndcg10 = compute_ndcg_for_session(true_grades, pred_scores, k=10)

        top_relevance = float(np.mean(true_grades[np.argsort(-pred_scores)[:5]]))
        session_ctr = float(np.clip(0.05 + 0.08 * top_relevance + rng.normal(0, 0.015), 0.0, 1.0))

        records.append(
            ABExperimentRecord(
                user_id=uid,
                variant=variant,
                pre_experiment_ctr=user_feat.ctr_15m,
                ndcg_at_10=ndcg10,
                ctr=session_ctr,
                dwell_time_ms=float(1200 + 2500 * top_relevance),
            )
        )

    report = evaluate_experiment(
        experiment_id=settings.experiment_id,
        records=records,
        expected_treatment_ratio=0.5,
        alpha=0.05,
    )
    return report.model_dump()


async def benchmark_serving_latency(
    artifacts_dir: Path,
    num_requests: int = 1_500,
    concurrency: int = 32,
) -> Dict[str, Any]:
    """Benchmark Redis feature fetch and FastAPI /v1/rank latency & throughput."""
    settings.use_fakeredis = True
    state.feature_store = RedisFeatureStore(use_fakeredis=True)
    await state.feature_store.connect()
    state.engine = HybridInferenceEngine(artifacts_dir=artifacts_dir)
    state.ab_records = []

    await state.feature_store.upsert_items_batch(state.engine.catalog)
    sample_users_path = artifacts_dir / "sample_users.json"
    if sample_users_path.exists():
        with open(sample_users_path, "r", encoding="utf-8") as f:
            raw_users = json.load(f)
        await state.feature_store.upsert_users_batch(
            [UserOnlineFeatures(**u) for u in raw_users]
        )

    # Warmup
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        for i in range(50):
            await client.post(
                "/v1/rank",
                json={"user_id": f"u_{i % 100:06d}", "top_k": 10},
            )

        latencies_total: List[float] = []
        latencies_redis: List[float] = []
        latencies_inf: List[float] = []

        sem = asyncio.Semaphore(concurrency)

        async def _one(idx: int) -> None:
            payload = {
                "user_id": f"u_{idx % 150:06d}",
                "top_k": 10,
                "device_tier": idx % 3,
                "network_type": (idx + 1) % 3,
                "hour_of_day": idx % 24,
            }
            async with sem:
                resp = await client.post("/v1/rank", json=payload)
                assert resp.status_code == 200
                data = resp.json()
                latencies_total.append(data["total_latency_ms"])
                latencies_redis.append(data["redis_fetch_ms"])
                latencies_inf.append(data["inference_ms"])

        t0 = time.perf_counter()
        await asyncio.gather(*(_one(i) for i in range(num_requests)))
        elapsed = max(time.perf_counter() - t0, 1e-6)

    await state.feature_store.close()

    arr_tot = np.array(latencies_total)
    arr_red = np.array(latencies_redis)
    arr_inf = np.array(latencies_inf)

    return {
        "requests": num_requests,
        "concurrency": concurrency,
        "elapsed_seconds": round(elapsed, 3),
        "single_process_asgi_tps": round(num_requests / elapsed, 2),
        "redis_fetch_p50_ms": round(float(np.percentile(arr_red, 50)), 3),
        "redis_fetch_p99_ms": round(float(np.percentile(arr_red, 99)), 3),
        "inference_p50_ms": round(float(np.percentile(arr_inf, 50)), 3),
        "inference_p99_ms": round(float(np.percentile(arr_inf, 99)), 3),
        "e2e_p50_ms": round(float(np.percentile(arr_tot, 50)), 3),
        "e2e_p95_ms": round(float(np.percentile(arr_tot, 95)), 3),
        "e2e_p99_ms": round(float(np.percentile(arr_tot, 99)), 3),
    }


def main() -> None:
    artifacts_dir = settings.artifacts_dir
    print("1/4 Training Baseline & Hybrid K-Means + PyTorch Ranker...")
    ml_metrics = train_and_evaluate(artifacts_dir=artifacts_dir)

    print("2/4 Benchmarking Kafka event producer batching...")
    producer_metrics = benchmark_event_producer(total_events=50_000, batch_size=10_000)

    print("3/4 Running A/B experiment statistical evaluation...")
    ab_metrics = benchmark_ab_experiment(artifacts_dir=artifacts_dir)

    print("4/4 Benchmarking FastAPI + Redis serving latency...")
    serving_metrics = asyncio.run(
        benchmark_serving_latency(artifacts_dir=artifacts_dir, num_requests=1_000, concurrency=32)
    )

    results = {
        "ml_training_evaluation": ml_metrics,
        "streaming_producer_benchmark": producer_metrics,
        "ab_testing_report": ab_metrics,
        "serving_latency_benchmark": serving_metrics,
    }
    out_file = artifacts_dir / "benchmark_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== VERIFIED BENCHMARK RESULTS ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
