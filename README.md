# Real-Time Content Personalization Engine

Production-style real-time lock-screen content personalization platform built with **Apache Spark Structured Streaming (PySpark)**, **Apache Kafka**, **PyTorch**, **Scikit-learn (K-Means)**, **Redis**, **FastAPI**, and **Docker Compose**.

> **Note:** The previous repository project (*Smart Data Preprocessor*) is preserved on the [`archive/smart-data-preprocessor`](https://github.com/aithal007/AutoML/tree/archive/smart-data-preprocessor) branch.

---

## Architecture

```mermaid
flowchart LR
    P["Kafka Event Producer<br/>(orjson + LZ4 batching)"] -->|"lockscreen.events (12 partitions)"| K["Apache Kafka (KRaft)"]
    K -->|"Structured Streaming<br/>2m Watermark + Dedup + Checkpoints"| S["PySpark Streaming Pipeline<br/>(1m / 15m / 1h Windows)"]
    S -->|"Malformed JSON"| DLQ["Kafka DLQ Topic"]
    S -->|"Parquet Sink"| PQ["Offline Feature Store<br/>(Parquet Snapshots)"]
    S -->|"foreachBatch Pipeline"| R["Redis Online Feature Store<br/>(feat:user / feat:item)"]

    TR["Offline Training & Ablation<br/>(K-Means + PyTorch Listwise DNN)"] -->|"Weights + Pipelines"| API["FastAPI Microservices<br/>(/v1/rank, /v1/rank/batch, /v1/experiments/*)"]
    R -->|"GET / MGET Sub-5ms Fetch"| API
    GW["NGINX Load Balancer<br/>(least_conn + keepalive)"] --> API
    API -->|"Deterministic Hash Split + Power"| AB["Automated A/B Engine<br/>(SRM + CUPED + Welch + O'Brien-Fleming)"]
    API -->|"Prometheus Metrics"| PROM["Prometheus"]
```

---

## Core Components

### 1. Streaming Ingestion & Feature Pipeline (`src/personalization/streaming/`)
- **`kafka_admin.py`**: Automated Kafka topic provisioning (`lockscreen.events` with 12 partitions + LZ4 compression, `lockscreen.events.dlq` with 4 partitions).
- **`event_producer.py`**: Vectorized lock-screen interaction event generator (`impression`, `click`, `dwell`, `dismiss`, `share`) with `orjson` serialization, LZ4 compression, and 256 KB producer batching.
- **`spark_streaming_pipeline.py`**: Fault-tolerant **PySpark Structured Streaming** job reading from Kafka (`lockscreen.events`), enforcing explicit schema validation, deduplicating `event_id` within a 2-minute watermark, routing malformed records to `lockscreen.events.dlq`, computing multi-horizon (`1m` / `15m` / `1h`) CTR, recency, unlock frequency, freshness decay, and category-affinity aggregations, and writing dual sinks:
  - **Online:** Pipelined upserts into **Redis** via `foreachBatch`
  - **Offline:** Partitioned **Parquet** snapshots with checkpoint recovery

### 2. Hybrid K-Means + PyTorch Ranker (`src/personalization/ml/`)
- **`feature_engineering.py`**: Unified online/offline feature builders (16-D user behavioral vector, 15-D item content vector, 6-D cyclical/device/network context vector, and explicit cross-features).
- **`hybrid_ranker.py`**:
  - **Stage 1 (`HybridClusterPipeline`)**: `MiniBatchKMeans` clustering across user behavioral segments (`16` clusters) and content items (`12` clusters) producing cluster IDs, centroid distances, membership probabilities, and empirical cluster-to-cluster engagement priors.
  - **Stage 2 (`HybridDeepRanker`)**: PyTorch neural ranker combining learned user/item cluster embeddings, elementwise interaction embeddings, and pre-norm residual MLP blocks (`LayerNorm` + `SiLU`) trained with **Listwise NDCG Softmax Cross-Entropy + BCE**.
- **`train.py`**: Runs a 3-way evaluation (**V1 Linear Baseline** vs. **DNN-Only Ablation** vs. **V2 Hybrid K-Means + PyTorch Ranker**) on session-split data and logs `NDCG@5`, `NDCG@10`, `MRR@10`, and relative lifts.

### 3. Automated A/B Testing (`src/personalization/ab_testing/`)
- **`experiment_engine.py`**:
  - Deterministic SHA-256 user bucketing (`assign_variant`)
  - **Sample Ratio Mismatch (SRM)** detection via Pearson chi-square test
  - **CUPED** variance reduction using pre-experiment user CTR covariates
  - Minimum sample size power analysis (`required_sample_size_per_arm`) and **O'Brien-Fleming** sequential stopping boundaries (`obrien_fleming_alpha`)
  - Welch's two-sample *t*-test with 95% confidence intervals and automated rollout verdicts (`PROMOTE`, `HOLD`, `ROLLBACK_SRM`, `ROLLBACK_REGRESSION`)

### 4. Containerized FastAPI + Redis Serving Stack (`src/personalization/serving/` & `deploy/`)
- **`feature_store.py`**: Async `redis.asyncio` client with connection pooling, pipelined `MGET`/`GET`, `orjson` decoding, and short-TTL hot item caching (with `fakeredis` mode for local/CI execution).
- **`inference.py` & `app.py`**: FastAPI microservice with precomputed catalog K-Means vectors and exact `float32` BLAS MLP weights (`FastTorchMLPWeights`), exposing `/v1/rank`, `/v1/rank/batch`, `/v1/events`, `/v1/experiments/record`, `/v1/experiments/status`, `/v1/experiments/auto-evaluate`, `/v1/experiments/evaluate`, `/health`, and Prometheus `/metrics`.
- **`docker-compose.yml` & `deploy/nginx.conf`**: Full containerized stack with Kafka (KRaft), `kafka-init`, Redis 7, Spark Structured Streaming, scaled FastAPI replicas (`uvloop` + `httptools`), NGINX `least_conn` load balancer, and Prometheus.

---

## Verified Local Benchmark & Test Results

All results below were measured locally via `benchmarks/run_benchmarks.py`, `benchmarks/http_load_test.py`, and `pytest` ([`artifacts/benchmark_results.json`](artifacts/benchmark_results.json), [`artifacts/http_benchmark_results.json`](artifacts/http_benchmark_results.json)):

| Benchmark | Measured Result |
| :--- | :--- |
| **Streaming Event Serialization & Batching** (50,000 events, mocked broker stub) | **156,429.85 events/sec** (`0.3196s` total) |
| **V1 Baseline Ranker (`LogisticRegression`)** (16,000 validation rows) | `NDCG@5 = 0.48136`, `NDCG@10 = 0.54165`, `MRR@10 = 0.72108` |
| **DNN-Only Ablation (without K-Means)** (16,000 validation rows) | `NDCG@10 = 0.71052` |
| **V2 Hybrid K-Means + PyTorch Listwise Ranker** (16,000 validation rows) | `NDCG@5 = 0.67180`, `NDCG@10 = 0.71176`, `MRR@10 = 0.81780` (**+31.41% lift vs. Baseline**, `+0.18%` vs. DNN-Only) |
| **A/B Evaluation (640 held-out sessions, 350 control / 290 treatment)** | `SRM passed` (`p = 0.017706`), NDCG@10 lift **+26.69%** (`CUPED +26.62%`, `p = 3.740e-16`), Decision: **`PROMOTE`** |
| **Redis Feature Fetch (`MGET`/`GET`, `fakeredis` backend)** | **p50 = 0.314 ms**, **p99 = 1.176 ms** |
| **Model Inference (`HybridInferenceEngine` BLAS + K-Means cache)** | **p50 = 0.483 ms**, **p99 = 3.178 ms** |
| **FastAPI `/v1/rank` Single-Process ASGI Latency** (1,000 reqs @ concurrency 32) | **p50 = 1.010 ms**, **p95 = 3.084 ms**, **p99 = 3.637 ms** (`371.25 TPS`) |
| **Multi-Replica HTTP Load Test** (14 `uvicorn` replicas, 30,000 reqs, 0 errors, Windows) | **5,071.27 TPS**, **p50 = 5.602 ms**, **p95 = 13.324 ms**, **p99 = 21.933 ms** |
| **Test Suite (`pytest tests/ -v`)** | **13 passed, 1 skipped** (Windows local Spark JVM test runs in Ubuntu CI/Docker) |

---

## Quickstart

### Local Training, Benchmarks, and Tests
```bash
pip install -r requirements.txt
pip install -e .

# Train models and run core benchmarks
python benchmarks/run_benchmarks.py

# Run multi-replica HTTP load test (30,000 /v1/rank requests)
python benchmarks/http_load_test.py

# Run unit and integration tests
pytest tests/ -v
```

### Run API Server Locally (with FakeRedis fallback)
```bash
set PC_ENGINE_USE_FAKEREDIS=true
uvicorn personalization.serving.app:app --host 0.0.0.0 --port 8000
```

### Full Containerized Stack (Kafka + Redis + Spark Streaming + FastAPI + Prometheus)
```bash
docker compose up --build -d
curl http://localhost:8000/health
```

### Example Ranking Request
```bash
curl -X POST http://localhost:8000/v1/rank \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "u_000001",
    "top_k": 10,
    "device_tier": 2,
    "network_type": 2,
    "hour_of_day": 9
  }'
```
