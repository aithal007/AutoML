# Real-Time Content Personalization Engine

Production-style real-time lock-screen content personalization platform built with **Apache Spark Structured Streaming (PySpark)**, **Apache Kafka**, **PyTorch**, **Scikit-learn (K-Means)**, **Redis**, **FastAPI**, and **Docker Compose**.

> **Note:** The previous repository project (*Smart Data Preprocessor*) is preserved on the [`archive/smart-data-preprocessor`](https://github.com/aithal007/AutoML/tree/archive/smart-data-preprocessor) branch.

---

## Architecture

```mermaid
flowchart LR
    P["Kafka Event Producer<br/>(orjson + LZ4 batching)"] -->|"lockscreen.events"| K["Apache Kafka (KRaft)"]
    K -->|"Structured Streaming<br/>2m Watermark + Checkpoints"| S["PySpark Streaming Pipeline"]
    S -->|"Malformed JSON"| DLQ["Kafka DLQ Topic"]
    S -->|"Parquet Sink"| PQ["Offline Feature Store<br/>(Parquet Snapshots)"]
    S -->|"foreachBatch Pipeline"| R["Redis Online Feature Store<br/>(feat:user / feat:item)"]

    TR["Offline Training<br/>(K-Means + PyTorch DNN)"] -->|"TorchScript + Pipelines"| API["FastAPI Serving Microservice<br/>(/v1/rank, /v1/events, /metrics)"]
    R -->|"MGET Sub-5ms Fetch"| API
    API -->|"Deterministic Hash Split"| AB["Automated A/B Engine<br/>(SRM + CUPED + Welch t-test)"]
    API -->|"Prometheus Metrics"| PROM["Prometheus"]
```

---

## Core Components

### 1. Streaming Ingestion & Feature Pipeline (`src/personalization/streaming/`)
- **`event_producer.py`**: Vectorized lock-screen interaction event generator (`impression`, `click`, `dwell`, `dismiss`, `share`) with `orjson` serialization, LZ4 compression, and 256 KB producer batching.
- **`spark_streaming_pipeline.py`**: Fault-tolerant **PySpark Structured Streaming** job reading from Kafka (`lockscreen.events`), enforcing explicit schema validation, routing malformed records to `lockscreen.events.dlq`, computing 15-minute sliding-window (1-minute slide) watermarked user and item aggregations, and writing dual sinks:
  - **Online:** Pipelined upserts into **Redis** via `foreachBatch`
  - **Offline:** Partitioned **Parquet** snapshots with checkpoint recovery

### 2. Hybrid K-Means + PyTorch Ranker (`src/personalization/ml/`)
- **`feature_engineering.py`**: Unified online/offline feature builders (16-D user behavioral vector, 15-D item content vector, 6-D cyclical/device/network context vector, and explicit cross-features).
- **`hybrid_ranker.py`**:
  - **Stage 1 (`HybridClusterPipeline`)**: `MiniBatchKMeans` clustering across user behavioral segments (`16` clusters) and content items (`12` clusters) producing cluster IDs, centroid distances, membership probabilities, and empirical cluster-to-cluster engagement priors.
  - **Stage 2 (`HybridDeepRanker`)**: PyTorch neural ranker combining learned user/item cluster embeddings, elementwise interaction embeddings, and pre-norm residual MLP blocks (`LayerNorm` + `SiLU`), exported via TorchScript (`artifacts/hybrid_ranker.pt`) for low-latency CPU serving.
- **`train.py`**: Trains a Logistic Regression baseline vs. the Hybrid K-Means + PyTorch Ranker on session-split data and logs `NDCG@5`, `NDCG@10`, `MRR@10`, and relative lift.

### 3. Automated A/B Testing (`src/personalization/ab_testing/`)
- **`experiment_engine.py`**:
  - Deterministic SHA-256 user bucketing (`assign_variant`)
  - **Sample Ratio Mismatch (SRM)** detection via Pearson chi-square test
  - **CUPED** variance reduction using pre-experiment user CTR covariates
  - Welch's two-sample *t*-test with 95% confidence intervals and automated rollout verdicts (`PROMOTE`, `HOLD`, `ROLLBACK_SRM`, `ROLLBACK_REGRESSION`)

### 4. FastAPI & Redis Serving Stack (`src/personalization/serving/`)
- **`feature_store.py`**: Async `redis.asyncio` client with connection pooling, pipelined `MGET`, `orjson` decoding, and short-TTL hot item caching (with `fakeredis` mode for local/CI execution).
- **`inference.py` & `app.py`**: FastAPI service exposing `/v1/rank`, `/v1/events`, `/v1/experiments/evaluate`, `/health`, and Prometheus `/metrics`.

---

## Verified Local Benchmark & Test Results

All results below were measured locally via `benchmarks/run_benchmarks.py` and `pytest` (`artifacts/benchmark_results.json`):

| Benchmark | Measured Result |
| :--- | :--- |
| **Streaming Event Serialization & Batching** (50,000 events, mocked broker stub) | **219,093.09 events/sec** (`0.2282s` total) |
| **Baseline Ranker (`LogisticRegression`)** (8,000 validation rows) | `NDCG@5 = 0.67598`, `NDCG@10 = 0.73407`, `MRR@10 = 0.81664` |
| **Hybrid K-Means + PyTorch Ranker** (8,000 validation rows) | `NDCG@5 = 0.77380`, `NDCG@10 = 0.79508`, `MRR@10 = 0.89568` (**+8.31% NDCG@10 lift**) |
| **A/B Evaluation (2,000 sessions, 1,065 control / 934 treatment)** | `SRM passed` (`p = 0.00339`), NDCG@10 lift **+4.21%** (`CUPED +4.16%`, `p = 2.413e-04`), Decision: **`PROMOTE`** |
| **Redis Feature Fetch (`MGET`, 50 items + 1 user, `fakeredis` backend)** | **p50 = 0.185 ms**, **p99 = 0.673 ms** |
| **FastAPI `/v1/rank` End-to-End Latency** (1,000 requests @ concurrency 32, single-process ASGI) | **p50 = 2.775 ms**, **p95 = 5.398 ms**, **p99 = 6.235 ms** (`255.66 TPS` single-process) |
| **Test Suite (`pytest tests/ -v`)** | **12 passed, 1 skipped** (Windows local Spark JVM test runs in Ubuntu CI/Docker) |

---

## Quickstart

### Local Training, Benchmarks, and Tests
```bash
pip install -r requirements.txt
pip install -e .

# Train models and run full benchmark suite
python benchmarks/run_benchmarks.py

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
