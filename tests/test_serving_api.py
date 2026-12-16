"""Integration tests for Redis feature store and FastAPI serving endpoints."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from personalization.config import settings
from personalization.ml.train import train_and_evaluate
from personalization.serving.app import app


@pytest.mark.asyncio
async def test_fastapi_rank_health_and_events(tmp_path, monkeypatch):
    train_and_evaluate(artifacts_dir=tmp_path, epochs=4, seed=42)
    monkeypatch.setattr(settings, "artifacts_dir", tmp_path)
    monkeypatch.setattr(settings, "use_fakeredis", True)

    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["redis_connected"] is True

            rank_resp = await client.post(
                "/v1/rank",
                json={"user_id": "u_000001", "top_k": 10, "device_tier": 2, "network_type": 2},
            )
            assert rank_resp.status_code == 200
            body = rank_resp.json()
            assert len(body["items"]) == 10
            assert body["variant"] in ("control", "treatment")
            assert body["total_latency_ms"] >= 0

            ev_resp = await client.post(
                "/v1/events",
                json={
                    "event_id": "ev_001",
                    "user_id": "u_000001",
                    "item_id": body["items"][0]["item_id"],
                    "category": "tech",
                    "event_type": "click",
                    "dwell_time_ms": 4200,
                    "timestamp_ms": 1780000001000,
                },
            )
            assert ev_resp.status_code == 200
            assert ev_resp.json()["status"] == "accepted"

            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            assert "personalization_rank_requests_total" in metrics_resp.text
