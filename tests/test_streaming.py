"""Tests for Kafka event generation and producer batching."""

from __future__ import annotations

import json

from personalization.schemas import LockScreenEvent
from personalization.streaming.event_producer import KafkaEventProducer, generate_event_batch


class _FakeProducer:
    def __init__(self, _conf):
        self.messages = []

    def produce(self, topic: str, value: bytes, on_delivery=None):
        self.messages.append((topic, value))
        if on_delivery:
            on_delivery(None, value)

    def poll(self, _timeout: float = 0.0):
        return 0

    def flush(self, _timeout: float = 10.0):
        return 0


def test_generate_event_batch_valid_schema():
    batch = generate_event_batch(batch_size=50, num_users=100, num_items=20, seed=7)
    assert len(batch) == 50
    for raw in batch:
        parsed = json.loads(raw.decode("utf-8"))
        event = LockScreenEvent(**parsed)
        assert event.timestamp_ms > 0
        assert event.user_id.startswith("u_")


def test_kafka_event_producer_delivers_all_events():
    producer = KafkaEventProducer(producer_factory=_FakeProducer)
    metrics = producer.stream_benchmark(total_events=500, batch_size=100)
    assert metrics.events_generated == 500
    assert metrics.events_delivered == 500
    assert metrics.events_failed == 0
    assert metrics.throughput_events_per_sec > 0
